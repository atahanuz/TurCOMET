"""XCOMETMetric + sentence-level feature fusion through a bottleneck.

Architecturally:
    encoder pooled vec   --|
                           |--> concat --> bottleneck (Linear) --> existing FFN
    [5 SL features]      --|

The only architectural addition over Unbabel's XCOMET-XL is `feature_bottleneck`,
a small Linear that projects [encoder_output ⊕ 5 lexical features] back to encoder
width and adds it residually to the pooled [CLS] vector (Fig. 1 of Glushkova et
al. 2023, "BLEU Meets COMET"). The residual is zero-initialised, so the model
starts numerically identical to XCOMET-XL and the bottleneck only adds learned
signal.

Importing this module registers the class under comet's model registry:
    comet.models.str2model["xcomet_features"] = XCOMETFeatures
"""
from __future__ import annotations
import inspect
from typing import List, Optional

import torch
from torch import nn
import pandas as pd

from comet.models.multitask.xcomet_metric import XCOMETMetric

SL_FEATURE_COLS = ["feat_chrfpp", "feat_labse", "feat_lenz",
                   "feat_lemmater", "feat_dir_entr"]

# Hparams older XCOMET-XL checkpoints carry that the installed XCOMETMetric
# __init__ doesn't accept. We map / drop these so load_from_checkpoint works.
_XCOMET_RENAME = {"layer": "sent_layer"}
_XCOMET_DROP = {"pool", "class_identifier", "input_segments"}


def _filter_xcomet_kwargs(kwargs: dict) -> dict:
    sig = inspect.signature(XCOMETMetric.__init__)
    valid = set(sig.parameters) - {"self"}
    out = {}
    for k, v in kwargs.items():
        if k in _XCOMET_DROP:
            continue
        if k in _XCOMET_RENAME:
            k = _XCOMET_RENAME[k]
        if k in valid:
            out[k] = v
    return out


class XCOMETFeatures(XCOMETMetric):
    """Sentence-level lexical-feature fusion on top of XCOMETMetric."""

    def __init__(
        self,
        feature_dim: int = 5,
        bottleneck_dim: int = 64,
        feature_lr: float = 1.0e-4,
        score_column: str = "score_minmax",
        use_tagged_mt: bool = True,
        **xcomet_kwargs,
    ):
        super().__init__(**_filter_xcomet_kwargs(xcomet_kwargs))
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.feature_lr = feature_lr
        self.score_column = score_column
        self.use_tagged_mt = use_tagged_mt

        enc_dim = self.encoder.output_units
        self.feature_bottleneck = nn.Sequential(
            nn.Linear(enc_dim + feature_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, enc_dim),
        )
        nn.init.zeros_(self.feature_bottleneck[-1].weight)
        nn.init.zeros_(self.feature_bottleneck[-1].bias)
        self.save_hyperparameters()

    # ---------------------------- data loading ---------------------------- #
    def read_training_data(self, path: str) -> List[dict]:
        df = pd.read_csv(path)
        if "mt_tagged" in df.columns and getattr(self, "use_tagged_mt", True):
            df["mt"] = df["mt_tagged"]
        if self.score_column in df.columns:
            df["score"] = df[self.score_column]
        cols = ["mt", "src", "ref", "score"] + SL_FEATURE_COLS
        for c in cols:
            if c not in df.columns:
                raise ValueError(f"required column missing: {c}  (path={path})")
        for c in ["mt", "src", "ref"]:
            df[c] = df[c].astype(str)
        df["score"] = df["score"].astype("float32")
        for c in SL_FEATURE_COLS:
            df[c] = df[c].astype("float32")
        return df[cols].to_dict("records")

    def read_validation_data(self, path: str) -> List[dict]:
        return self.read_training_data(path)

    # --------------------------- prepare_sample --------------------------- #
    def prepare_sample(self, sample, stage: str = "fit"):
        inputs, targets = super().prepare_sample(sample, stage="fit")
        feats = torch.tensor(
            [[s[c] for c in SL_FEATURE_COLS] for s in sample],
            dtype=torch.float32,
        )
        for inp in inputs:
            inp["sl_features"] = feats
        if stage == "predict":
            return inputs
        return inputs, targets

    # ---------------------------- forward -------------------------------- #
    def forward(self, input_ids, attention_mask, token_type_ids=None,
                sl_features: Optional[torch.Tensor] = None, **kwargs):
        encoder_out = self.encoder(input_ids, attention_mask,
                                   token_type_ids=token_type_ids)

        wordemb = None
        if self.word_level:
            wordemb = encoder_out["all_layers"][self.hparams.word_layer]

        if self.layerwise_attention:
            embeddings = self.layerwise_attention(
                encoder_out["all_layers"], attention_mask
            )
        else:
            embeddings = encoder_out["sentemb"]
        sentemb = embeddings[:, 0, :] if embeddings.dim() == 3 else embeddings

        if sl_features is not None:
            sl_features = sl_features.to(sentemb.device).to(sentemb.dtype)
            fused = torch.cat([sentemb, sl_features], dim=-1)
            sentemb = sentemb + self.feature_bottleneck(fused)   # residual

        score = self.estimator(sentemb).view(-1)
        out = {"score": score}
        if self.word_level:
            out["logits"] = self.hidden2tag(wordemb)
        from comet.models.utils import Prediction
        return Prediction(**out)

    # ----------------------- optimiser grouping -------------------------- #
    def configure_optimizers(self):
        opt_list, sched_list = super().configure_optimizers()
        opt_list[0].add_param_group(
            {"params": self.feature_bottleneck.parameters(),
             "lr": self.feature_lr}
        )
        return opt_list, sched_list


def _register():
    from comet.models import str2model
    str2model["xcomet_features"] = XCOMETFeatures


_register()
