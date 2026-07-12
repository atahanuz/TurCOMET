"""XCOMETMetric + sentence-level feature fusion through a bottleneck.

Architecturally:
    encoder pooled vec   --|
                           |--> concat --> bottleneck (Linear) --> existing FFN
    [5 SL features]      --|

The word-level tags from features/word_level_tags.py are already folded
into the `mt` column as `<v>severity>...</v>` markers, so they flow through
the *existing* XCOMETMetric word-level pipeline unchanged — no architectural
hook needed for those.

We register the class so it's discoverable by COMET's CLI:
    comet.models.str2model["xcomet_features"] = XCOMETFeatures
"""
from __future__ import annotations
import inspect
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import nn

import pandas as pd
from comet.models.multitask.xcomet_metric import XCOMETMetric
from comet.models.utils import Target
from comet.modules import FeedForward


SL_FEATURE_COLS = ["feat_chrfpp", "feat_labse", "feat_lenz",
                   "feat_lemmater", "feat_dir_entr"]


# Hparams that older XCOMET-XL checkpoints carry but the installed
# unbabel-comet XCOMETMetric.__init__ doesn't accept. We map / drop these so
# load_from_checkpoint(strict=False) works on Unbabel/XCOMET-XL ckpt.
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
    """Sentence-level lexical-feature fusion on top of XCOMETMetric.

    The only architectural addition is `self.feature_bottleneck`, a small
    Linear that projects [encoder_output ⊕ features] back to encoder_output
    width before the existing FFN runs. This matches Fig. 1 of Glushkova
    et al. 2023 (BLEU Meets COMET).
    """

    def __init__(
        self,
        feature_dim: int = 5,
        bottleneck_dim: int = 64,
        feature_lr: float = 1.0e-4,
        # The MQM score column we want to regress against. For TR fine-tuning
        # we use the BLEURT-20-scaled score (see features.precompute).
        score_column: str = "score_minmax",
        # If True, read mt_tagged column (with <v>severity>...</v> markers) as
        # the mt input. v1/v2 used this but the markers leak into encoder
        # tokens and miscalibrate the WL head at inference. v3 sets this False.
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
        # Zero-init the output projection so the residual starts at exactly
        # zero. With random init the bottleneck injects noise into a well-
        # trained sentemb and the model is worse than baseline until the
        # bottleneck learns to be useful. With zero init the model starts
        # *equal* to plain XCOMET-XL and the bottleneck only adds learned
        # signal. (Standard adapter / LoRA / IA3 trick.)
        nn.init.zeros_(self.feature_bottleneck[-1].weight)
        nn.init.zeros_(self.feature_bottleneck[-1].bias)
        self.save_hyperparameters()

    # ---------------------------- data loading ---------------------------- #
    def read_training_data(self, path: str) -> List[dict]:
        df = pd.read_csv(path)
        # mt_tagged carries the inline <v>severity>...</v> markers; rename to mt
        if "mt_tagged" in df.columns and getattr(self, "use_tagged_mt", True):
            df["mt"] = df["mt_tagged"]
        # use scaled score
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
        # attach features to every forward-pass dict; we fuse in self.forward
        for inp in inputs:
            inp["sl_features"] = feats
        if stage == "predict":
            return inputs
        return inputs, targets

    # ---------------------------- forward -------------------------------- #
    def forward(self, input_ids, attention_mask, token_type_ids=None,
                sl_features: Optional[torch.Tensor] = None, **kwargs):
        # We piggy-back on the parent's forward by re-implementing only the
        # pooling step so we can fuse features there.
        encoder_out = self.encoder(input_ids, attention_mask,
                                   token_type_ids=token_type_ids)

        # word-level branch (unchanged from XCOMETMetric)
        wordemb = None
        if self.word_level:
            wordemb = encoder_out["all_layers"][self.hparams.word_layer]

        # sentence-level pooling (mirrors UnifiedMetric.forward)
        if self.layerwise_attention:
            embeddings = self.layerwise_attention(
                encoder_out["all_layers"], attention_mask
            )
        else:
            embeddings = encoder_out["sentemb"]
        sentemb = embeddings[:, 0, :] if embeddings.dim() == 3 else embeddings

        # ---- feature fusion ----
        if sl_features is not None:
            sl_features = sl_features.to(sentemb.device).to(sentemb.dtype)
            fused = torch.cat([sentemb, sl_features], dim=-1)
            sentemb = sentemb + self.feature_bottleneck(fused)   # residual

        # regression head (unchanged)
        score = self.estimator(sentemb).view(-1)
        out = {"score": score}
        if self.word_level:
            out["logits"] = self.hidden2tag(wordemb)
        from comet.models.utils import Prediction
        return Prediction(**out)

    # ----------------------- optimiser grouping -------------------------- #
    def configure_optimizers(self):
        opt_list, sched_list = super().configure_optimizers()
        # Add a higher-LR group for the freshly initialised bottleneck.
        opt_list[0].add_param_group(
            {"params": self.feature_bottleneck.parameters(),
             "lr": self.feature_lr}
        )
        return opt_list, sched_list


# Register so `comet-train` and `--load_from_checkpoint` work for this class.
def _register():
    from comet.models import str2model
    str2model["xcomet_features"] = XCOMETFeatures


_register()
