"""High-level API to load the fine-tuned model and score (src, mt, ref) triplets.

    from xcomet_tr.scorer import load_model, score
    model = load_model("path/to/xcomet-xl-tr-v2.bf16.ckpt")
    scores = score(model, [
        ("Istanbul is the largest city in Turkey.",
         "İstanbul, Türkiye'nin en büyük şehridir.",
         "İstanbul, Türkiye'nin en büyük şehridir.", "en-tr"),
    ])

Each triplet is (src, mt, ref, direction); direction is "en-tr" or "tr-en".
Higher score = better translation (roughly [0, 1]).
"""
from __future__ import annotations
from typing import List, Tuple

import torch

from . import model as _model          # noqa: F401 — registers XCOMETFeatures
from .model import XCOMETFeatures
from . import features as F

Triplet = Tuple[str, str, str, str]    # (src, mt, ref, direction)


def load_model(ckpt_path: str, device: str | None = None,
               dtype: torch.dtype = torch.bfloat16) -> XCOMETFeatures:
    """Load the checkpoint self-contained (no base-encoder download) in bf16."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    m = XCOMETFeatures.load_from_checkpoint(
        ckpt_path, strict=False, load_pretrained_weights=False,
    )
    m = m.to(dtype).eval().to(device)
    # keep LaBSE on the same device for the feature step
    F.get_labse(device if device.startswith("cuda") else None)
    return m


def _to_device(x, device):
    if isinstance(x, (list, tuple)):
        return [_to_device(v, device) for v in x]
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return x


@torch.no_grad()
def score(model: XCOMETFeatures, triplets: List[Triplet],
          batch_size: int = 16) -> List[float]:
    """Full XCOMET predict_step (regression + MQM blend) over the triplets."""
    device = next(model.parameters()).device
    labse_dev = "cuda" if str(device).startswith("cuda") else None

    # batch the (shared-model) LaBSE feature once
    srcs = [t[0] for t in triplets]
    mts = [t[1] for t in triplets]
    labse = F.labse_cos_batch(srcs, mts, labse_dev)

    records = []
    for (src, mt, ref, direction), lb in zip(triplets, labse):
        feats = F.compute_features(src, mt, ref, direction, labse=lb)
        records.append({"src": src, "mt": mt, "ref": ref, "score": 0.0, **feats})

    preds: List[float] = []
    for i in range(0, len(records), batch_size):
        batch = model.prepare_sample(records[i:i + batch_size], stage="predict")
        batch = _to_device(batch, device)
        out = model.predict_step(batch)
        preds.extend(out["scores"].float().cpu().tolist())
    return preds
