"""xcomet_tr — fine-tuned XCOMET-XL for English<->Turkish MT evaluation."""
from .scorer import load_model, score
from .model import XCOMETFeatures, SL_FEATURE_COLS

__all__ = ["load_model", "score", "XCOMETFeatures", "SL_FEATURE_COLS"]
