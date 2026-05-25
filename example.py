"""End-to-end example: score a few English<->Turkish (source, mt, reference)
triplets with the fine-tuned checkpoint.

    python example.py

Set CKPT_PATH below (or via the XCOMET_CKPT env var) to your local checkpoint.
"""
import os

from xcomet_tr.scorer import load_model, score

CKPT_PATH = os.environ.get("XCOMET_CKPT", "xcomet-xl-tr-v2.bf16.ckpt")

# (source, machine-translation, reference, direction)
TRIPLETS = [
    ("Istanbul is the largest city in Turkey.",
     "İstanbul, Türkiye'nin en büyük şehridir.",
     "İstanbul, Türkiye'nin en büyük şehridir.", "en-tr"),          # perfect
    ("Istanbul is the largest city in Turkey.",
     "Ankara, Türkiye'nin en büyük şehridir.",
     "İstanbul, Türkiye'nin en büyük şehridir.", "en-tr"),          # wrong city
    ("Hava bugün çok güzel.",
     "The weather is very nice today.",
     "The weather is very nice today.", "tr-en"),                   # perfect
    ("Hava bugün çok güzel.",
     "The weather is awful today.",
     "The weather is very nice today.", "tr-en"),                   # flipped meaning
]


def main():
    print(f"loading checkpoint: {CKPT_PATH}")
    model = load_model(CKPT_PATH)        # bf16, GPU if available
    scores = score(model, TRIPLETS)
    print("\nCOMET-TR scores (higher = better):")
    for (src, mt, ref, direction), s in zip(TRIPLETS, scores):
        print(f"  [{direction}] {s:.3f}   mt: {mt}")


if __name__ == "__main__":
    main()
