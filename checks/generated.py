"""Check 1: fully AI-generated? (owner: Krishnkant).

A pretrained Hugging Face classifier gives a whole-image "AI" probability.
Blind spot: a real photo with a small AI edit (most pixels are real), which
is what check 2 is for. Detectors also degrade on generators they never saw.
"""
import os
import sys

from PIL import Image, ImageOps

from checks.common import CheckResult, print_result

# Two candidates from the plan. Smogy won on our demo set (fewer false alarms on real photos).
# Override without editing code:  set CLAIMLENS_DETECTOR=Smogy/SMOGY-Ai-images-detector
MODEL_ID = os.getenv("CLAIMLENS_DETECTOR", "Smogy/SMOGY-Ai-images-detector")
ALT_MODEL_ID = "Organika/sdxl-detector"  # tested 29 Nov: 5/26 real photos falsely flagged vs 0/26 for Smogy
THRESHOLD = 0.7           # AI probability at or above which we flag

# Label words that mean "AI-generated" / "real" in detector configs.
AI_WORDS = ("artificial", "ai", "fake", "generated", "synthetic", "sd", "machine")
REAL_WORDS = ("human", "real", "natural", "authentic", "photo")

_pipe = None
_load_error = None


def _load():
    """Load the classifier once (first call), so importing this file stays cheap if torch is missing."""
    global _pipe, _load_error
    if _pipe is None and _load_error is None:
        try:
            from transformers import pipeline
            _pipe = pipeline("image-classification", model=MODEL_ID, device=-1)  # CPU
            _pipe(Image.new("RGB", (224, 224), (128, 128, 128)))  # warm-up: first inference is slow
        except Exception as e:
            _load_error = e
    return _pipe


def _is_ai_label(label: str) -> bool | None:
    """True if the label means AI, False if it means real, None if unclear."""
    words = label.lower().replace("-", " ").replace("_", " ").split()
    if any(w in AI_WORDS for w in words):
        return True
    if any(w in REAL_WORDS for w in words):
        return False
    return None


def ai_score(img: Image.Image) -> float:
    """Probability that the image is AI-generated, read from the model's labels."""
    pipe = _load()
    if pipe is None:
        raise RuntimeError(f"detector {MODEL_ID} failed to load: {_load_error}")
    preds = pipe(img, top_k=None)  # every label with its probability
    ai = [p["score"] for p in preds if _is_ai_label(p["label"]) is True]
    if ai:
        return float(sum(ai))
    real = [p["score"] for p in preds if _is_ai_label(p["label"]) is False]
    if real:
        return float(1 - sum(real))
    raise RuntimeError(f"cannot tell which label means AI: {[p['label'] for p in preds]}")


def run(image_path: str, policy: dict) -> CheckResult:
    try:
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
        score = ai_score(img)
        pct = f"{score * 100:.0f}%"
        if score >= THRESHOLD:
            return CheckResult("generated", "flag", score,
                               f"detector says {pct} likely AI-generated")
        return CheckResult("generated", "pass", score,
                           f"detector says {pct} likely AI-generated (below {THRESHOLD:.0%})")
    except Exception as e:
        return CheckResult("generated", "unknown", 0.0, f"could not run AI detector ({e})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m checks.generated <image>")
    print_result(run(sys.argv[1], {}))
