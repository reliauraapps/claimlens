"""Check 0: metadata and provenance (owner: Shreyas).

Metadata only ever raises suspicion. Missing EXIF proves nothing, because
WhatsApp and most upload paths strip it, so that case is "unknown", never "flag".
"""
import sys
from datetime import date, datetime

from PIL import Image

from checks.common import CheckResult, print_result

# Software-tag substrings that point to an AI generator or an editor.
SUSPECT_SOFTWARE = [
    "DALL", "Midjourney", "Stable Diffusion", "Firefly", "Photoshop", "Gemini",
    "Imagen", "ChatGPT", "OpenAI", "GIMP", "Lightroom", "Snapseed", "Picsart",
    "Canva", "Leonardo", "Flux", "ComfyUI", "Automatic1111",
]

# Byte markers in the file that say a generative model made the image (IPTC
# digital source type, written by OpenAI, Google, Adobe and others, usually
# inside a C2PA manifest). A bare C2PA manifest is NOT suspicious on its own:
# some phones (e.g. Pixel 10) sign every real camera photo with one.
AI_MARKERS = [
    (b"compositeWithTrainedAlgorithmicMedia", "provenance tag says part of the image was AI-generated"),
    (b"trainedAlgorithmicMedia", "provenance tag says the image was made by a generative model"),
]
C2PA_MARKER = b"c2pa"

FLAG_SCORE = 0.8           # score when a generator / editor tag is found
STRIPPED_SCORE = 0.3       # score when camera info is missing
DATE_AFTER_CLAIM_SCORE = 0.7

# EXIF tag ids (Pillow's getexif() keys)
TAG_MAKE, TAG_MODEL, TAG_SOFTWARE, TAG_DATETIME = 271, 272, 305, 306
TAG_DATETIME_ORIGINAL = 36867  # lives in the Exif sub-IFD
EXIF_IFD = 0x8769


def _read_markers(image_path: str) -> tuple[str | None, bool]:
    """Scan raw bytes for provenance markers (cheap: no c2pa library needed).
    Returns (AI-marker reason or None, whether a C2PA manifest is present)."""
    with open(image_path, "rb") as f:
        raw = f.read()
    for marker, meaning in AI_MARKERS:
        if marker in raw:
            return meaning, True
    return None, C2PA_MARKER in raw


def _capture_date(exif) -> date | None:
    """Return the capture date from EXIF, if any."""
    raw = exif.get_ifd(EXIF_IFD).get(TAG_DATETIME_ORIGINAL) or exif.get(TAG_DATETIME)
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw).strip()[:19], "%Y:%m:%d %H:%M:%S").date()
    except ValueError:
        return None


def run(image_path: str, policy: dict) -> CheckResult:
    try:
        # 1. Provenance markers embedded by generators (OpenAI, Google, Adobe add these).
        ai_marker, has_c2pa = _read_markers(image_path)
        if ai_marker:
            return CheckResult("metadata", "flag", FLAG_SCORE, ai_marker)

        with Image.open(image_path) as img:
            exif = img.getexif()
            # PNG text chunks: Stable Diffusion UIs write the prompt into "parameters".
            info_text = " ".join(str(v) for v in img.info.values() if isinstance(v, (str, bytes)))

        # 2. Software tag (or PNG text) naming a generator or editing tool.
        software = str(exif.get(TAG_SOFTWARE, "")) + " " + info_text
        for tool in SUSPECT_SOFTWARE:
            if tool.lower() in software.lower():
                return CheckResult("metadata", "flag", FLAG_SCORE,
                                   f"file metadata names an AI or editing tool: {tool}")
        if "parameters" in (img.info or {}) or "prompt" in (img.info or {}):
            return CheckResult("metadata", "flag", FLAG_SCORE,
                               "PNG metadata contains a generation prompt")

        # 3. Capture date after the claim date (optional policy field).
        captured = _capture_date(exif)
        claim_date = (policy or {}).get("claim_date")
        if captured and claim_date:
            try:
                claimed = datetime.strptime(str(claim_date).strip(), "%Y-%m-%d").date()
                if captured > claimed:
                    return CheckResult("metadata", "flag", DATE_AFTER_CLAIM_SCORE,
                                       f"photo taken {captured} but claim dated {claimed}")
            except ValueError:
                pass  # bad date typed in; ignore rather than fail

        # 4. Camera make/model present or not.
        make = str(exif.get(TAG_MAKE, "")).strip("\x00 ").strip()
        model = str(exif.get(TAG_MODEL, "")).strip("\x00 ").strip()
        if not make and not model:
            return CheckResult("metadata", "unknown", STRIPPED_SCORE,
                               "no camera information; metadata may be stripped")

        when = f", taken {captured}" if captured else ""
        if has_c2pa:
            when += "; content credentials present"
        return CheckResult("metadata", "pass", 0.0,
                           f"camera: {make} {model}".strip() + when)
    except Exception as e:  # never raise into the app
        return CheckResult("metadata", "unknown", 0.0, f"could not read metadata ({e})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m checks.metadata <image> [claim_date YYYY-MM-DD]")
    pol = {"claim_date": sys.argv[2]} if len(sys.argv) > 2 else {}
    print_result(run(sys.argv[1], pol))
