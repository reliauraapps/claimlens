"""Check 3: seen before? (owner: Shreyas).

Perceptual hash (pHash) of the photo vs every photo in data/past_claims/.
pHash survives recompression, resizing and small colour changes; we also hash
the horizontal flip, since flipping is the cheapest way to disguise a reuse.
Catches the Gwalior pattern: the same damage photo filed on separate claims.
"""
import sys
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

from checks.common import CheckResult, print_result

PAST_CLAIMS_DIR = Path(__file__).resolve().parent.parent / "data" / "past_claims"
MAX_DISTANCE = 8          # Hamming distance (of 64 bits) at or below which we call it a match
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CROPS = (0.0, 0.05, 0.10)  # also index centre crops of each past photo, so a cropped re-upload still matches
BORDER_STD = 6.0          # rows/columns flatter than this at the edges are borders (screenshot bars)


def _trim_borders(img: Image.Image) -> Image.Image:
    """Cut away flat bars around the photo (screenshots, letterboxing, status bar)."""
    # Twice, rows then columns on what's left: a status bar along the top would
    # otherwise make the black side bars look "varied" and keep them.
    for _ in range(2):
        g = np.asarray(img.convert("L"), np.float32)
        rows = np.where(g.std(axis=1) > BORDER_STD)[0]
        if len(rows) < 16:
            return img
        img = img.crop((0, rows[0], img.width, rows[-1] + 1))
        g = np.asarray(img.convert("L"), np.float32)
        cols = np.where(g.std(axis=0) > BORDER_STD)[0]
        if len(cols) < 16:
            return img
        img = img.crop((cols[0], 0, cols[-1] + 1, img.height))
    return img


def _centre_crop(img: Image.Image, frac: float) -> Image.Image:
    if not frac:
        return img
    w, h = img.size
    dx, dy = int(w * frac), int(h * frac)
    return img.crop((dx, dy, w - dx, h - dy))


def _hashes(img: Image.Image) -> list[imagehash.ImageHash]:
    img = _trim_borders(ImageOps.exif_transpose(img).convert("RGB"))
    return [imagehash.phash(_centre_crop(img, f)) for f in CROPS]


def _build_index() -> dict[str, list[imagehash.ImageHash]]:
    """Hash every past-claim photo once, at import."""
    index = {}
    if not PAST_CLAIMS_DIR.exists():
        return index
    for p in sorted(PAST_CLAIMS_DIR.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            try:
                with Image.open(p) as img:
                    index[p.name] = _hashes(img)
            except Exception:
                pass  # skip unreadable files rather than break the check
    return index


INDEX = _build_index()


def reload_index() -> int:
    """Re-hash the folder (call after adding past claims while the app runs)."""
    global INDEX
    INDEX = _build_index()
    return len(INDEX)


def run(image_path: str, policy: dict) -> CheckResult:
    try:
        if not INDEX:
            return CheckResult("reuse", "unknown", 0.0, "no past claims indexed in data/past_claims/")

        with Image.open(image_path) as img:
            img = _trim_borders(ImageOps.exif_transpose(img).convert("RGB"))
            h = imagehash.phash(img)
            h_flip = imagehash.phash(ImageOps.mirror(img))

        # Closest past claim over both orientations.
        best_name, best_dist, flipped = None, 65, False
        for name, past_hashes in INDEX.items():
            for past in past_hashes:
                for dist, is_flip in ((h - past, False), (h_flip - past, True)):
                    if dist < best_dist:
                        best_name, best_dist, flipped = name, dist, is_flip

        if best_dist <= MAX_DISTANCE:
            how = ", mirrored" if flipped else ""
            matched = Image.open(PAST_CLAIMS_DIR / best_name).convert("RGB")
            return CheckResult("reuse", "flag", 1 - best_dist / 64,
                               f"matches past claim {best_name} (distance {best_dist}{how})",
                               matched)
        return CheckResult("reuse", "pass", max(0.0, 1 - best_dist / 64) * 0.5,
                           f"no match in {len(INDEX)} past claims (closest distance {best_dist})")
    except Exception as e:
        return CheckResult("reuse", "unknown", 0.0, f"could not run reuse check ({e})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m checks.reuse <image>")
    print_result(run(sys.argv[1], {}))
