"""Make disguised copies of past-claim photos for data/demo/reused/ (owner: Shreyas).

Each variant imitates a cheap trick a fraudster might use to re-file a photo:
recompress, crop ~5%, mirror, "screenshot" (border + resize), colour shift.

    python -m scripts.make_reused_variants            # uses the first 5 past claims
    python -m scripts.make_reused_variants car3.jpg   # one specific past claim
"""
import io
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PAST = ROOT / "data" / "past_claims"
OUT = ROOT / "data" / "demo" / "reused"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def recompress(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=55)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def crop5(img):
    w, h = img.size
    dx, dy = int(w * 0.05), int(h * 0.05)
    return img.crop((dx, dy, w - dx, h - dy))


def mirror(img):
    return ImageOps.mirror(img)


def screenshot(img):
    # Phone screenshot: scaled down, letterboxed in black bars, status-bar strip on top.
    small = img.copy()
    small.thumbnail((1080, 1080))
    canvas = Image.new("RGB", (1080, 2340), (0, 0, 0))
    canvas.paste((40, 40, 40), (0, 0, 1080, 90))
    canvas.paste(small, ((1080 - small.width) // 2, (2340 - small.height) // 2))
    return canvas


def colour_shift(img):
    img = ImageEnhance.Color(img).enhance(1.25)
    return ImageEnhance.Brightness(img).enhance(1.08)


VARIANTS = {"recompressed": recompress, "crop5": crop5, "mirrored": mirror,
            "screenshot": screenshot, "colour": colour_shift}


def main():
    sources = [PAST / a for a in sys.argv[1:]] or sorted(
        p for p in PAST.iterdir() if p.suffix.lower() in EXTS)[:5]
    if not sources:
        sys.exit(f"no photos in {PAST}; add past-claim photos first")
    OUT.mkdir(parents=True, exist_ok=True)
    # One variant per source photo (cycled), so each trick is tested at least once.
    for i, src in enumerate(sources):
        kind, fn = list(VARIANTS.items())[i % len(VARIANTS)]
        with Image.open(src) as img:
            out = fn(ImageOps.exif_transpose(img).convert("RGB"))
        dest = OUT / f"{src.stem}__{kind}.jpg"
        out.save(dest, "JPEG", quality=90)
        print(f"{src.name} -> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
