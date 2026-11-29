"""Check 2: edited region? (owner: Krishnkant). Error Level Analysis (ELA).

Idea: re-save the photo as JPEG and see how much each area changes. Areas that
were compressed together change by similar amounts; a pasted or inpainted
region was compressed a different number of times, so it stands out.

Detailed areas (sharp edges, shattered glass) naturally change more than
smooth or blurred ones, so we divide each ~112 px region's error by how
detailed that region is, then compare with the photo's own typical ratio.
That stops a sharp subject on a blurred background from lighting up.

Blind spots (say so to judges): fully generated images (nothing to compare
against, which is check 1's job), photos recompressed many times (WhatsApp),
and modern AI inpainting that re-renders the whole frame. TruFor is the
stronger production tool; ELA is the 20-line fallback the plan allows.
"""
import io
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from checks.common import CheckResult, print_result

JPEG_QUALITY = 90        # quality used for the re-save
BLOCK = 16               # measure error in BLOCK x BLOCK pixel tiles
REGION = 7               # average tiles over REGION x REGION windows (~112 px), so single sharp edges don't count
REL_FACTOR = 3.0         # a region is anomalous if its error-per-detail > REL_FACTOR x the photo's median
TEX_EPS = 2.0            # added to the detail measure so near-flat regions don't divide by ~0
ABS_MIN = 1.5            # ignore regions whose raw error is below this (0-255): a photo saved at
                         # JPEG_QUALITY itself has ~0 error everywhere, and ratios of ~0 are noise
FRAC_FULL = 0.06         # anomalous share of the photo that maps to score 1.0
THRESHOLD = 0.5          # flag at score >= this (i.e. >= 3% of the photo anomalous)
# Tuned 29 Nov on 26 real photos (0 flagged) and 15 test splices (7 caught). Small set: retune with more.
OVERLAY_ALPHA = 0.5      # heatmap opacity over the original
MAX_SIDE = 2400          # downscale huge photos for speed (after ELA, only for the overlay)


def _ela_tiles(img: Image.Image) -> np.ndarray:
    """Return the mean ELA error per tile, shape (rows, cols)."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY)
    resaved = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    diff = np.abs(np.asarray(img, np.int16) - np.asarray(resaved, np.int16)).max(axis=2)
    h, w = diff.shape
    rows, cols = h // BLOCK, w // BLOCK
    diff = diff[: rows * BLOCK, : cols * BLOCK].astype(np.float32)
    return diff.reshape(rows, BLOCK, cols, BLOCK).mean(axis=(1, 3))


def _detail_tiles(img: Image.Image) -> np.ndarray:
    """Mean absolute Laplacian per tile: how much fine detail each tile has."""
    g = np.asarray(img.convert("L"), np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    lap = np.pad(lap, 1)
    h, w = lap.shape
    rows, cols = h // BLOCK, w // BLOCK
    return lap[: rows * BLOCK, : cols * BLOCK].reshape(rows, BLOCK, cols, BLOCK).mean(axis=(1, 3))


def _box_mean(tiles: np.ndarray, k: int) -> np.ndarray:
    """Mean over a k x k window around each tile (integral-image trick, same shape out)."""
    p = np.pad(tiles, k // 2, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(p, 0), 1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _heatmap(img: Image.Image, tiles: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Red overlay: brightness = ELA error, anomalous tiles at full strength."""
    rows, cols = tiles.shape
    level = np.clip(tiles / max(tiles.max(), 1e-6), 0, 1) * 0.4  # faint everywhere
    level[mask] = 1.0                                             # strong on suspects
    heat = Image.fromarray((level * 255).astype(np.uint8), "L")
    heat = heat.resize((cols * BLOCK, rows * BLOCK), Image.BILINEAR).filter(ImageFilter.GaussianBlur(BLOCK // 2))
    base = img.crop((0, 0, cols * BLOCK, rows * BLOCK))
    red = Image.new("RGB", base.size, (255, 0, 0))
    alpha = heat.point(lambda v: int(v * OVERLAY_ALPHA))
    out = Image.composite(red, base, alpha)
    if max(out.size) > MAX_SIDE:
        out.thumbnail((MAX_SIDE, MAX_SIDE))
    return out


def analyse(img: Image.Image) -> tuple[float, float, Image.Image]:
    """Return (score, anomalous fraction, heatmap) for an RGB image."""
    tiles = _ela_tiles(img)
    if tiles.size == 0:
        raise ValueError("image too small for ELA")
    k = min(REGION, *tiles.shape) | 1
    regional = _box_mean(tiles, k)
    ratio = regional / (_box_mean(_detail_tiles(img), k) + TEX_EPS)
    mask = (ratio > REL_FACTOR * float(np.median(ratio))) & (regional > ABS_MIN)
    frac = float(mask.mean())
    score = min(1.0, frac / FRAC_FULL)
    return score, frac, _heatmap(img, tiles, mask)


def run(image_path: str, policy: dict) -> CheckResult:
    try:
        with Image.open(image_path) as img:
            fmt = img.format or "?"
            img = ImageOps.exif_transpose(img).convert("RGB")
        score, frac, heat = analyse(img)
        note = "" if fmt == "JPEG" else f" ({fmt} file: ELA is less reliable on non-JPEG)"
        if score >= THRESHOLD:
            return CheckResult("edited", "flag", score,
                               f"{frac:.1%} of the photo compresses differently from the rest; "
                               f"see red areas{note}", heat)
        return CheckResult("edited", "pass", score,
                           f"no region stands out under error level analysis "
                           f"({frac:.1%} anomalous){note}", heat)
    except Exception as e:
        return CheckResult("edited", "unknown", 0.0, f"could not run error level analysis ({e})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m checks.edited <image> [save_heatmap.png]")
    r = run(sys.argv[1], {})
    print_result(r)
    if len(sys.argv) > 2 and r.image is not None:
        r.image.save(sys.argv[2])
        print(f"  heatmap saved to {sys.argv[2]}")
