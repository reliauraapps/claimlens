"""ClaimLens: motor claim photo check (owner: Suganthini). Run: python app.py"""
import importlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gradio as gr

from checks.common import CheckResult
from verdict import ACTIONS, decide, not_checked

DEMO = Path(__file__).resolve().parent / "data" / "demo"
MAX_REASON = 220  # long API errors would wreck the table
CHECK_NAMES = ["metadata", "generated", "edited", "reuse", "policy"]
LABELS = {"metadata": "0. Metadata", "generated": "1. AI-generated", "edited": "2. Edited region",
          "reuse": "3. Seen before", "policy": "4. Matches policy"}
ICONS = {"pass": "✅", "flag": "⚠️", "unknown": "❔"}
COLOURS = {"red": "#c62828", "orange": "#e65100", "green": "#2e7d32", "grey": "#546e7a"}

# Import every check once at startup; a broken module becomes an "unknown" result, not a crash.
MODULES, IMPORT_ERRORS = {}, {}
for name in CHECK_NAMES:
    try:
        MODULES[name] = importlib.import_module(f"checks.{name}")
    except Exception as e:
        IMPORT_ERRORS[name] = str(e)

if "generated" in MODULES:  # load the detector now so the first click isn't slow
    try:
        MODULES["generated"]._load()
    except Exception:
        pass


def _safe_run(name: str, image_path: str, policy: dict) -> CheckResult:
    if name not in MODULES:
        return CheckResult(name, "unknown", 0.0, f"check failed to load ({IMPORT_ERRORS.get(name)})")
    try:
        return MODULES[name].run(image_path, policy)
    except Exception as e:
        return CheckResult(name, "unknown", 0.0, f"check crashed ({e})")


def _clean(text: str) -> str:
    """One line, no table-breaking pipes, capped length (Gemini errors can be huge)."""
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= MAX_REASON else text[: MAX_REASON - 1] + "…"


def demo_examples() -> list[list[str]]:
    """One-click demo rows from data/demo/<folder>/. Optional data/demo/policies.json maps
    "real/car1.jpg" -> {"make": ..., "colour": ..., "plate": ..., "claim_date": ...}."""
    try:
        policies = json.loads((DEMO / "policies.json").read_text(encoding="utf-8"))
    except Exception:
        policies = {}
    rows = []
    for folder in ["real", "edited", "generated", "reused"]:
        for p in sorted((DEMO / folder).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                pol = policies.get(f"{folder}/{p.name}", {})
                rows.append([str(p), pol.get("make", ""), pol.get("colour", ""),
                             pol.get("plate", ""), pol.get("claim_date", "")])
    return rows


def clear_history():
    if "reuse" not in MODULES:
        return "Reuse check not loaded."
    n = MODULES["reuse"].clear_history()
    return f"Claim history cleared ({n} photo{'s' if n != 1 else ''} forgotten). Past claims folder kept."


def run_checks(image_path, make, colour, plate, claim_date, remember=True):
    if not image_path:
        return "<p>Upload a damage photo first.</p>", "", []
    policy = {"make": make or "", "colour": colour or "", "plate": plate or "",
              "claim_date": claim_date or ""}
    t0 = time.time()
    # The checks are independent, so run them in parallel: no check can hide another's result.
    with ThreadPoolExecutor(len(CHECK_NAMES)) as pool:
        results = list(pool.map(lambda n: _safe_run(n, image_path, policy), CHECK_NAMES))
    colour_key, headline = decide(results)
    # Save this photo to the claim history AFTER checking, so sending it again is caught.
    if remember and "reuse" in MODULES:
        MODULES["reuse"].remember(image_path)
    skipped = not_checked(results)
    small_print = (f"<div style='font-size:13px;opacity:.8;margin-top:6px'>Not checked: "
                   f"{', '.join(LABELS.get(n, n) for n in skipped)}</div>") if skipped else ""

    banner = (f"<div style='background:{COLOURS.get(colour_key, '#546e7a')};color:white;padding:18px 22px;"
              f"border-radius:10px;font-family:sans-serif'>"
              f"<div style='font-size:13px;letter-spacing:1px;opacity:.85'>{colour_key.upper()}</div>"
              f"<div style='font-size:26px;font-weight:700;margin:4px 0'>{headline}</div>"
              f"<div style='font-size:15px'>{ACTIONS.get(colour_key, '')} "
              f"<span style='opacity:.75'>({time.time() - t0:.1f}s)</span></div>{small_print}</div>")

    lines = ["| Check | Result | Score | Why |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {LABELS.get(r.name, r.name)} | {ICONS.get(r.status, '')} {r.status} "
                     f"| {r.score:.2f} | {_clean(r.reason)} |")

    gallery = []
    for r in results:
        if r.image is None:
            continue
        if r.name == "edited":
            caption = ("2. Edited region: red = compresses differently, check here" if r.status == "flag"
                       else "2. Edited region: ELA heatmap (nothing stood out)")
        elif r.name == "reuse":
            caption = f"3. Seen before: earlier claim photo ({_clean(r.reason)})"
        else:
            caption = f"{LABELS.get(r.name, r.name)}: evidence"
        gallery.append((r.image, caption))
    return banner, "\n".join(lines), gallery


with gr.Blocks(title="ClaimLens: motor claim photo check") as demo:
    gr.Markdown("# ClaimLens: motor claim photo check\n"
                "Before you pay a motor own-damage claim: was the photo generated, edited, "
                "reused, or of a different car? Five independent checks, one verdict with evidence.")
    with gr.Row():
        with gr.Column(scale=1):
            # image_mode=None: pass the uploaded file through untouched. With the default "RGB",
            # gradio re-encodes RGBA/palette PNGs, stripping the metadata check 0 needs.
            photo = gr.Image(type="filepath", image_mode=None,
                             label="Damage photo (upload the original file)")
            make = gr.Textbox(label="Policy: make and model", placeholder="Maruti Suzuki Swift")
            colour = gr.Textbox(label="Policy: colour", placeholder="white")
            plate = gr.Textbox(label="Policy: registration plate", placeholder="HR26AB1234")
            claim_date = gr.Textbox(label="Claim date (optional, YYYY-MM-DD)", placeholder="2026-11-29")
            remember = gr.Checkbox(value=True, label="Add this photo to the claim history after checking")
            go = gr.Button("Check photo", variant="primary")
            with gr.Row():
                clear_btn = gr.Button("Clear claim history", size="sm")
            clear_msg = gr.Markdown()
        with gr.Column(scale=2):
            banner = gr.HTML()
            table = gr.Markdown()
            gallery = gr.Gallery(label="Evidence", columns=2, height="auto")
    examples = demo_examples()
    if examples:
        gr.Examples(examples, [photo, make, colour, plate, claim_date], label="Demo claims")
    go.click(run_checks, [photo, make, colour, plate, claim_date, remember], [banner, table, gallery])
    clear_btn.click(clear_history, None, clear_msg)

if __name__ == "__main__":
    demo.launch()
