# ClaimLens: motor claim photo check

Before you pay a motor claim, ClaimLens tells you in seconds whether the damage
photo was generated, edited, reused, or doesn't match the insured car, and shows you where.

| Check | File | Tool | Catches | Blind spot |
|---|---|---|---|---|
| 0. Metadata | `checks/metadata.py` | Pillow EXIF + provenance byte scan | AI/editor software tags, IPTC "trained model" tags, capture date after claim date | Stripped metadata (so it never clears a photo) |
| 1. AI-generated | `checks/generated.py` | HF `Organika/sdxl-detector` (alt: `Smogy/SMOGY-Ai-images-detector`) | Fully generated crash scenes | Small edits on real photos |
| 2. Edited region | `checks/edited.py` | Error Level Analysis heatmap | Pasted / inpainted dents, altered plates | Fully generated images, heavy recompression |
| 3. Seen before | `checks/reuse.py` | `imagehash` pHash (+ mirror) vs `data/past_claims/` | Same photo reused across claims | First-time fakes |
| 4. Matches policy | `checks/policy.py` | Gemini Flash vision, JSON out | Wrong make, colour, plate | Fakes built on the right car |

Verdict (`verdict.py`): **red** if check 1 flags; **orange** if 0, 2, 3 or 4 flags; else
**green "No signs of manipulation found"**. We never say "real".

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # then put the Gemini key in LLM_API_KEY
python app.py                     # opens http://127.0.0.1:7860
```

Tip: the repo sits in OneDrive here; a venv with torch is ~1 GB, so keep it outside the synced folder
(e.g. `python -m venv %USERPROFILE%\.venvs\claimlens`).

The first run downloads the AI detector (~350 MB) from Hugging Face.

## Test one check alone

```bash
python -m checks.metadata data/demo/real/car1.jpg 2026-11-29
python -m checks.generated data/demo/generated/crash1.png
python -m checks.edited data/demo/edited/dent1.jpg heatmap.png
python -m checks.reuse data/demo/reused/car1__mirrored.jpg
python -m checks.policy data/demo/real/car1.jpg "Maruti Suzuki Swift" white HR26AB1234
```

## Demo data and results

1. Put ~20 past-claim damage photos in `data/past_claims/`.
2. `python -m scripts.make_reused_variants` writes disguised copies into `data/demo/reused/`.
3. Add 10 real damage photos (not past claims) to `data/demo/real/`, AI-edited ones to
   `data/demo/edited/`, generated ones to `data/demo/generated/`.
4. `python -m scripts.evaluate --csv` prints the results-slide table.

Tune thresholds (constants at the top of each check) until every real photo is green.
Switch detector without editing code: `set CLAIMLENS_DETECTOR=Smogy/SMOGY-Ai-images-detector`.
