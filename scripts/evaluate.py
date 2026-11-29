"""Run every check on every demo image and print the results-slide table.

    python -m scripts.evaluate                 # all of data/demo/
    python -m scripts.evaluate --csv           # also write results.csv

Real photos must come back green (grey or orange counts as a false alarm).
A fake counts as caught if the verdict is red or orange; the table also
shows which checks fired on the caught ones. Policy is skipped here (no
policy fields), so this measures the pixel, reuse and metadata checks.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from checks import edited, generated, metadata, reuse  # noqa: E402
from verdict import decide  # noqa: E402

DEMO = ROOT / "data" / "demo"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    rows, tally = [], defaultdict(lambda: [0, 0])
    by_check = defaultdict(Counter)  # which checks fired on the caught fakes
    for folder in ["real", "edited", "generated", "reused"]:
        for p in sorted((DEMO / folder).glob("*")):
            if p.suffix.lower() not in EXTS:
                continue
            results = [m.run(str(p), {}) for m in (metadata, generated, edited, reuse)]
            colour, headline = decide(results)
            caught_by = [r.name for r in results if r.status == "flag"]
            if folder == "real":
                ok = colour == "green"
            else:  # a fake is caught if any check sends it away from green
                ok = colour in ("red", "orange")
            tally[folder][0] += ok
            tally[folder][1] += 1
            if ok and folder != "real":
                by_check[folder].update(caught_by)
            rows.append({"folder": folder, "file": p.name, "verdict": colour, "ok": ok,
                         "flagged_by": " ".join(caught_by),
                         **{f"{r.name}": f"{r.status} {r.score:.2f}" for r in results},
                         "headline": headline})
            print(f"{'OK ' if ok else 'MISS'} {folder:9} {p.name:40} {colour:6} "
                  + "  ".join(f"{r.name}={r.status}:{r.score:.2f}" for r in results))

    print("\nResults (tiny self-made set; say so on the slide)")
    print("| Set | Count | Outcome | Caught by |\n|---|---|---|---|")
    for folder, (ok, n) in tally.items():
        what = "passed green" if folder == "real" else "caught"
        who = ", ".join(f"{k} {v}" for k, v in by_check[folder].most_common()) or "-"
        print(f"| {folder} | {n} | {ok}/{n} {what} | {who} |")

    if "--csv" in sys.argv and rows:
        with open(ROOT / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nwrote results.csv")


if __name__ == "__main__":
    main()
