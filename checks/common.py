"""Shared contract for every ClaimLens check. Frozen: change only if all three agree."""
from dataclasses import dataclass
from typing import Optional
from PIL import Image


@dataclass
class CheckResult:
    name: str        # "metadata" | "generated" | "edited" | "reuse" | "policy"
    status: str      # "pass" | "flag" | "unknown"
    score: float     # 0.0 to 1.0, higher = more suspicious
    reason: str      # one plain line shown to the claims handler
    image: Optional[Image.Image] = None  # heatmap or matched earlier photo


# Every check module exposes:
# def run(image_path: str, policy: dict) -> CheckResult
# policy = {"make": "Maruti Suzuki Swift", "colour": "white", "plate": "HR26AB1234"}
# Optional extra key: "claim_date" (YYYY-MM-DD), used by the metadata check.


def print_result(result: CheckResult) -> None:
    """Pretty-print a result for the `python -m checks.<name>` self-test blocks."""
    print(f"[{result.name}] {result.status.upper()}  score={result.score:.2f}")
    print(f"  {result.reason}")
    if result.image is not None:
        print(f"  (evidence image {result.image.size[0]}x{result.image.size[1]})")
