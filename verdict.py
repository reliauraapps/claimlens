"""Verdict rules (owner: Suganthini). No trained combiner: any flag sets the colour.

We never say "real" or "fraud". Green means we found no evidence; orange sends
the claim to a surveyor; red recommends a rejection review. Grey means a core
pixel check could not run, so "no signs found" would be an empty promise.
"""
from checks.common import CheckResult

ORANGE_CHECKS = {
    "edited": "edited region found",
    "reuse": "photo used in an earlier claim",
    "policy": "photo doesn't match the policy",
    "metadata": "file metadata points to AI or editing software",
}

# Without these two, nothing has looked at the pixels; we refuse to call it green.
CORE_CHECKS = {"generated": "AI detector", "edited": "edit detector"}

ACTIONS = {
    "red": "Recommend rejection review.",
    "orange": "Send to surveyor.",
    "grey": "Review manually.",
    "green": "Fast-track.",
}


def decide(results: list[CheckResult]) -> tuple[str, str]:
    """Return (colour, headline) from the five check results."""
    flagged = {r.name for r in results if r.status == "flag"}
    unknown = {r.name for r in results if r.status == "unknown"}
    if "generated" in flagged:
        return "red", "Likely AI-generated"
    reasons = [text for name, text in ORANGE_CHECKS.items() if name in flagged]
    if reasons:
        headline = "; ".join(reasons)
        return "orange", headline[0].upper() + headline[1:]
    missing = [label for name, label in CORE_CHECKS.items() if name in unknown]
    if missing:
        return "grey", f"Incomplete: {' and '.join(missing)} could not run"
    return "green", "No signs of manipulation found"


def not_checked(results: list[CheckResult]) -> list[str]:
    """Names of checks that returned "unknown", for the small print under the banner."""
    return [r.name for r in results if r.status == "unknown"]
