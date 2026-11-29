"""Offline tests for the policy comparison and verdict rules (no API key, no models).

    python -m tests.test_policy_verdict        (or: pytest tests/)
"""
from checks.common import CheckResult
from checks.policy import compare
from verdict import decide

POLICY = {"make": "Maruti Suzuki Swift", "colour": "white", "plate": "HR26AB1234"}


def photo(**kw):
    base = {"make": "Maruti Suzuki", "model": "Swift", "colour": "white",
            "plate": "HR 26 AB 1234", "confidence": 0.9}
    base.update(kw)
    return base


def test_policy_match():
    assert compare(POLICY, photo()).status == "pass"


def test_policy_brand_aliases_and_synonyms():
    assert compare(POLICY, photo(make="Suzuki", model="Swift")).status == "pass"
    assert compare({"make": "Maruti Swift"}, photo(make="Suzuki Swift", model=None)).status == "pass"
    assert compare({"make": "Swift", "colour": "grey"}, photo(colour="Silver")).status == "pass"
    assert compare({"colour": "red"}, photo(colour="maroon")).status == "pass"
    assert compare({"colour": "white"}, photo(colour="Pearl Arctic White")).status == "pass"
    # Found live: Gemini reads "Grand Starex" for a policy written "Hyundai Starex".
    assert compare({"make": "Hyundai Starex"},
                   photo(make="Hyundai Grand Starex", model="Grand Starex")).status == "pass"


def test_policy_mismatches():
    r = compare(POLICY, photo(colour="red"))
    assert r.status == "flag" and "colour" in r.reason
    r = compare(POLICY, photo(make="Hyundai", model="Creta"))
    assert r.status == "flag" and "make" in r.reason
    r = compare(POLICY, photo(make="Maruti Suzuki", model="Baleno"))
    assert r.status == "flag" and "Baleno" in r.reason
    r = compare({"make": "Hyundai i20"}, photo(make="Hyundai", model="Creta"))
    assert r.status == "flag"
    r = compare({"make": "Maruti Suzuki Grand Vitara"}, photo(make="Hyundai", model="Grand i10"))
    assert r.status == "flag"
    r = compare(POLICY, photo(plate="DL3CAB0001"))
    assert r.status == "flag" and "plate" in r.reason


def test_policy_unreadable_never_accuses():
    assert compare(POLICY, photo(confidence=0.3)).status == "unknown"
    assert compare(POLICY, photo(confidence="high")).status == "unknown"
    assert compare(POLICY, photo(plate="unknown", colour="N/A")).status == "pass"
    assert compare(POLICY, photo(make=None, model=None, colour=None, plate=None)).status == "unknown"


def R(name, status):
    return CheckResult(name, status, 0.0, "")


ALL_PASS = [R(n, "pass") for n in ("metadata", "generated", "edited", "reuse", "policy")]


def with_(name, status):
    return [R(r.name, status) if r.name == name else r for r in ALL_PASS]


def test_verdict_colours():
    assert decide(ALL_PASS)[0] == "green"
    assert decide(with_("generated", "flag")) == ("red", "Likely AI-generated")
    assert decide(with_("edited", "flag"))[0] == "orange"
    assert decide(with_("reuse", "flag"))[0] == "orange"
    assert decide(with_("policy", "flag"))[0] == "orange"
    assert "real" not in " ".join(decide(x)[1].lower() for x in (ALL_PASS, with_("edited", "flag")))


def test_verdict_does_not_go_green_when_pixel_checks_failed():
    assert decide(with_("generated", "unknown"))[0] == "grey"
    assert decide(with_("edited", "unknown"))[0] == "grey"
    # Stripped metadata, empty past-claims folder or no policy typed in: still green.
    assert decide(with_("metadata", "unknown"))[0] == "green"
    assert decide(with_("policy", "unknown"))[0] == "green"
    # A flag still wins over a failed check.
    res = with_("generated", "unknown")
    res[3] = R("reuse", "flag")
    assert decide(res)[0] == "orange"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
