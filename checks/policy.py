"""Check 4: does the photo show the insured car? (owner: Suganthini).

A vision LLM (Gemini Flash, via OpenRouter or direct) reads make, colour and plate from the photo;
we compare them with the policy record. Low-confidence reads return
"could not verify", never "mismatch", so a bad read can't accuse anyone.
Blind spot: a fake built on a photo of the right car.
"""
import base64
import io
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageOps

from checks.common import CheckResult, print_result

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Tried in order until one answers. Tested 29 Nov 2026 with the team key: 3.5-flash 5/5
# (4-8 s, free tier 429s after ~5 rapid calls), 3.1-flash-lite 5/5 (~2 s). Not usable:
# gemini-flash-latest and 2.5-flash (404), 3.8-flash (hangs, 504). Override with GEMINI_MODEL.
MODELS = [m for m in (os.getenv("GEMINI_MODEL"), "gemini-3.5-flash", "gemini-3.1-flash-lite") if m]
# Preferred path (paid key): OpenRouter, same Gemini models. Used first when OPENROUTER_API_KEY is set.
OPENROUTER_MODELS = [m for m in (os.getenv("OPENROUTER_MODEL"), "google/gemini-3.5-flash",
                                 "google/gemini-3.1-flash-lite") if m]
MIN_CONFIDENCE = 0.5
MISMATCH_SCORE = 0.8
TIMEOUT_MS = 20_000       # per LLM call, so a slow API can't freeze the demo
MAX_LLM_SIDE = 1600       # longest side of the copy sent to the LLM

# Values the model sometimes writes instead of null: treat as "not read".
NOT_READ = {"", "null", "none", "unknown", "unreadable", "n/a", "na", "not visible", "unclear"}

# Brand names that mean the same maker (Indian market badges differ from policy wording).
BRAND_ALIASES = {"suzuki": "maruti", "maruti suzuki": "maruti", "tata motors": "tata",
                 "mahindra & mahindra": "mahindra", "vw": "volkswagen", "mercedes-benz": "mercedes",
                 "mercedes benz": "mercedes", "benz": "mercedes"}

PROMPT = """You are helping an insurance claims handler. Look at this photo of a car.
Return JSON only, with exactly these keys:
{"make": brand and model as written on the car or best identification (e.g. "Maruti Suzuki Swift"), or null,
 "model": model name only, or null,
 "colour": main body colour as one common word (white, black, silver, grey, red, blue, ...), or null,
 "plate": registration plate text exactly as visible, or null if not readable,
 "damage_location": short description of where the damage is, or null,
 "confidence": number 0 to 1, how sure you are about make and colour}
Do not guess the plate: use null unless you can read every character."""

COLOUR_SYNONYMS = {
    "gray": "grey", "silver": "grey", "metallic grey": "grey", "gunmetal": "grey",
    "maroon": "red", "burgundy": "red", "wine": "red",
    "navy": "blue", "dark blue": "blue", "sky blue": "blue",
    "off white": "white", "off-white": "white", "pearl white": "white", "cream": "white",
    "golden": "gold", "beige": "gold", "champagne": "gold",
}

_client = None


def _norm_colour(c: str) -> str:
    c = c.strip().lower()
    if c in COLOUR_SYNONYMS:
        return COLOUR_SYNONYMS[c]
    # "pearl arctic white" -> "white": use the last word that we know
    for word in reversed(c.split()):
        word = COLOUR_SYNONYMS.get(word, word)
        if word in {"white", "black", "grey", "red", "blue", "green", "yellow", "orange",
                    "brown", "gold", "purple"}:
            return word
    return c


def _norm_plate(p: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", p.upper())


def _norm_make(s: str) -> str:
    """Lower-case and map brand aliases: "Suzuki Swift" and "Maruti Suzuki Swift" -> "maruti swift"."""
    s = " ".join(s.lower().split())
    for alias in sorted(BRAND_ALIASES, key=len, reverse=True):  # longest first
        s = re.sub(rf"\b{re.escape(alias)}\b", BRAND_ALIASES[alias], s)
    s = " ".join(s.replace("-", " ").split())
    return re.sub(r"\b(\w+) \1\b", r"\1", s)  # "maruti maruti" -> "maruti"


def _is_read(value) -> bool:
    return value is not None and str(value).strip().lower() not in NOT_READ


def _make_matches(policy_make: str, photo_make: str, photo_model: str = "") -> bool:
    a, b = _norm_make(policy_make), _norm_make(photo_make)
    m = _norm_make(photo_model or "")
    if m and m not in b:
        b = f"{b} {m}"  # full "brand model" as read from the photo
    words_a, words_b = set(a.split()), set(b.split())
    # "Hyundai" vs "Hyundai i20", "Suzuki Swift" vs "Maruti Suzuki Swift" (word subsets)
    if words_a <= words_b or words_b <= words_a:
        return True
    # Words too generic to identify a model ("Grand Vitara" is not a "Grand i10").
    stop = {"the", "car", "new", "motors", "motor", "grand", "plus", "sport", "pro", "max"}
    if m:
        # A model word read from the photo must appear in the policy, brand excluded:
        # "Grand Starex" matches "Hyundai Starex"; "Baleno" vs "Maruti Suzuki Swift" fails.
        brand = b.split()[0] if b else ""
        model_words = set(m.split()) - {brand} - stop
        return bool(model_words & words_a) if model_words else bool(brand and brand in words_a)
    # No model read: fall back to sharing a meaningful word (brand)
    meaningful_a = {w for w in words_a if len(w) > 2} - stop
    meaningful_b = {w for w in words_b if len(w) > 2} - stop
    return bool(meaningful_a & meaningful_b)


def _parse(text: str) -> dict:
    """Model reply -> dict. Tolerates ```json fences and a list wrapped around the object."""
    text = re.sub(r"^```(json)?|```$", "", (text or "").strip()).strip()
    data_out = json.loads(text)
    if isinstance(data_out, list):  # some models wrap the object in a list
        data_out = data_out[0] if data_out else {}
    if not isinstance(data_out, dict):
        raise ValueError(f"unexpected reply: {text[:80]}")
    return data_out


def _llm_jpeg(image_path: str) -> bytes:
    """Shrunk copy for the LLM only (<= MAX_LLM_SIDE px, JPEG): 10 MB PNGs are slow and costly.
    The other checks still read the original file."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_LLM_SIDE, MAX_LLM_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _ask_openrouter(key: str, jpeg: bytes) -> dict:
    import httpx  # installed with gradio
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    errors = []
    for model in OPENROUTER_MODELS:
        try:
            resp = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                timeout=TIMEOUT_MS / 1000,
                json={"model": model, "temperature": 0,
                      "response_format": {"type": "json_object"},
                      "messages": [{"role": "user", "content": [
                          {"type": "text", "text": PROMPT},
                          {"type": "image_url", "image_url": {"url": url}}]}]},
            )
            if resp.status_code != 200:  # body only, never the request headers (key)
                raise RuntimeError(f"HTTP {resp.status_code} {resp.text[:150]}")
            return _parse(resp.json()["choices"][0]["message"]["content"])
        except Exception as e:
            errors.append(f"{model}: {e}")
    raise RuntimeError(_first_error("OpenRouter", errors))


def _ask_gemini(key: str, jpeg: bytes) -> dict:
    global _client
    from google import genai
    from google.genai import types
    if _client is None:
        _client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    errors = []
    for model in MODELS:
        try:
            resp = _client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                   temperature=0),
            )
            return _parse(resp.text)
        except Exception as e:
            errors.append(f"{model}: {e}")
    raise RuntimeError(_first_error("Gemini", errors))


def _first_error(provider: str, errors: list[str]) -> str:
    # The first model is the one we meant to use, so its error is the real cause.
    more = f" (+{len(errors) - 1} fallback failed)" if len(errors) > 1 else ""
    return f"{provider} call failed: {errors[0]}{more}"


def _ask_llm(image_path: str) -> dict:
    """OpenRouter first if OPENROUTER_API_KEY is set, then direct Gemini (LLM_API_KEY)."""
    or_key = os.getenv("OPENROUTER_API_KEY")
    gm_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not (or_key or gm_key):
        raise RuntimeError("no OPENROUTER_API_KEY or LLM_API_KEY in .env")
    jpeg = _llm_jpeg(image_path)
    errors = []
    for key, ask in ((or_key, _ask_openrouter), (gm_key, _ask_gemini)):
        if key:
            try:
                return ask(key, jpeg)
            except Exception as e:
                errors.append(str(e))
    raise RuntimeError(errors[0] + (f"; then {errors[1]}" if len(errors) > 1 else ""))


def compare(policy: dict, photo: dict) -> CheckResult:
    """Pure comparison logic, testable without the API."""
    try:
        conf = float(photo.get("confidence") or 0)
    except (TypeError, ValueError):
        conf = 0.0
    if conf < MIN_CONFIDENCE:
        return CheckResult("policy", "unknown", 0.0,
                           f"could not verify (model confidence {conf:.2f})")

    def field(d, k):
        v = d.get(k)
        return str(v).strip() if _is_read(v) else ""

    mismatches, checked = [], []
    p_make, v_make = field(policy, "make"), field(photo, "make")
    v_model = field(photo, "model")
    if p_make and v_make:
        checked.append("make")
        if not _make_matches(p_make, v_make, v_model):
            shown = v_make if v_model.lower() in v_make.lower() else f"{v_make} {v_model}".strip()
            mismatches.append(f"make: policy '{p_make}', photo shows '{shown}'")

    p_col, v_col = field(policy, "colour"), field(photo, "colour")
    if p_col and v_col:
        checked.append("colour")
        if _norm_colour(p_col) != _norm_colour(v_col):
            mismatches.append(f"colour: policy '{p_col}', photo shows '{v_col}'")

    p_plate, v_plate = field(policy, "plate"), field(photo, "plate")
    if p_plate and v_plate:
        checked.append("plate")
        if _norm_plate(p_plate) != _norm_plate(v_plate):
            mismatches.append(f"plate: policy '{p_plate}', photo shows '{v_plate}'")

    if mismatches:
        return CheckResult("policy", "flag", MISMATCH_SCORE, "; ".join(mismatches))
    if not checked:
        return CheckResult("policy", "unknown", 0.0, "could not verify (nothing to compare)")
    seen = ", ".join(f"{k} {photo.get(k)}" for k in checked)
    return CheckResult("policy", "pass", 0.0, f"photo matches policy on {', '.join(checked)} ({seen})")


def run(image_path: str, policy: dict) -> CheckResult:
    policy = policy or {}
    if not any((policy.get(k) or "").strip() for k in ("make", "colour", "plate")):
        return CheckResult("policy", "unknown", 0.0, "no policy details entered")
    try:
        photo = _ask_llm(image_path)
    except Exception as e:
        return CheckResult("policy", "unknown", 0.0, f"could not verify ({e})")
    return compare(policy, photo)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit('usage: python -m checks.policy <image> "<make>" <colour> <plate>')
    print_result(run(sys.argv[1], {"make": sys.argv[2], "colour": sys.argv[3], "plate": sys.argv[4]}))
