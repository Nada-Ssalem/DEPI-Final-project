import json
import logging
import re
import time
from os import getenv
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

MODEL_NAME = getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
if not getenv("GEMINI_API_KEY"):
    logger.warning(
        "GEMINI_API_KEY is not set. Gemini features (identify_medicine, "
        "suggest_alternatives) will return status='error' until configured."
    )

PROMPT = """
You are a pharmaceutical product identification assistant.

Your task is to identify a medicine from its commercial name
and/or an uploaded package image.

Extract only information that can be reasonably identified.

Important rules:
1. Never invent an active ingredient or a price.
2. Do not confuse the brand name with the active ingredient.
3. Read the package image carefully if provided.
4. Extract strength, dosage form, and approximate price (in EGP if Egyptian market or stated currency) only when visible or reasonably known; otherwise use null.
5. Prices are approximate and may vary; never treat them as guaranteed or official prices.
6. If the medicine identity is ambiguous, return unknown.
7. If the image is unclear, return unknown.
8. Do not provide medical advice or dosage recommendations.
9. Do not guess based only on a similar-sounding brand name.

Return valid JSON using exactly this structure:

{
    "status": "identified or unknown",
    "brand_name": null,
    "active_ingredients": [],
    "strength": [],
    "dosage_form": null,
    "approximate_price": null,
    "confidence": 0.0,
    "reason": ""
}

The confidence must be a number between 0 and 1.
Use status "identified" only when you can identify the medicine with
reasonable confidence. If uncertain, use status "unknown" and leave
active_ingredients empty.
"""

ALT_PROMPT = """
You are a pharmacist assisting a patient in the Egyptian market.

Given a reference medicine (name, and optionally its known active
ingredients), suggest up to 5 alternative brands that share the EXACT
same active ingredients, strength, and dosage form.

Rules:
1. Never invent a brand that you are not reasonably confident exists.
2. Only suggest alternatives with the SAME active ingredients and strength.
3. Do not suggest a different dosage form (e.g. no syrup for tablets).
4. Prices are approximate and may vary; never present them as official.
5. If you are not confident, return status "unknown".
6. Do not provide medical advice.
7. Do not suggest more than 5 alternatives.

Return valid JSON:

{
    "status": "found or unknown",
    "alternatives": [
        {"brand_name": "...", "price_estimate": null, "notes": ""}
    ],
    "confidence": 0.0,
    "reason": ""
}

Use status "found" only with confidence >= 0.80.
"""

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text.strip()).strip()


def unknown_result(reason="Medicine could not be identified."):
    return {
        "status": "unknown",
        "brand_name": None,
        "active_ingredients": [],
        "strength": [],
        "dosage_form": None,
        "approximate_price": None,
        "confidence": 0.0,
        "reason": reason,
    }


def error_result(reason: str):
    return {"status": "error", "reason": reason}


def _clean_price(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def validate_result(data):
    if not isinstance(data, dict):
        return unknown_result("Invalid response format.")

    if data.get("status") != "identified":
        return unknown_result(str(data.get("reason") or "Medicine identity is uncertain."))

    ingredients = data.get("active_ingredients")
    if not isinstance(ingredients, list):
        return unknown_result("Invalid active ingredients.")
    ingredients = [i.strip() for i in ingredients if isinstance(i, str) and i.strip()]

    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    if not ingredients or confidence < 0.80:
        return unknown_result("The medicine identity is not sufficiently certain.")

    strength = data.get("strength", [])
    if not isinstance(strength, list):
        strength = []
    strength = [i.strip() for i in strength if isinstance(i, str) and i.strip()]

    brand_name = data.get("brand_name")
    dosage_form = data.get("dosage_form")

    return {
        "status": "identified",
        "brand_name": (brand_name.strip()
                       if isinstance(brand_name, str) and brand_name.strip() else None),
        "active_ingredients": ingredients,
        "strength": strength,
        "dosage_form": (dosage_form.strip()
                        if isinstance(dosage_form, str) and dosage_form.strip() else None),
        "approximate_price": _clean_price(data.get("approximate_price")),
        "confidence": confidence,
        "reason": str(data.get("reason") or ""),
    }


def _validate_alternatives(data):
    if not isinstance(data, dict):
        return unknown_result("Invalid response format.")

    if data.get("status") != "found":
        return unknown_result(str(data.get("reason") or "No alternatives could be identified."))

    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    if confidence < 0.80:
        return unknown_result("Alternative suggestions are not sufficiently confident.")

    raw_alts = data.get("alternatives")
    if not isinstance(raw_alts, list):
        return unknown_result("Invalid alternatives list.")

    seen, cleaned = set(), []
    for item in raw_alts:
        if not isinstance(item, dict):
            continue
        brand = item.get("brand_name")
        if not isinstance(brand, str) or not brand.strip():
            continue
        key = brand.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({
            "brand_name": brand.strip(),
            "price_estimate": _clean_price(item.get("price_estimate")),
            "notes": str(item.get("notes") or "").strip(),
        })
        if len(cleaned) >= 5:
            break

    if not cleaned:
        return unknown_result("Gemini did not return any usable alternative.")

    return {
        "status": "found",
        "alternatives": cleaned,
        "confidence": confidence,
        "reason": str(data.get("reason") or ""),
    }


def _call_gemini_with_retry(client, model, contents, retries=3, base_delay=1.0):
    last_exc = None
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            transient = any(
                k in msg for k in ("429", "503", "rate limit", "unavailable",
                                    "deadline", "timeout")
            )
            if not transient or attempt == retries - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc


def identify_medicine(medicine_name=None, image_bytes=None, mime_type=None):
    api_key = getenv("GEMINI_API_KEY")
    if not api_key:
        return error_result("GEMINI_API_KEY is missing.")

    if not medicine_name and not image_bytes:
        return error_result("No medicine name or image provided.")

    contents = [PROMPT]
    if medicine_name:
        contents.append(f"Medicine commercial name: {medicine_name}")

    if image_bytes:
        allowed = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
        if mime_type not in allowed:
            return error_result(f"Unsupported image format: {mime_type}")
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

    try:
        client = genai.Client(api_key=api_key)
        response = _call_gemini_with_retry(client, MODEL_NAME, contents)
        if not response.text:
            return unknown_result("Gemini returned an empty response.")
        return validate_result(json.loads(_strip_fences(response.text)))
    except json.JSONDecodeError:
        return unknown_result("Gemini returned invalid JSON.")
    except Exception as exc:
        return error_result(f"Gemini API error: {exc}")


def suggest_alternatives(medicine_name: str, active_ingredients=None):
    api_key = getenv("GEMINI_API_KEY")
    if not api_key:
        return error_result("GEMINI_API_KEY is missing.")

    if not medicine_name:
        return error_result("No medicine name provided.")

    contents = [ALT_PROMPT, f"Reference medicine name: {medicine_name}"]
    if active_ingredients:
        contents.append(f"Known active ingredients: {', '.join(active_ingredients)}")

    try:
        client = genai.Client(api_key=api_key)
        response = _call_gemini_with_retry(client, MODEL_NAME, contents)
        if not response.text:
            return unknown_result("Gemini returned an empty response.")
        return _validate_alternatives(json.loads(_strip_fences(response.text)))
    except json.JSONDecodeError:
        return unknown_result("Gemini returned invalid JSON.")
    except Exception as exc:
        return error_result(f"Gemini API error: {exc}")