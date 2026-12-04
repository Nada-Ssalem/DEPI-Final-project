from __future__ import annotations

import os
import time

DEFAULT_MODEL = os.getenv("DAWA_MODEL", "qwen2.5:7b")

SYSTEM = (
    "You are a helpful clinical pharmacy assistant explaining drug interaction results "
    "in clear, professional, and simple English. "
    "Rely strictly on the provided factual data; do not invent or assume any information, "
    "dosages, or side effects not given. "
    "Never state that two drugs are completely safe together, and always advise consulting "
    "a pharmacist or physician at the end."
)

_OLLAMA_CACHE = {"ok": False, "ts": 0.0}


def ollama_available(ttl: float = 300.0) -> bool:
    """Check whether Ollama is running. Cached for `ttl` seconds."""
    now = time.time()
    if _OLLAMA_CACHE["ts"] > 0 and (now - _OLLAMA_CACHE["ts"]) < ttl:
        return _OLLAMA_CACHE["ok"]
    try:
        import ollama
        ollama.list()
        _OLLAMA_CACHE["ok"] = True
    except Exception:
        _OLLAMA_CACHE["ok"] = False
    _OLLAMA_CACHE["ts"] = now
    return _OLLAMA_CACHE["ok"]


def _chat(messages: list[dict], model: str) -> str:
    import ollama
    r = ollama.chat(model=model, messages=messages, options={"temperature": 0})
    if hasattr(r, "message"):
        return r.message.content.strip()
    return r["message"]["content"].strip()


def _unknown_pairs(result: dict) -> list[tuple[str, list[str]]]:
    unknown = result.get("unknown") or []
    if isinstance(unknown, dict):
        return [(name, list(lst)) for name, lst in unknown.items()]
    return [(name, list(lst)) for name, lst in unknown]


def template_explanation(result: dict) -> str:
    """Fallback template explanation without LLM."""
    status = result.get("status")
    lines: list[str] = []

    if status == "none_found":
        lines.append(
            "✅ No documented drug–drug interaction was found between these two "
            "medications in our database."
        )
        lines.append(
            "This does NOT guarantee that the combination is safe — always verify "
            "with a pharmacist or physician."
        )
    elif status == "incomplete":
        lines.append(
            "⚠️ Some active ingredients were not recognized in our database, "
            "so the interaction assessment is incomplete."
        )
        pairs = [(n, lst) for n, lst in _unknown_pairs(result) if lst]
        if pairs:
            lines.append("Unrecognized ingredients:")
            for name, lst in pairs:
                lines.append(f"  - {name}: {', '.join(lst)}")

    if status == "interaction":
        pairs = [(n, lst) for n, lst in _unknown_pairs(result) if lst]
        if pairs:
            lines.append(
                "⚠️ Some ingredients were not recognized, so other interactions "
                "may exist that were not checked:"
            )
            for name, lst in pairs:
                lines.append(f"  - {name}: {', '.join(lst)}")

    for it in result.get("interactions", []):
        mechanism = it.get("mechanism") or it.get("description") or ""
        label = it.get("level_label") or str(it.get("level_num", ""))
        lines.append(f"• {it['a']} + {it['b']}: {mechanism} (Severity: {label}).")

    if result.get("shared_ingredients"):
        lines.append(
            "• Therapeutic duplication warning — both drugs share the same active "
            f"ingredient(s): {', '.join(result['shared_ingredients'])}."
        )

    lines.append(
        "Please consult a pharmacist or physician before taking these two medications together."
    )
    return "\n".join(lines)


def explain(result: dict, name_a: str, name_b: str, model: str = DEFAULT_MODEL) -> str:
    if not result.get("interactions") or not ollama_available():
        return template_explanation(result)

    facts = "\n".join(
        f"- {i['a']} with {i['b']}: {i['description']}"
        for i in result["interactions"][:6]
    )
    user = (
        f"Database interaction facts:\n{facts}\n\n"
        f'The patient wants to take "{name_a}" along with "{name_b}".\n'
        "Explain to the patient, in 3-5 simple sentences, the meaning of the "
        "interaction and what they should watch out for."
    )
    try:
        return _chat(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            model,
        )
    except Exception:
        return template_explanation(result)
