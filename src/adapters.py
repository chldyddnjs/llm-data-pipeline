from __future__ import annotations
from typing import Any, Callable, Dict

def _extract_text_from_messages(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{m.get('role', '')}: {str(m.get('content', '')).strip()}"
        for m in messages
        if str(m.get("content", "")).strip()
    )

def adapt_alpaca(ex: Dict[str, Any]) -> Dict[str, Any]:
    inst = (ex.get("instruction") or "").strip()
    inp = (ex.get("input") or "").strip()
    out = (ex.get("output") or "").strip()
    messages = [
        {"role": "user", "content": f"{inst}\n\n{inp}" if inp else inst},
        {"role": "assistant", "content": out},
    ]
    return {"text": _extract_text_from_messages(messages), "messages": messages}

def adapt_ultrafeedback_dpo(ex: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(ex.get("prompt") or "").strip()
    chosen = ex.get("chosen") or ""
    rejected = ex.get("rejected") or ""
    chosen_text = chosen[-1].get("content", "") if isinstance(chosen, list) and chosen else str(chosen)
    rejected_text = rejected[-1].get("content", "") if isinstance(rejected, list) and rejected else str(rejected)
    return {
        "text": f"{prompt}\n{chosen_text}\n{rejected_text}".strip(),
        "prompt": prompt,
        "chosen": chosen_text.strip(),
        "rejected": rejected_text.strip(),
    }

def adapt_gsm8k_grpo(ex: Dict[str, Any]) -> Dict[str, Any]:
    question = (ex.get("question") or "").strip()
    raw_answer = (ex.get("answer") or "").strip()
    gt = raw_answer.split("####")[-1].strip() if "####" in raw_answer else raw_answer
    return {
        "text": question,
        "prompt": question,
        "ground_truth": gt,
        "verifier_type": "numeric_exact",
    }

ADAPTERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "alpaca": adapt_alpaca,
    "ultrafeedback_dpo": adapt_ultrafeedback_dpo,
    "gsm8k_grpo": adapt_gsm8k_grpo,
}

def get_adapter(name: str):
    if name not in ADAPTERS:
        raise ValueError(f"Unknown adapter '{name}'. Available: {', '.join(sorted(ADAPTERS))}")
    return ADAPTERS[name]
