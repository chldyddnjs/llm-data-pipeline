def adapt_alpaca_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    inst = (ex.get("instruction") or "").strip()
    inp = (ex.get("input") or "").strip()
    out = (ex.get("output") or "").strip()

    if not inst or not out:
        return {"text": "", "messages": [], "is_valid": False}

    user_content = f"{inst}\n\n{inp}" if inp else inst
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": out},
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }


def adapt_numina_ko_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    problem = (ex.get("problem_ko") or "").strip()
    solution = (ex.get("solution_ko") or "").strip()

    if len(problem) < 10 or len(solution) < 30:
        return {"text": "", "messages": [], "is_valid": False}

    messages = [
        {
            "role": "system",
            "content": "주어진 문제를 단계별로 논리적으로 풀이한 뒤 최종 답을 제시하세요.",
        },
        {"role": "user", "content": problem},
        {"role": "assistant", "content": solution},
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }


ADAPTERS["alpaca_sft"] = adapt_alpaca_sft
ADAPTERS["numina_ko_sft"] = adapt_numina_ko_sft