from __future__ import annotations
from typing import Any, Callable, Dict
import re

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

def _norm_choice(text: str) -> str:
    """중복 보기 검출용 정규화 (공백·구두점·대소문자 무시)."""
    return re.sub(r"[\s.,!?·'\"()]+", "", text).lower()


def adapt_kor_qasc_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    question = (ex.get("question") or "").strip()
    choices = ex.get("choices") or {}
    labels = [str(l).strip().upper() for l in (choices.get("label") or [])]
    texts = [str(t).strip() for t in (choices.get("text") or [])]
    answer_key = str(ex.get("answerKey") or "").strip().upper()

    # 기본 유효성 검사: 질문/보기/정답키 누락, 길이 불일치, 중복 보기(예: 기후/기후, H20/h2o) 제거
    has_valid_choices = (
        len(labels) >= 2
        and len(labels) == len(texts)
        and all(bool(t) for t in texts)
        and len({_norm_choice(t) for t in texts}) == len(texts)
    )
    if not question or not has_valid_choices or answer_key not in labels:
        return {"text": "", "messages": [], "is_valid": False}

    answer_idx = labels.index(answer_key)
    answer_text = texts[answer_idx]

    option_lines = [f"({label}) {text}" for label, text in zip(labels, texts)]
    user_prompt = f"{question}\n\n" + "\n".join(option_lines)

    # fact1 / fact2 / combinedfact 중 비어 있지 않고 중복되지 않은 근거만 사용
    raw_facts = [
        (ex.get("fact1") or "").strip(),
        (ex.get("fact2") or "").strip(),
        (ex.get("combinedfact") or "").strip(),
    ]
    seen_facts = set()
    facts = []
    for f in raw_facts:
        key = _norm_choice(f)
        if f and key not in seen_facts:
            seen_facts.add(key)
            facts.append(f)

    if facts:
        assistant = "근거:\n" + "\n".join(f"- {f}" for f in facts) + f"\n\n정답: ({answer_key}) {answer_text}"
    else:
        assistant = f"정답: ({answer_key}) {answer_text}"

    messages = [
        {
            "role": "system",
            "content": "주어진 선택지 중 가장 알맞은 정답을 근거와 함께 고르세요.",
        },
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant},
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }

KLUE_NLI_LABELS = {
    0: "함의 (전제가 참이면 가설도 참입니다.)",
    1: "중립 (전제만으로 가설의 참·거짓을 단정할 수 없습니다.)",
    2: "모순 (전제가 참이면 가설은 거짓입니다.)",
}


def adapt_klue_nli_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    premise = (ex.get("premise") or "").strip()
    hypothesis = (ex.get("hypothesis") or "").strip()
    label = ex.get("label")

    if not premise or not hypothesis or label not in KLUE_NLI_LABELS:
        return {"text": "", "messages": [], "is_valid": False}

    messages = [
        {
            "role": "system",
            "content": "주어진 전제와 가설의 논리적 관계를 함의, 중립, 모순 중 하나로 판별하세요.",
        },
        {
            "role": "user",
            "content": f"전제: {premise}\n가설: {hypothesis}\n\n두 문장의 관계는 무엇입니까?",
        },
        {
            "role": "assistant",
            "content": KLUE_NLI_LABELS[label],
        },
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }


def adapt_klue_mrc_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    context = (ex.get("context") or "").strip()
    question = (ex.get("question") or "").strip()
    is_impossible = bool(ex.get("is_impossible", False))
    answers = ex.get("answers") or {}
    answer_texts = [str(t).strip() for t in (answers.get("text") or []) if str(t).strip()]

    if not context or not question:
        return {"text": "", "messages": [], "is_valid": False}

    if is_impossible or not answer_texts:
        assistant = "제시된 지문만으로는 해당 질문의 답을 알 수 없습니다."
    else:
        assistant = f"정답: {answer_texts[0]}"

    messages = [
        {
            "role": "system",
            "content": "반드시 제시된 지문 안의 정보만 근거로 질문에 간결하게 답하세요.",
        },
        {
            "role": "user",
            "content": f"지문:\n{context}\n\n질문: {question}",
        },
        {
            "role": "assistant",
            "content": assistant,
        },
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }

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

_KMMLU_NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}


def adapt_kmmlu_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    q = str(ex.get("question") or "").strip()
    opts = {k: str(ex.get(k) or "").strip() for k in ("A", "B", "C", "D")}
    raw_ans = str(ex.get("answer") or "").strip().upper()
    ans = _KMMLU_NUM_TO_LETTER.get(raw_ans, raw_ans)

    if not q or any(not v for v in opts.values()) or ans not in opts:
        return {"text": "", "messages": [], "is_valid": False}

    option_lines = "\n".join(f"({k}) {v}" for k, v in opts.items())
    messages = [
        {
            "role": "system",
            "content": "주어진 선택지 중 가장 알맞은 정답 하나를 고르세요.",
        },
        {"role": "user", "content": f"{q}\n\n{option_lines}"},
        {"role": "assistant", "content": f"정답: ({ans}) {opts[ans]}"},
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text).strip()


def adapt_korquad2_sft(ex: Dict[str, Any]) -> Dict[str, Any]:
    ctx = _strip_html(str(ex.get("context") or ""))
    q = str(ex.get("question") or "").strip()
    raw_ans = ex.get("answer") or ex.get("answers") or ""
    if isinstance(raw_ans, dict):
        ans_text = str(raw_ans.get("text") or "").strip()
        if not ans_text and isinstance(raw_ans.get("text"), list) and raw_ans["text"]:
            ans_text = str(raw_ans["text"][0]).strip()
    else:
        ans_text = _strip_html(str(raw_ans))

    if not ctx or not q or not ans_text:
        return {"text": "", "messages": [], "is_valid": False}

    messages = [
        {
            "role": "system",
            "content": "주어진 문서에서 근거를 찾아 질문에 정확하고 간결하게 답하세요.",
        },
        {"role": "user", "content": f"문서:\n{ctx}\n\n질문: {q}"},
        {"role": "assistant", "content": f"정답: {ans_text}"},
    ]
    return {
        "text": _extract_text_from_messages(messages),
        "messages": messages,
        "is_valid": True,
    }


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_KO_TAG_RE = re.compile(r"</?(?:생각하기|사고|reflection|output)>", flags=re.IGNORECASE)

def _clean_text(s) -> str:
    return str(s or "").strip()

def _to_messages(msgs, strip_think: bool = False):
    if not isinstance(msgs, list):
        return None
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from")
        content = _clean_text(m.get("content") if "content" in m else m.get("value"))
        if role == "human":
            role = "user"
        elif role == "gpt":
            role = "assistant"
        if role not in ("system", "user", "assistant") or not content:
            continue
        if role == "assistant" and strip_think:
            content = _THINK_RE.sub("", content).strip()
            if not content:
                return None
        out.append({"role": role, "content": content})
    roles = {m["role"] for m in out}
    if "user" not in roles or "assistant" not in roles:
        return None
    return out

def adapt_kormedmcqa_sft(row: dict):
    idx_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E",
               "A": "A", "B": "B", "C": "C", "D": "D", "E": "E"}
    q = _clean_text(row.get("question"))
    ans = idx_map.get(_clean_text(row.get("answer")))
    if not q or not ans:
        return None
    opts = []
    for k in ("A", "B", "C", "D", "E"):
        v = _clean_text(row.get(k))
        if v:
            opts.append(f"{k}. {v}")
    if len(opts) < 2:
        return None
    user = f"{q}\n\n" + "\n".join(opts) + "\n\n가장 적절한 선택지 알파벳 하나만(또는 풀이 후) 답하세요."
    cot = _clean_text(row.get("cot"))
    assistant = f"{cot}\n\n정답: {ans}" if cot else f"정답: {ans}"
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}

def adapt_skunkworks_ko_sft(row: dict):
    q = re.sub(r"\s*없음\s*$", "", _clean_text(row.get("instruction"))).strip()
    out = _clean_text(row.get("output"))
    reasoning = _clean_text(row.get("reasoning"))
    if not q:
        return None
    ans = out if out else reasoning
    if not ans:
        return None
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]}

def adapt_glaive_reflection_ko_sft(row: dict):
    q = _clean_text(row.get("prompt"))
    r = _KO_TAG_RE.sub("", _clean_text(row.get("response"))).strip()
    if not q or not r:
        return None
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": r}]}

def adapt_no_robots_ko_sft(row: dict):
    msgs = _to_messages(row.get("messages_ko"))
    return {"messages": msgs} if msgs else None

def adapt_magpie_ko_sft(row: dict):
    msgs = _to_messages(row.get("conversations"))
    return {"messages": msgs} if msgs else None

def adapt_ko_limo_sft(row: dict):
    q = _clean_text(row.get("question"))
    sol = _clean_text(row.get("solution"))
    ans = _clean_text(row.get("answer"))
    if not q or not sol:
        return None
    if ans and ans not in sol[-60:]:
        sol = f"{sol}\n\n정답: {ans}"
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": sol}]}

def adapt_rosetta_if_sft(row: dict):
    msgs = _to_messages(row.get("messages"), strip_think=True)
    return {"messages": msgs} if msgs else None

def adapt_rosetta_math_nothink_sft(row: dict):
    # train_qlora.py가 enable_thinking=False이므로 <think> 블록 제거
    msgs = _to_messages(row.get("messages"), strip_think=True)
    return {"messages": msgs} if msgs else None

def adapt_kopen_hermes_sft(row: dict):
    sys_msg = _clean_text(row.get("input"))
    q = _clean_text(row.get("instruction"))
    a = _clean_text(row.get("output"))
    if not q or not a:
        return None
    msgs = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": q})
    msgs.append({"role": "assistant", "content": a})
    return {"messages": msgs}

ADAPTERS.update({
    "kormedmcqa_sft": adapt_kormedmcqa_sft,
    "skunkworks_ko_sft": adapt_skunkworks_ko_sft,
    "glaive_reflection_ko_sft": adapt_glaive_reflection_ko_sft,
    "no_robots_ko_sft": adapt_no_robots_ko_sft,
    "magpie_ko_sft": adapt_magpie_ko_sft,
    "ko_limo_sft": adapt_ko_limo_sft,
    "rosetta_if_sft": adapt_rosetta_if_sft,
    "rosetta_math_nothink_sft": adapt_rosetta_math_nothink_sft,
    "kopen_hermes_sft": adapt_kopen_hermes_sft,
    "kmmlu_sft": adapt_kmmlu_sft,
    "korquad2_sft": adapt_korquad2_sft,
    "alpaca_sft": adapt_alpaca_sft,
    "numina_ko_sft": adapt_numina_ko_sft,
    "klue_nli_sft": adapt_klue_nli_sft,
    "klue_mrc_sft": adapt_klue_mrc_sft,
    "kor_qasc_sft": adapt_kor_qasc_sft
})

