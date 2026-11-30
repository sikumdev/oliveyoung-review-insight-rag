"""
graph/memory.py
멀티턴 기억 규칙 (워크플로 · 에이전트 공통)

- 오래 기억할 것은 대화 메시지가 아니라 state의 정해진 칸에 둔다
    skin_type · skin_tone · asked · recommended_products · user_needs/other_needs: 대화가 끝날 때까지
    last_results: 종류별 최신 1개 (턴 번호와 함께). MEMORY_TURNS보다 오래된 결과는 가리켜도 쓰지 않고 다시 묻는다
- LLM에 넣는 대화 문맥: 최근 MEMORY_TURNS턴 (턴 단위로 자르고, 사용자 메시지에서 시작)
"""

import re

MEMORY_TURNS = 5


def is_system_note(m) -> bool:
    """코드가 끼워 넣은 사람 메시지 (되돌림 nudge · '(시스템)' 안내) — 사용자 말이 아님 (12-01: nudge id가 늘 'nudge'로 같아
    질문 해석 캐시 키가 다른 질문끼리 겹쳤고, 질문 해석 LLM이 이 글을 사용자 말로 받았음)"""
    return getattr(m, "type", "") == "human" and (str(getattr(m, "id", "") or "").startswith("nudge")
                                                   or str(getattr(m, "content", "")).startswith("(시스템)"))


def user_key(messages: list) -> str:
    """마지막 실제 사용자 메시지의 열쇠 (id, 없으면 글) — 질문 해석 캐시 · asked_terms 기록이 같이 씀"""
    last = next((m for m in reversed(messages or []) if getattr(m, "type", "") == "human" and not is_system_note(m)), None)
    return (getattr(last, "id", None) or (last.content if last else "")) if last else ""


def recent_turns(messages: list, turns: int = MEMORY_TURNS) -> list:
    """
    최근 turns턴만 (턴 = 사용자 메시지 1개 + 그 뒤의 답·도구 메시지들)
    사용자 메시지에서 시작하므로 도구 호출 메시지와 그 결과가 갈라지지 않는다
    """
    starts = [i for i, m in enumerate(messages) if getattr(m, "type", "") == "human" and not is_system_note(m)]
    if len(starts) <= turns:
        return list(messages[starts[0]:]) if starts else list(messages)
    return list(messages[starts[-turns]:])


def user_texts(messages: list, turns: int = MEMORY_TURNS) -> list[str]:
    """기억 범위 안의 사용자 메시지 (근거 문구 검사 대상)"""
    return [
        m.content for m in recent_turns(messages, turns)
        if getattr(m, "type", "") == "human" and isinstance(m.content, str) and not is_system_note(m)
    ]


_ORDINAL = {"첫": 1, "두": 2, "세": 3, "네": 4, "다섯": 5}
_RANK_RE = re.compile(r"(\d)\s*(위|등|번째|번\s*제품)")
_ORD_RE = re.compile(r"(첫|두|세|네|다섯)\s*번째")
_THAT_RE = re.compile(r"(아까|방금|그|이|저)\s*(제품|거|것|선크림)(?!\s*추천)")


def find_references(text: str) -> dict:
    """
    '그중 1위', '2위', '두 번째', '아까 그 제품' 같은 지칭 찾기
    → {"ranks": [1, 2], "that": bool}
    """
    ranks = [int(m.group(1)) for m in _RANK_RE.finditer(text or "")]
    ranks += [_ORDINAL[m.group(1)] for m in _ORD_RE.finditer(text or "")]
    return {"ranks": list(dict.fromkeys(ranks)), "that": bool(_THAT_RE.search(text or ""))}


def is_reference_name(name: str) -> bool:
    """intake가 products_mentioned에 지칭('1위', '그 제품')을 넣었을 때 걸러냄"""
    r = find_references(name)
    return bool(r["ranks"] or r["that"]) or name.strip() in ("그중", "그거", "이거", "저거")


def resolve_references(text: str, last_results: dict, turn: int) -> tuple[list[str], bool]:
    """
    지칭 → 제품 코드 목록, 기억 범위를 벗어났는지(stale)
    - 순위 지칭: 가장 최근 추천 결과에서
    - '그 제품': 가장 최근 요약 제품 → 없으면 가장 최근 비교의 첫 제품
    - 결과가 없거나 MEMORY_TURNS보다 오래됐으면 stale=True (지어내지 않고 다시 묻는다)
    """
    refs = find_references(text)
    if not refs["ranks"] and not refs["that"]:
        return [], False
    out, stale = [], False

    def fresh(kind):
        r = (last_results or {}).get(kind)
        return r if r and turn - r.get("turn", -99) <= MEMORY_TURNS else None

    if refs["ranks"]:
        rec = fresh("recommend")
        if not rec:
            stale = True
        else:
            for k in refs["ranks"]:
                if 1 <= k <= len(rec["goods_nos"]):
                    out.append(rec["goods_nos"][k - 1])
                else:
                    stale = True
    elif refs["that"]:
        s = fresh("summarize")
        c = fresh("compare")
        if s:
            out.append(s["goods_no"])
        elif c:
            out.append(c["goods_nos"][0])
        else:
            stale = True
    return out, stale
