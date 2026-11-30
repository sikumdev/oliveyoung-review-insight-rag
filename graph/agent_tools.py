"""
graph/agent_tools.py
에이전트용 도구 3개 (7단계) — 워크플로와 같은 도구 함수(graph/tools.py)를 부른다

에이전트가 정하는 것: 어떤 도구를, 어떤 순서로(또는 동시에), 어떤 제품에 대해 부를지 + 조건(피부타입 · 피부톤 · 원하는 기준)
에이전트가 정하지 못하는 것: 순위, 승패, 숫자, 표 → 전부 도구(코드) 안에서

도구 안 "쓰기 전 검사" (공유 state에 쓰기 전, 코드)
  ① 쓰려는 필드 검사: 근거 문구가 사용자 말(기억 범위 안)에 실제로 있는지 · 통째 인용 · 같은 문구 여러 기준 ·
     표현 사전 ①로 보충 · 사전 ② 끼워 맞춤 거절 · 피부타입/피부톤은 허용 목록 + 근거 문구
     → 통과한 값만 state에 쓰기 (새 값이면 덮어쓰기, 인자를 안 넘기면 state의 기존 값)
     → 거절한 값은 이유와 함께 도구 결과로 돌려줌
  ② 도구별 필수 필드: 추천 = 피부타입 / 비교 = 확정된 제품 2개 / 요약 · 비교 = 제품 이름이 한 제품으로 확정
     → 없고 그 종류를 아직 안 물었으면: 계산하지 않고 {"status": "ask", ...} + state.asked에 기록
     → 이미 물었으면: 다시 묻지 않고 실행 (추천 = 전체 사용자 기준, 비교 1개 = 그 제품 요약)

도구가 LLM에게 돌려주는 것: 짧은 구조 요약(JSON) — 완성된 마크다운 블록은 state.blocks에 저장, 블록 번호만 알려줌
"""

from graph.josa import josa
import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

from graph import tools as T
from graph.memory import is_system_note, user_key, MEMORY_TURNS, recent_turns, resolve_references, user_texts
from graph.needs import carry_needs, check_need_claims, refine_needs, compact
from graph.needs_lexicon import NEEDS_BY_KEY


# ── 인자 모양 ────────────────────────────────────────────────────────────────

class NeedArg(BaseModel):
    기준: str = Field(description="7개 중 하나: 보습, 발림성, 자극없음, 산뜻함, 백탁없음, 밀림없음, 번들거림없음")
    근거: str = Field(description="사용자 말에서 그대로 인용한 짧은 문구 (예: '하얗게 안 뜨는')")


class ValueArg(BaseModel):
    값: str = Field(description="피부타입(지성 · 건성 · 복합성 · 민감성 · 중성 · 복합건성 · 복합지성) 또는 피부톤(쿨톤 · 웜톤 · 뉴트럴 · 봄웜 · 여름쿨 · 가을웜)")
    근거: str = Field(description="사용자 말에서 그대로 인용한 문구 (예: '건조하고 잘 당겨요')")


SKIN_TYPES = {"지성", "건성", "복합성", "민감성", "중성", "복합건성", "복합지성"}
SKIN_TONES = {"쿨톤", "웜톤", "뉴트럴", "봄웜", "여름쿨", "가을웜"}


# ── 상태 도우미 ──────────────────────────────────────────────────────────────

def _texts(state: dict) -> list[str]:
    return user_texts(state.get("messages", []), MEMORY_TURNS)


def _current_text(state: dict) -> str:
    """이번 사용자 말 (시스템 되돌림 메시지는 건너뜀)"""
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", "") == "human" and not is_system_note(m):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _status(text: str, icon: str = "", done: str = "", group: int = 0, sid: str = ""):
    """진행 상태 이벤트 (graph/events.py). 같은 sid로 start → done"""
    from graph.events import emit
    emit({"type": "status", "id": sid or text, "state": "done" if done else "start", "icon": icon, "text": done or text})


import logging
_LOG = logging.getLogger("agent_tools")


def _log_rejected(rejected: list[dict]):
    """쓰기 전 검사에서 거절한 값 — 화면(진행 상태)에는 내지 않고 로그에만"""
    for r in rejected or []:
        _LOG.info("rejected %s", json.dumps(r, ensure_ascii=False))


FIT_TAILS = ("비교해줘", "비교", "어때요", "어때", "있어요", "있어", "좋아", "돼요", "돼", "는", "은", "이", "가", "을", "를", "도")


def _said_core(word: str, said: str) -> bool:
    """낱말(조사 · 어미를 뗀 앞부분)이 사용자 말에 있는지"""
    c = compact(word)
    for t in FIT_TAILS + ("이좋고", "좋고", "이"):
        if c.endswith(t) and len(c) > len(t):
            c = c[: -len(t)]
            break
    return len(c) >= 2 and c in said


def other_candidate(n: dict, cur: str) -> str:
    """
    에이전트가 needs로 넘긴 {기준, 근거} 하나 → 7개 밖 기준 후보 (사용자 표현) 또는 ""
      - 기준이 7개가 아니면: 그 기준 이름이 사용자 말에 있으면 그 이름, 아니면 근거 문구의 핵심어
      - 기준이 7개인데 근거 문구에 그 기준의 사전 ① 표현이 하나도 없으면(끼워 맞추기, 예: 밀림없음 ← "커버력 비교"):
        근거 문구의 핵심어
      핵심어가 사용자 말에 없거나, 사전 ① · ②로 이미 다뤄지는 말이면 ""
    """
    from graph.needs_lexicon import find_hits, NEEDS_BY_KEY
    said = compact(cur)
    need, quote = n.get("기준") or "", n.get("근거") or ""
    if compact(quote) and compact(quote) not in said:
        # 근거 문구가 사용자 말에 그대로 없음(지어낸 근거) → 그 문구에서 사용자 말에 실제로 있는 낱말만 봄 (11-30)
        #   예: 근거 "XX이 좋고 밀리지 않아서" · 사용자 말 "A XX 어때?" → 'XX' (밀리 등 지어낸 부분은 버림)
        quote = " ".join(w for w in quote.split() if _said_core(w, said))
        if not quote:
            return ""
        if need in NEEDS_BY_KEY and not any(h.kind == "need" and h.key == need for h in find_hits(quote)):
            pass      # 남은 낱말에 그 기준 표현이 없으면 아래에서 끼워 맞추기로 처리
    if need in NEEDS_BY_KEY:
        if any(h.kind == "need" and h.key == need for h in find_hits(quote)):
            return ""          # 근거에 그 기준 표현이 있음 → 끼워 맞추기 아님 (v1이 다르게 본 것뿐)
        src = quote
    else:
        src = need if compact(need) and compact(need) in said else quote
    toks = [t for t in src.split() if compact(t)]
    if not toks:
        return ""
    core = toks[0]
    for t in FIT_TAILS:
        if compact(core).endswith(t) and len(compact(core)) > len(t):
            core = compact(core)[: -len(t)]
            break
    core = compact(core)
    if len(core) < 1 or core not in said or any(h.kind == "need" for h in find_hits(core)):
        return ""
    from graph.criteria import _seven_words
    if any(core == w or core in w or (len(w) >= 2 and w in core) for w in _seven_words()):
        return ""          # 7개 기준의 검색 단어와 겹침 (예: '백탁') → 새 기준으로 옮기지 않음
    return core


def check_conditions(state: dict, needs_arg, other_arg, skin_type_arg, skin_tone_arg) -> dict:
    """
    쓰기 전 검사 ① — 반환: {skin_type, skin_tone, skin_type_note, needs_state, rejected}
    인자를 안 넘기면(None) state의 기존 값. 넘기면 검사 후 통과한 값으로 덮어씀
    """
    from graph.nodes import _skin_type_from_answer, _match_skin_tone, _match_skin_type
    texts = _texts(state)
    cur = _current_text(state)
    source = compact(" ".join(texts))
    rejected = []

    # 피부타입
    skin_type = state.get("skin_type", "")
    note = ""
    if skin_type_arg:
        v, q = skin_type_arg.get("값", ""), skin_type_arg.get("근거", "")
        if v not in SKIN_TYPES:
            rejected.append({"필드": "skin_type", "값": v, "이유": "허용 목록에 없는 피부타입"})
        elif not q or compact(q) not in source:
            rejected.append({"필드": "skin_type", "값": v, "이유": "근거 문구가 사용자 말에 없음"})
        else:
            word = _match_skin_type(q)
            if word and word != v:
                rejected.append({"필드": "skin_type", "값": v, "이유": f"근거 문구는 '{word}'"})
            else:
                skin_type = v
                if not word:   # 묘사형을 해석한 경우 → v1처럼 밝힘
                    quoted = q if len(q) <= 30 else q[:30] + "…"
                    note = f"'{quoted}'라고 하셔서 {v} 기준으로 봤어요."
    # 피부톤
    skin_tone = state.get("skin_tone", "")
    if skin_tone_arg:
        v, q = skin_tone_arg.get("값", ""), skin_tone_arg.get("근거", "")
        if v not in SKIN_TONES:
            rejected.append({"필드": "skin_tone", "값": v, "이유": "허용 목록에 없는 피부톤"})
        elif not q or compact(q) not in source or not _match_skin_tone(q):
            rejected.append({"필드": "skin_tone", "값": v, "이유": "근거 문구가 사용자 말에 없음"})
        else:
            skin_tone = _match_skin_tone(q) or v
    # 되묻기 답을 에이전트가 넘기지 않았으면 코드가 직접 읽음 (직전에 피부타입을 물었을 때)
    if not skin_type and "skin_type" in (state.get("asked") or []) and state.get("pending_ask") == "skin_type":
        st, nt = _skin_type_from_answer(cur)
        if st:
            skin_type, note = st, nt
        skin_tone = skin_tone or _match_skin_tone(cur)

    # 원하는 기준 — v1 추출 함수(intake와 같은 필드별 판별 + 근거 문구 검사 + 표현 사전)를 도구 안에서 부름
    # (7단계 측정: 에이전트가 넘긴 기준을 그대로 검사하면 intake eval 81/86, v1 추출은 86/86 → v1 추출 사용)
    # 에이전트가 넘긴 기준은 v1 결과와 다를 때 rejected로 알려 줌
    needs, quotes, others = extract_needs_v1(state)
    st1, tn1 = v1_skin(state)
    # 에이전트가 넘기지 않았거나 넘긴 값이 거절됐어도, 이번 말에 피부타입 · 피부톤이 있으면 그 값 (v1과 같은 추출)
    if st1 and not any(r["필드"] == "skin_type" and r.get("값") == st1 for r in []) and \
            (not skin_type_arg or any(r["필드"] == "skin_type" for r in rejected)):
        skin_type = st1
        rejected = [r for r in rejected if not (r["필드"] == "skin_type" and r.get("값") == st1)]
    if tn1 and (not skin_tone_arg or any(r["필드"] == "skin_tone" for r in rejected)):
        skin_tone = tn1
    moved = []
    for n in (needs_arg or []):
        if n.get("기준") not in needs:
            why = "질문에서 확인되지 않은 기준 (v1 판별 기준)"
            cand = other_candidate(n, cur)
            if cand and cand not in others and cand not in moved:
                # 11-30: 에이전트가 7개가 아닌 기준을 needs로 넘겼거나, 7개 기준에 끼워 맞췄음(근거에 그 기준의 사전 ① 표현이 없음)
                #   → 근거가 사용자 말에 있으면 7개 밖 기준(other_needs)으로 옮김 (버려져 기본 요약으로 가던 것 — 5단계 확인)
                moved.append(cand)
                why += f" → 7개 밖 기준 '{cand}'로 옮김"
            rejected.append({"필드": "needs", "기준": n.get("기준"), "근거": n.get("근거"), "이유": why})
    # 11-30: 옮긴 후보에서도 제품 이름 부분을 뗌 (refine_needs와 같은 규칙 — 워크플로 · 에이전트 공통)
    from graph.needs import strip_product_names, code_product_names
    names_now = code_product_names(cur)
    moved = [m for m in (strip_product_names(x, names_now, cur) for x in moved) if compact(m) and m not in others]
    from graph.needs import merge_same_items, restore_items
    # 11-30: 사용자 원문 구간으로 되돌린 뒤 같은 항목 두 번 → 하나 (워크플로 refine_needs와 같은 규칙)
    others = merge_same_items(restore_items(list(others) + moved, cur, names_now), cur)
    needs_state = carry_needs(state, cur, needs, quotes, others, "")
    _k = user_key(state.get("messages", []))
    needs_state = {**needs_state, "asked_terms": _V1_ASKED.get(_k, []),        # 실행 기록용 (12-01: 실제 사용자 메시지 열쇠)
                   "asked_choices": _V1_CHOICES.get(_k), "intake_raw": _V1_RAW.get(_k)}
    return {"skin_type": skin_type, "skin_tone": skin_tone, "skin_type_note": note,
            "needs_state": needs_state, "rejected": rejected}


_V1_CACHE: dict = {}
_V1_ASKED: dict = {}
_V1_CHOICES: dict = {}
_V1_RAW: dict = {}


def extract_needs_v1(state: dict) -> tuple[list[str], list[str], list[str]]:
    """
    v1 intake와 같은 추출 (IntakeResult 필드 구조 · 같은 프롬프트 · 최근 5턴) → (needs, quotes, other_needs)
    같은 턴에 도구를 여러 번(병렬 포함) 불러도 LLM은 한 번만 (마지막 사용자 메시지 id로 캐시)
    """
    from graph.llm import get_llm
    from graph.needs import needs_from_breakdown
    from graph.prompts import INTAKE_SYSTEM, INTAKE_HUMAN_CONTEXT, intake_structured, unpack_structured, asked_of
    from graph.memory import is_reference_name
    from langchain_core.messages import SystemMessage
    # 12-01: 코드가 끼워 넣은 nudge · '(시스템)' 글은 사용자 말이 아님 → 질문 해석 LLM에 넘기지 않고, 캐시 열쇠도 실제 사용자 메시지로
    msgs = [m for m in recent_turns(state.get("messages", [])) if getattr(m, "type", "") in ("human", "ai")
            and not getattr(m, "tool_calls", None) and not is_system_note(m)]
    key = user_key(msgs)
    if key in _V1_CACHE:
        return _V1_CACHE[key]
    rec = (state.get("last_results") or {}).get("recommend") or {}
    ctx = INTAKE_HUMAN_CONTEXT.format(
        recommended_products=", ".join(f"{i}위 {n}" for i, n in enumerate(rec.get("names", []), 1)) or "없음",
        selected_products="없음", last_query_type="없음")
    r = intake_structured(get_llm()).invoke(
        [SystemMessage(content=INTAKE_SYSTEM), SystemMessage(content=ctx), *msgs])
    r, raw = unpack_structured(r)      # 12-01: 파싱 전 원본 (실행 기록)
    texts = _texts(state)
    from graph.needs import intake_inputs
    needs, quotes, ai_other = intake_inputs(r, texts)      # 12-01 v4: needs · other_needs 칸 없음 → asked_items로
    out = refine_needs(needs, quotes, ai_other, _current_text(state),
                       [p for p in r.products_mentioned if not is_reference_name(p)],
                       asked_terms=asked_of(r)[0], asked_choices=asked_of(r)[1])
    from graph.nodes import _valid_skin_type, _match_skin_type, _match_skin_tone
    from rag.retriever import SKIN_TONE_MAP
    cur = _current_text(state)
    # 피부타입 · 피부톤: v1과 같이 이번 말에서 (허용 목록 안의 값만)
    _V1_SKIN[key] = (_valid_skin_type(r.skin_type) or _match_skin_type(cur),
                     r.skin_tone if r.skin_tone in SKIN_TONE_MAP and _match_skin_tone(cur) else _match_skin_tone(cur))
    _V1_CACHE[key] = out
    _V1_ASKED[key] = asked_of(r)[0]      # 11-30 실행 기록용
    _V1_CHOICES[key] = [list(x) for x in asked_of(r)[1]]     # 12-01: 표현마다 고른 기준 (v2 꼴이면 [])
    _V1_RAW[key] = raw
    return out


_V1_SKIN: dict = {}


def v1_skin(state: dict) -> tuple[str, str]:
    return _V1_SKIN.get(user_key(recent_turns(state.get("messages", []))), ("", ""))   # 12-01: 실제 사용자 메시지 열쇠


def _block_id(runtime: ToolRuntime) -> int:
    """이번 턴 블록 번호: 이번 턴에 이미 만든 블록 수 + 이 호출이 마지막 AI 메시지의 몇 번째 도구 호출인지"""
    st = runtime.state
    turn = st.get("turn", 0)
    prev = len([b for b in st.get("blocks", []) if b.get("turn") == turn])
    calls = []
    for m in reversed(st.get("messages", [])):
        if getattr(m, "type", "") == "ai" and getattr(m, "tool_calls", None):
            calls = [c["id"] for c in m.tool_calls]
            break
    idx = calls.index(runtime.tool_call_id) if runtime.tool_call_id in calls else 0
    return prev + idx + 1


def _finish(runtime: ToolRuntime, tool_name: str, result: dict, cond: dict, summary: dict, update: dict) -> Command:
    """블록을 state에 저장하고, LLM에게는 짧은 구조 요약만"""
    turn = runtime.state.get("turn", 0)
    bid = _block_id(runtime)
    md = result.get("markdown", "")
    if result.get("notices"):
        md = "\n".join(f"> ℹ️ {n}" for n in result["notices"]) + "\n\n" + md
    data = {k: v for k, v in result.get("data", {}).items() if k != "docs"}
    block = {"id": bid, "turn": turn, "tool": tool_name, "markdown": md, "data": data, "notices": result.get("notices", [])}
    from graph.events import emit
    emit({"type": "block", "id": bid, "tool": tool_name, "data": data, "markdown": md, "notices": result.get("notices", [])})
    summary = {"status": result.get("status", "ok"), "block": bid, **summary}
    if cond.get("rejected"):
        summary["rejected"] = cond["rejected"]
    if result.get("notices"):
        summary["notices"] = result["notices"]
    upd = {
        "blocks": [block],
        "skin_type": cond["skin_type"], "skin_tone": cond["skin_tone"],
        **cond["needs_state"],
        "retrieved_docs": result.get("data", {}).get("docs", []),
        "pending_ask": "",
        "messages": [ToolMessage(content=json.dumps(summary, ensure_ascii=False), tool_call_id=runtime.tool_call_id)],
        **update,
    }
    return Command(update=upd)


def _ask(runtime: ToolRuntime, kind: str, question: str, candidates: list | None, cond: dict, extra: dict | None = None) -> Command:
    """꼭 필요한 값이 없음 → 계산하지 않고 되묻기 (종류별 대화에서 1번, state.asked에 기록)"""
    summary = {"status": "ask", "kind": kind, "question": question, "candidates": candidates or [],
               "지시": "question을 그대로 사용자에게 전하고 턴을 끝내세요. 다른 도구를 부르지 마세요."}
    if cond.get("rejected"):
        summary["rejected"] = cond["rejected"]
    return Command(update={
        "asked": [kind], "pending_ask": kind, "ask_question": question,
        "pending_tool": {"skin_type": "recommend_sunscreen", "compare_products": "compare_products"}.get(kind, ""),
        "ask_choices": [c.get("label", "") if isinstance(c, dict) else c for c in candidates or []],
        "skin_type": cond["skin_type"], "skin_tone": cond["skin_tone"], **cond["needs_state"],
        **(extra or {}),
        "messages": [ToolMessage(content=json.dumps(summary, ensure_ascii=False), tool_call_id=runtime.tool_call_id)],
    })


def _dump(x):
    if x is None:
        return None
    if isinstance(x, list):
        return [i.model_dump() if hasattr(i, "model_dump") else dict(i) for i in x]
    return x.model_dump() if hasattr(x, "model_dump") else dict(x)


def _resolve_names(names: list[str], state: dict) -> dict:
    """
    제품 이름 · 지칭 · 앞 결과의 제품 코드 → {resolved, ambiguous, not_found, notices, stale}
    직전에 모호해서 물었던 후보가 있으면(pending_candidates) 그 안에서 먼저 찾음
    """
    from rag.products import resolve_product, most_reviewed
    from graph.nodes import pick_candidate, _product_name
    resolved, ambiguous, not_found, notices = [], [], [], []
    stale = False
    refs, st = resolve_references(_current_text(state), state.get("last_results") or {}, state.get("turn", 0))
    asked = state.get("asked") or []
    pending = state.get("pending_candidates") or []
    # 쓰기 전 검사: 사용자가 말한 이름이거나 앞 결과의 제품 코드여야 함 (에이전트가 지어낸 제품 거절)
    said = compact(" ".join(_texts(state)))
    # 앞 결과의 제품 코드는 이번 질문이 순위 · 지칭으로 가리킨 것(refs)과 되묻기 중인 제품만 인정
    # (에이전트가 앞 추천의 다른 제품 코드를 끼워 넣는 것 방지 — 11-27 화면 확인에서 발견)
    known = set(state.get("pending_goods") or [])
    # 직전 턴에 요약 · 비교한 제품도 인정 ("기준 없이 다시 봐줘"처럼 이름 없이 앞 제품을 다시 볼 때)
    for k in ("summarize", "compare"):
        lr = (state.get("last_results") or {}).get(k) or {}
        if lr.get("turn") == state.get("turn", 0) - 1:
            known |= set([lr.get("goods_no")] if lr.get("goods_no") else []) | set(lr.get("goods_nos") or [])
    # 직전에 되물은 후보(제품 코드)도 인정 — 되묻기 답 "퍼플" 뒤에 에이전트가 후보의 전체 이름 · 코드를 넘김
    known |= {c["goods_no"] for it in pending for c in it.get("candidates", [])}
    refs_now, _ = resolve_references(_current_text(state), state.get("last_results") or {}, state.get("turn", 0))
    known |= set(refs_now)
    if not refs_now:   # 지칭 없이 "그 제품" 같은 말도 없으면, 최근 단일 결과 제품은 이름이 질문에 있을 때만
        pass
    rejected_names = []
    for name in names:
        name = (name or "").strip()
        if not name:
            continue
        # 앞에서 확정해 둔 제품(되묻기 중인 제품 · 지칭한 제품)의 전체 이름이면 인정
        #   (R20: "닥터지랑 비교해줘" → "몰라요" 뒤 에이전트가 "닥터지 그린 마일드 업 선 플러스"를 넘김)
        r0 = resolve_product(name) if known else {"status": ""}
        if r0["status"] == "ok" and r0["goods_no"] in known:
            resolved.append(r0["goods_no"]); continue
        in_pending = any(pick_candidate(name, it["candidates"]) for it in pending) or \
            any(name == c.get("name") for it in pending for c in it.get("candidates", []))
        if name not in known and not in_pending and not _said_name(name, said):
            rejected_names.append({"필드": "products", "값": name, "이유": "사용자가 말하지 않은 제품"})
            continue
        if refs and any(w in name for w in ("위", "그 제품", "그거", "아까")):
            continue
        if pending:
            hit = None
            for it in pending:
                c = pick_candidate(name, it["candidates"])
                if c:
                    hit = c["goods_no"]; break
            if hit:
                resolved.append(hit); continue
        r = resolve_product(name)
        if r["status"] == "ok":
            resolved.append(r["goods_no"])
        elif r["status"] == "ambiguous":
            if "ambiguous" in asked:
                g = most_reviewed([c["goods_no"] for c in r["candidates"]])
                resolved.append(g)
                notices.append(f"{josa(name, '은/는', True)} 리뷰가 가장 많은 {josa(_product_name(g), '으로/로')} 봤어요.")
            else:
                ambiguous.append(r)
        else:
            not_found.append(r)
    # 에이전트가 넘긴 이름을 거절했으면 사용자가 실제로 말한 이름으로 제품 확정 (여러 개에 걸리면 되묻기)
    if rejected_names and not resolved and not ambiguous:
        for h in names_in_text(_current_text(state)):
            r = h["r"]
            if r["status"] == "ok":
                resolved.append(r["goods_no"])
            elif "ambiguous" in asked:
                g = most_reviewed([c["goods_no"] for c in r["candidates"]])
                resolved.append(g)
                notices.append(f"{josa(h['query'], '은/는', True)} 리뷰가 가장 많은 {josa(_product_name(g), '으로/로')} 봤어요.")
            else:
                ambiguous.append({**r, "query": h["query"]})
    resolved = list(dict.fromkeys(refs + resolved))
    if st and not refs and not resolved:
        stale = True
    return {"resolved": resolved, "ambiguous": ambiguous, "not_found": not_found, "notices": notices, "stale": stale,
            "rejected": rejected_names}


GENERIC_NAME_WORDS = {"선크림", "썬크림", "선세럼", "선", "크림", "세럼", "제품", "선케어"}
EXCLUDE_RE = r"빼고|빼서|말고|제외|외에|뺀|빼줘|빼 줘"
SIMILAR_RE = r"비슷한|비슷하게|같은 느낌|대신할"
# 한 문장에 다른 일(비교 · 요약)도 같이 시킨 조합 질문 — 이름은 그 일의 대상이라 추천을 가로채지 않음
COMBO_RE = r"비교|요약|어때|어떤지|그리고|해주고|알려주고|추천해 주고"


def name_first(text: str) -> bool:
    """제품 이름이 있는 질문을 추천보다 제품 확정으로 먼저 보낼지 (제외 · 비슷한 · 조합 질문은 아님)"""
    import re
    return not (re.search(EXCLUDE_RE, text or "") or re.search(SIMILAR_RE, text or "") or re.search(COMBO_RE, text or ""))


def names_in_text(text: str) -> list[dict]:
    """
    사용자가 실제로 쓴 제품 · 브랜드 이름 → [{"query": 말한 이름, "r": resolve_product 결과(ok · ambiguous)}]
    브랜드 단어(카탈로그 이름의 첫 단어)에서 시작하는 조각만 봄 ("나", "선크림" 같은 말이 제품으로 잡히지 않게)
    조각은 4단어 → 1단어 순: 한 제품으로 확정되는 가장 긴 조각, 없으면 후보가 여럿인 가장 긴 조각
    """
    import re
    from rag.products import resolve_product, catalog
    brands = {compact(c["tokens"][0]) for c in catalog().values() if len(compact(c["tokens"][0])) >= 2}
    ms = list(re.finditer(r"[가-힣A-Za-z0-9]+", text or ""))
    words = [re.sub(r"(이랑|랑|하고|은|는|이|가|을|를|도|요|와|과|의)$", "", m.group()) for m in ms]
    out, i = [], 0
    while i < len(words):
        if not any(compact(words[i]).startswith(b) for b in brands):
            i += 1
            continue
        best, best_size = None, 1
        for size in range(min(4, len(words) - i), 0, -1):
            q = " ".join(w for w in words[i:i + size] if w)
            r = resolve_product(q)
            if r["status"] == "ok":
                best, best_size = (q, r), size
                break
            if r["status"] == "ambiguous" and best is None:
                best, best_size = (q, r), size
        if best:
            q, r = best
            # 끝의 일반 단어("선크림")는 이름에서 뺌 — 되묻기 문구용
            from rag.products import STOPWORDS
            qs = [w for w in q.split() if w not in GENERIC_NAME_WORDS and w not in STOPWORDS] or q.split()
            # span (11-30): 질문 글에서 이 이름이 차지한 그대로의 부분 (조사 · 사이의 '선크림'까지) — 이름 지우기용
            #   query는 조사를 떼고 일반 단어를 빼서 글과 글자가 달라질 수 있음 (끝 '이'를 조사로 떼거나 사이 '선크림'을 뺌)
            out.append({"query": " ".join(qs), "r": r, "span": (text or "")[ms[i].start():ms[i + best_size - 1].end()]})
            i += best_size
        else:
            i += 1
    return out


def _said_name(name: str, said: str) -> bool:
    """에이전트가 넘긴 이름이 사용자 말에 있는지: 일반 단어를 뺀 모든 단어가 사용자 말에 있어야 함
    ('달바 화이트'는 '달바'만 말했으면 거절 — 11-28 화면 확인에서 지어낸 이름이 통과하던 문제)"""
    toks = [compact(t) for t in name.split() if compact(t) and t not in GENERIC_NAME_WORDS]
    if not toks:   # "선크림"처럼 일반 단어뿐이면 제품 이름이 아님 (추천을 요약 도구로 돌려 쓰는 것 방지, 11-28)
        return False
    c = compact(name)
    if c and c in said:
        return True
    return bool(toks) and all(t in said for t in toks)


def _stop(runtime, status: str, instruction: str) -> Command:
    """계산하지 않고 끝냄 (블록 없음). 답변 조립은 이 호출을 불린 도구로 세지 않음"""
    return Command(update={"messages": [ToolMessage(content=json.dumps(
        {"status": status, "지시": instruction}, ensure_ascii=False), tool_call_id=runtime.tool_call_id)]})


NEED_CRITERION_INSTRUCTION = ("처음 보는 기준이 있어요: {raws}. 이 기준을 세려면 build_criterion 도구를 기준마다 부른 뒤, "
                              "같은 도구를 다시 부르세요. 세지 않아도 되면 같은 도구를 다시 부르면 그 기준만 빼고 계산합니다.")


def _this_turn_statuses(st) -> list[str]:
    """이번 사용자 말 뒤에 나온 도구 결과의 status 목록"""
    out = []
    for m in reversed(st.get("messages", [])):
        if getattr(m, "type", "") == "human" and not is_system_note(m):
            break
        if getattr(m, "type", "") == "tool":
            try:
                out.append(json.loads(m.content).get("status", ""))
            except Exception:
                pass
    return out


def _unknown_criteria(cond) -> list[str]:
    """처음 보는 7개 밖 기준 (LLM 없음 — graph/criteria.resolve)"""
    from graph import criteria as C
    if cond["needs_state"].get("needs_carried"):
        return []
    return [o for o in cond["needs_state"].get("other_needs", []) if C.resolve(o)["layer"] == "처음"]


def _ask_criterion(runtime, st, cond):
    """처음 보는 기준이 있고 이번 턴에 아직 안 알렸으면 → 계산하지 않고 에이전트에게 알림 (한 턴에 한 번)"""
    raws = _unknown_criteria(cond)
    if raws and "need_criterion" not in _this_turn_statuses(st):
        return Command(update={"messages": [ToolMessage(content=json.dumps(
            {"status": "need_criterion", "criteria": raws, "지시": NEED_CRITERION_INSTRUCTION.format(raws=", ".join(raws))},
            ensure_ascii=False), tool_call_id=runtime.tool_call_id)]})
    return None


def _recommend_only(st) -> bool:
    """추천을 묻는 말 · 제품 없이 조건만 물은 말인데 사용자가 제품 이름을 말하지 않음
    → 요약 · 비교 도구로 돌려 쓰지 않음 (11-28 추천 제거, "지성 유저들은 뭘 좋아해?"에 summarize("지성")을 부르던 것)"""
    from graph.nodes import wants_recommend, condition_only
    cur = _current_text(st)
    if names_in_text(cur) or resolve_references(cur, st.get("last_results") or {}, st.get("turn", 0))[0]:
        return False
    return wants_recommend(cur) or condition_only(cur)


NO_REC_INSTRUCTION = "추천은 하지 않습니다. 도구를 더 부르지 말고 아무 말 없이 끝내세요 (안내는 코드가 붙입니다)."
NO_PRODUCT_INSTRUCTION = ("사용자가 제품 이름을 말하지 않았어요. 도구를 더 부르지 마세요. "
                          "범위 밖 질문이면 [범위 밖]만 출력하세요.")


def products_in_text(text: str) -> list[str]:
    """질문에 쓴 제품 이름 → 제품 코드 (이어진 단어 5개 → 1개 순으로 가장 긴 이름이 한 제품으로 확정되면)"""
    import re
    from rag.products import resolve_product, STOPWORDS
    words = [re.sub(r"(이랑|랑|하고|은|는|이|가|을|를|도|요|와|과)$", "", w) for w in re.findall(r"[가-힣A-Za-z0-9]+", text or "")]
    used, out = [False] * len(words), []
    for size in range(5, 0, -1):
        for i in range(len(words) - size + 1):
            if any(used[i:i + size]):
                continue
            chunk = [w for w in words[i:i + size] if w]
            if not chunk or (size == 1 and (chunk[0] in STOPWORDS or len(chunk[0]) < 2)):
                continue
            r = resolve_product(" ".join(chunk))
            if r["status"] == "ok":
                if r["goods_no"] not in out:
                    out.append(r["goods_no"])
                for k in range(i, i + size):
                    used[k] = True
    return out


NEEDS_DESC = "원하는 기준 [{기준, 근거}]. 이번 질문에 기준이 없으면 생략(앞 기준을 코드가 이어 씀). 근거는 사용자 말 그대로"
OTHER_DESC = "7개 밖 기준 (사용자 표현 그대로, 형식 예: ['OO 없는', 'XX 잘 되는'] — OO · XX는 사용자 말 그대로)"


# ── 도구 1: 추천 ─────────────────────────────────────────────────────────────

@tool
def recommend_sunscreen(
    runtime: ToolRuntime,
    needs: Annotated[list[NeedArg] | None, NEEDS_DESC] = None,
    other_needs: Annotated[list[str] | None, OTHER_DESC] = None,
    skin_type: Annotated[ValueArg | None, "피부타입과 근거 문구. 이번에 말하지 않았으면 생략"] = None,
    skin_tone: Annotated[ValueArg | None, "피부톤과 근거 문구. 말하지 않았으면 생략"] = None,
    exclude: Annotated[list[str] | None, "빼고 추천할 제품 코드 · 이름 ('다른 거 추천해줘'면 생략 — 코드가 이미 추천한 것을 뺌)"] = None,
) -> Command:
    """올리브영 선크림 30개 중 5개 추천. 순위 · 숫자는 코드가 정한다 (전체 사용자 리뷰 긍정률 기준)."""
    from graph.nodes import wants_other_products, ASK_SKIN_PROMPT, ASK_SKIN_AND_NEEDS_PROMPT
    st = runtime.state
    from graph.nodes import is_non_sunscreen_request
    if is_non_sunscreen_request(_current_text(st)):
        return Command(update={"messages": [ToolMessage(content=json.dumps(
            {"status": "out_of_scope", "지시": "선크림이 아닌 제품입니다. [범위 밖]만 출력하세요."}, ensure_ascii=False),
            tool_call_id=runtime.tool_call_id)]})
    _status("조건을 확인하는 중…", "🔎", sid="cond")
    cond = check_conditions(st, _dump(needs), other_needs, _dump(skin_type), _dump(skin_tone))
    ns = cond["needs_state"]
    _status("", "🔎", done="조건 확인 · " + " · ".join(
        [x for x in [cond["skin_type"] or "피부타입 모름", cond["skin_tone"]] if x]
        + [NEEDS_BY_KEY[n].label for n in ns.get("user_needs", [])] + ns.get("other_needs", [])), sid="cond")
    _log_rejected(cond["rejected"])   # 거절 기록은 진행 상태 줄에 내지 않고 로그에만 (11-28)
    asked = st.get("asked") or []
    import re as _re
    cur = _current_text(st)
    # 질문에 브랜드 · 제품 이름이 있으면 추천보다 제품 확정이 먼저 (같은 문장이 앞 대화에 따라 추천 / 요약으로 갈리지 않게)
    #   예외: "X 말고 · 빼고"(제외), "X와 비슷한"(비슷한 제품 추천)
    hits = names_in_text(cur) if name_first(cur) else []
    if hits:
        amb = [{**h["r"], "query": h["query"]} for h in hits if h["r"]["status"] == "ambiguous"]
        oks = list(dict.fromkeys(h["r"]["goods_no"] for h in hits if h["r"]["status"] == "ok"))
        if amb and "ambiguous" not in asked:
            from rag.products import ask_ambiguous_question
            return _ask(runtime, "ambiguous", ask_ambiguous_question(amb),
                        [c for it in amb for c in it["candidates"]], cond, {"pending_candidates": amb})
        if amb:
            from rag.products import most_reviewed
            oks += [most_reviewed([c["goods_no"] for c in it["candidates"]]) for it in amb]
        if len(oks) == 1:
            return _summarize_one(runtime, st, cond, oks[0], [])
        if len(oks) >= 2:
            return Command(update={"messages": [ToolMessage(content=json.dumps(
                {"status": "wrong_tool", "지시": "질문에 제품 이름이 여러 개 있어요. compare_products를 그 제품들로 부르세요."},
                ensure_ascii=False), tool_call_id=runtime.tool_call_id)]})
    if not cond["skin_type"] and "skin_type" not in asked:
        with_needs = not ns.get("user_needs") and not ns.get("other_needs")
        return _ask(runtime, "skin_type", ASK_SKIN_AND_NEEDS_PROMPT if with_needs else ASK_SKIN_PROMPT, [], cond)
    excl = []
    # 이미 추천한 제품을 전부 빼는 건 "다른 거 추천해줘"류일 때만 (exclude 인자가 있다는 이유로는 하지 않음)
    if wants_other_products(cur):
        excl = list(st.get("recommended_products") or [])
    # exclude 인자도 근거 검사: 사용자 말에 "빼고 · 말고 · 제외"와 그 대상 이름이 있을 때만
    if exclude:
        from rag.products import resolve_product
        said = compact(" ".join(_texts(st)))
        known = set(st.get("recommended_products") or [])
        for e in exclude:
            ok_said = _re.search(EXCLUDE_RE, cur) and (e in known or _said_name(e, said))
            if not ok_said:
                cond["rejected"].append({"필드": "exclude", "값": e, "이유": "사용자가 빼 달라고 하지 않음"})
                continue
            if e in known:
                excl.append(e); continue
            r = resolve_product(e)
            if r["status"] == "ok":
                excl.append(r["goods_no"])
            elif r["status"] == "ambiguous":   # "달바 말고" → 달바 제품 전부
                excl += [c["goods_no"] for c in r["candidates"]]
        _log_rejected([x for x in cond["rejected"] if x["필드"] == "exclude"])
    res = T.recommend(
        skin_type=cond["skin_type"], skin_tone=cond["skin_tone"], needs=ns.get("user_needs", []),
        other_needs=ns.get("other_needs", []), exclude=excl, question=_current_text(st),
        skin_type_note=cond["skin_type_note"], needs_carried=ns.get("needs_carried", False),
    )
    d = res.get("data", {})
    summary = {"tool": "recommend", "products": [{"rank": it["rank"], "goods_no": it["goods_no"], "name": it["name"]}
                                                  for it in d.get("items", [])]}
    turn = st.get("turn", 0)
    update = {
        "recommended_products": d.get("goods_nos", []),
        "last_results": {"recommend": {"goods_nos": d.get("goods_nos", []),
                                       "names": [it["name"] for it in d.get("items", [])],
                                       "needs": d.get("needs", []), "turn": turn}},
    }
    return _finish(runtime, "recommend", res, cond, summary, update)


# ── 도구 2: 비교 ─────────────────────────────────────────────────────────────

@tool
def compare_products(
    runtime: ToolRuntime,
    products: Annotated[list[str], Field(description="비교할 제품 2~4개: 사용자가 말한 이름 그대로 또는 앞선 도구 결과의 제품 코드",
                                         min_length=2, max_length=4)],
    needs: Annotated[list[NeedArg] | None, NEEDS_DESC] = None,
    other_needs: Annotated[list[str] | None, OTHER_DESC] = None,
    skin_type: Annotated[ValueArg | None, "피부타입과 근거 문구 (예시 리뷰에만 씀)"] = None,
    skin_tone: Annotated[ValueArg | None, "피부톤과 근거 문구"] = None,
) -> Command:
    """제품 2~4개를 비교한다. 사용자가 제품 이름을 둘 이상 말하고 그중 어느 쪽이 더 · 덜한지 고르거나 차이를 물으면
    '비교'라는 말이 없어도 이 도구를 한 번 부른다 (제품마다 요약 도구를 따로 부르지 않는다).
    기준별 우세 / 약간 우세 / 비슷 판정은 코드가 전체 사용자 리뷰 숫자로 정한다."""
    from graph.nodes import _product_name, ASK_COMPARE_PROMPT
    from rag.products import ask_ambiguous_question
    st = runtime.state
    if _recommend_only(st) and not st.get("pending_goods"):
        return _stop(runtime, "no_recommend", NO_REC_INSTRUCTION)
    cond = check_conditions(st, _dump(needs), other_needs, _dump(skin_type), _dump(skin_tone))
    r = _resolve_names(products, st)
    cond["rejected"] = cond["rejected"] + r["rejected"]
    if r["rejected"] and not (r["resolved"] or r["ambiguous"] or r["not_found"] or st.get("pending_goods")
                              or products_in_text(_current_text(st))):
        _log_rejected(cond["rejected"])
        return _stop(runtime, "no_product", NO_PRODUCT_INSTRUCTION)
    if r["stale"]:
        return _plain(runtime, cond, "stale", "말씀하신 제품이 최근 대화에서 찾을 수 없어요. 제품 이름을 다시 알려주세요.")
    if r["ambiguous"]:
        items = r["ambiguous"]
        return _ask(runtime, "ambiguous", ask_ambiguous_question(items),
                    [c for it in items for c in it["candidates"]], cond, {"pending_candidates": items})
    goods = r["resolved"]
    # 되묻기 중이던 제품은 이번 답에서 이름을 다시 찾지 못해도 유지 (지어낸 이름만 넘어온 경우 빈 목록으로 계산하지 않게)
    for g in st.get("pending_goods") or []:
        if g not in goods:
            goods.insert(0, g)
    # 질문에 쓴 제품 이름은 코드가 직접 찾아 넣음 (에이전트가 빠뜨리거나 다른 코드로 바꿔도)
    if len(goods) < 2:   # 비교 대상이 모자랄 때만 채움 ("비교하고 X도 어떤지"의 X를 비교에 넣지 않게)
        for g in products_in_text(_current_text(st)):
            if g not in goods and len(goods) < 2:
                goods.append(g)
    if r["not_found"] and not goods:
        return _plain(runtime, cond, "not_found", " ".join(
            f"{josa(x['query'], '은/는', True)} 수집한 올리브영 선크림 30개 제품에 없어요." for x in r["not_found"]))
    if len(goods) < 2:
        if "compare_products" not in (st.get("asked") or []):
            q = f"{josa(_product_name(goods[0]), '과/와')} 비교할 제품을 알려주세요." if goods else ASK_COMPARE_PROMPT
            return _ask(runtime, "compare_products", q, [], cond, {"pending_goods": goods})
        if goods:   # 이미 물었는데도 1개 → 그 제품 요약
            return _summarize_one(runtime, st, cond, goods[0], r["notices"] + ["비교할 제품이 하나뿐이라 그 제품 요약으로 답했어요."])
    if len(goods) < 2:   # 안전망: 비교할 제품이 모자라면 계산하지 않음
        return _plain(runtime, cond, "not_found", "비교할 제품을 두 개 알려주세요.")
    ns = cond["needs_state"]
    ask = _ask_criterion(runtime, st, cond)
    if ask:
        return ask
    res = T.compare(goods_nos=goods, needs=ns.get("user_needs", []), other_needs=ns.get("other_needs", []),
                    skin_type=cond["skin_type"], skin_tone=cond["skin_tone"], question=_current_text(st),
                    skin_type_note=cond["skin_type_note"], extra_notices=r["notices"], build_unknown=False)
    d = res.get("data", {})
    summary = {"tool": "compare", "products": d.get("products", []),
               "verdicts": [{"기준": x["axis"], "판정": x["verdict"], "우세": x.get("winner_name", "")} for x in d.get("rows", [])]}
    update = {"last_results": {"compare": {"goods_nos": goods, "names": [p["name"] for p in d.get("products", [])],
                                           "turn": st.get("turn", 0)}},
              "pending_candidates": [], "pending_goods": []}
    return _finish(runtime, "compare", res, cond, summary, update)


# ── 도구 3: 제품 평가 요약 ───────────────────────────────────────────────────

def _summarize_one(runtime, st, cond, goods_no, notices):
    from graph.nodes import _product_name
    ns = cond["needs_state"]
    ask = _ask_criterion(runtime, st, cond)
    if ask:
        return ask
    res = T.summarize(goods_no=goods_no, skin_type=cond["skin_type"], skin_tone=cond["skin_tone"],
                      needs=ns.get("user_needs", []), other_needs=ns.get("other_needs", []),
                      question=_current_text(st), asked_now=not ns.get("needs_carried", False),
                      skin_type_note=cond["skin_type_note"], extra_notices=notices, build_unknown=False)
    d = res.get("data", {})
    summary = {"tool": "summarize", "product": {"goods_no": goods_no, "name": d.get("name")},
               "condition": d.get("condition")}
    update = {"last_results": {"summarize": {"goods_no": goods_no, "name": d.get("name"), "turn": st.get("turn", 0)}},
              "pending_candidates": [], "pending_goods": []}
    return _finish(runtime, "summarize", res, cond, summary, update)


def _plain(runtime, cond, status, text):
    """제품 없음 · 기억 범위 밖 — 코드가 정한 안내를 블록으로"""
    res = {"status": status, "data": {"tool": status}, "markdown": f"> ℹ️ {text}", "notices": []}
    return _finish(runtime, status, res, cond, {"tool": status, "message": text}, {})


@tool
def summarize_product(
    runtime: ToolRuntime,
    product: Annotated[str, "요약할 제품: 사용자가 말한 이름 그대로 또는 앞선 도구 결과의 제품 코드"],
    needs: Annotated[list[NeedArg] | None, NEEDS_DESC] = None,
    other_needs: Annotated[list[str] | None, OTHER_DESC] = None,
    skin_type: Annotated[ValueArg | None, "피부타입과 근거 문구 (말했으면 그 사용자 리뷰로 요약)"] = None,
    skin_tone: Annotated[ValueArg | None, "피부톤과 근거 문구"] = None,
) -> Command:
    """제품 하나의 리뷰만 요약한다 (평가 요약). 여러 제품 중 어느 쪽이 더 · 덜한지 고르거나 차이를 묻는 질문에는 쓰지 않는다
    (그때는 compare_products). 제품마다 따로 어떤지 물을 때만 제품마다 부른다.
    기준별 숫자는 코드가 붙인다. 피부타입이 없어도 묻지 않는다."""
    from rag.products import ask_ambiguous_question
    st = runtime.state
    if _recommend_only(st) and not st.get("pending_candidates"):
        return _stop(runtime, "no_recommend", NO_REC_INSTRUCTION)
    cond = check_conditions(st, _dump(needs), other_needs, _dump(skin_type), _dump(skin_tone))
    r = _resolve_names([product], st)
    cond["rejected"] = cond["rejected"] + r["rejected"]
    if r["stale"]:
        return _plain(runtime, cond, "stale", "말씀하신 제품이 최근 대화에서 찾을 수 없어요. 제품 이름을 다시 알려주세요.")
    if r["ambiguous"]:
        items = r["ambiguous"]
        return _ask(runtime, "ambiguous", ask_ambiguous_question(items),
                    [c for it in items for c in it["candidates"]], cond, {"pending_candidates": items})
    if not r["resolved"] and not r["not_found"]:
        # 에이전트가 지어낸 · 일반 이름만 있었고 사용자 말에서도 제품 이름을 못 찾음 → 블록 없이 끝냄
        _log_rejected(cond["rejected"])
        return _stop(runtime, "no_product", NO_PRODUCT_INSTRUCTION)
    if not r["resolved"]:
        nf = r["not_found"][0]
        msg = f"{josa(nf['query'], '은/는', True)} 수집한 올리브영 선크림 30개 제품에 없어요."
        if nf.get("similar"):
            msg += " 비슷한 이름: " + ", ".join(nf["similar"])
        return _plain(runtime, cond, "not_found", msg)
    g = r["resolved"][0]
    if any(b.get("turn") == st.get("turn") and b.get("data", {}).get("goods_no") == g for b in st.get("blocks", [])):
        return Command(update={"messages": [ToolMessage(content=json.dumps(
            {"status": "duplicate", "지시": "이 제품 요약은 이번 턴에 이미 만들었어요. 그 블록을 쓰세요."}, ensure_ascii=False),
            tool_call_id=runtime.tool_call_id)]})
    return _summarize_one(runtime, st, cond, g, r["notices"])


# ── 도구 4: 기준 만들기 (11-30) ──────────────────────────────────────────────

@tool
def build_criterion(
    runtime: ToolRuntime,
    expression: Annotated[str, "사용자가 말한 기준 표현 그대로 (예: '커버', '다크닝', '각질 부각')"],
) -> Command:
    """처음 보는 기준(7개 · 저장된 기준이 아닌 것)을 리뷰에서 셀 수 있게 만든다. 단어 묶음 · 판별 설명은 이 도구 안에서
    AI가 만들고 코드가 검사 · 저장한다(단계 수는 코드가 정함). 요약 · 비교 도구가 need_criterion을 돌려줬을 때만 부른다."""
    from graph import criteria_builder as B
    st = runtime.state
    said = compact(" ".join(_texts(st)))
    if not compact(expression) or compact(expression) not in said:
        return _stop(runtime, "rejected", "사용자 말에 없는 기준이에요. 이 기준은 만들지 말고 요약 · 비교 도구를 다시 부르세요.")
    _status(f"'{expression}' 기준을 만드는 중…", "🧩", sid="crit:" + expression)
    res = B.build(expression, _current_text(st), [])
    _status("", "🧩", done=f"'{expression}' 기준 " + {"saved": "만들어 저장", "reused": f"→ 기존 '{res.get('name')}'",
                                                      "exists": "이미 있음", "failed": "만들지 못함",
                                                      "unknowable": "리뷰로 알 수 없음",
                                                      "absent": "리뷰에 그 말이 없음"}.get(res["status"], res["status"]),
            sid="crit:" + expression)
    summary = {"status": "criterion_" + res["status"], "name": res.get("name"), "fixes": res.get("fixes", 0),
               "지시": "이제 요약 · 비교 도구를 다시 부르세요." if res["status"] in ("saved", "reused", "exists")
               else "이 기준은 셀 수 없어요. 요약 · 비교 도구를 다시 부르면 이 기준은 안내만 붙습니다."}
    return Command(update={"messages": [ToolMessage(content=json.dumps(summary, ensure_ascii=False),
                                                    tool_call_id=runtime.tool_call_id)]})


# 추천 도구는 뺌 (11-28 추천 기능 제거) — recommend_sunscreen 함수는 기록 · 비교용으로 남김
AGENT_TOOLS = [compare_products, summarize_product, build_criterion]
