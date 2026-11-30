"""
graph/agent_graph.py
에이전트 그래프 (7단계) — langchain create_agent + 미들웨어. 워크플로(main_graph)는 그대로 둔다

  사용자 질문 → 에이전트(LLM): 어떤 도구를, 어떤 순서로(또는 동시에), 어떤 제품에 대해 부를지 + 조건(근거 문구와 함께)
             → 도구(코드): 쓰기 전 검사 → 필수 필드 확인(없으면 되묻기) → 계산 → 블록을 state에 저장
             → 답변 조립(코드): [[블록:N]] 자리표시를 저장된 블록으로 바꿈 → 숫자 · 순위 · 표가 LLM을 거치지 않음

미들웨어
  - before_agent: 턴 번호 +1, 블록은 이번 턴 + 직전 턴만 보관
  - wrap_model_call: LLM에 넣는 대화 문맥을 최근 MEMORY_TURNS턴으로 (턴 단위)
  - ToolCallLimitMiddleware: 한 턴에 도구 호출 최대 6번
  - wrap_tool_call: 같은 도구를 같은 인자로 다시 부르지 않기 · 도구 오류는 숨기지 않고 알림
  - after_model: 범위 안 질문인데 도구 없이 답하거나 스스로 되물으려 하면 한 번 되돌려 도구를 먼저 부르게 함
  - after_agent: 답변 조립 + 안전망 (도구 없이 제품 이름 · 숫자를 말하면 버리고 안내 문구)
"""

import os
import uuid
import json
import re
from typing import Annotated, Any, NotRequired

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ToolCallLimitMiddleware,
    hook_config,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from graph.agent_tools import AGENT_TOOLS
from graph.memory import is_system_note, MEMORY_TURNS, recent_turns

MAX_TOOL_CALLS = 6
OUT_MARK = "[범위 밖]"


# ── 공유 state (병렬 도구 호출이 같은 칸에 동시에 써도 되게 reducer를 둠) ──────────────

def _last(a, b):
    return b if b is not None else a


def _union(a, b):
    return list(dict.fromkeys(list(a or []) + list(b or [])))


def _merge_dict(a, b):
    out = dict(a or {})
    out.update(b or {})
    return out


def _blocks(a, b):
    """블록 목록: 도구가 [블록]을 보내면 더하고, before_agent가 {"keep": [...]}를 보내면 그것으로 바꿈"""
    if isinstance(b, dict) and "keep" in b:
        return list(b["keep"])
    return list(a or []) + list(b or [])


class AgentGraphState(AgentState):
    skin_type: NotRequired[Annotated[str, _last]]
    skin_tone: NotRequired[Annotated[str, _last]]
    skin_type_note: NotRequired[Annotated[str, _last]]
    user_needs: NotRequired[Annotated[list[str], _last]]
    need_quotes: NotRequired[Annotated[list[str], _last]]
    other_needs: NotRequired[Annotated[list[str], _last]]
    asked_terms: NotRequired[Annotated[list[str], _last]]      # 11-30 실행 기록용
    asked_choices: NotRequired[Annotated[list, _last]]      # 12-01 실행 기록용 (표현마다 고른 기준)
    intake_raw: NotRequired[Annotated[str | None, _last]]   # 12-01 실행 기록용 (파싱 전 원본)
    needs_carried: NotRequired[Annotated[bool, _last]]
    asked: NotRequired[Annotated[list[str], _union]]
    pending_ask: NotRequired[Annotated[str, _last]]
    pending_tool: NotRequired[Annotated[str, _last]]
    ask_question: NotRequired[Annotated[str, _last]]
    ask_choices: NotRequired[Annotated[list[str], _last]]
    pending_candidates: NotRequired[Annotated[list[dict], _last]]
    pending_goods: NotRequired[Annotated[list[str], _last]]
    recommended_products: NotRequired[Annotated[list[str], _union]]
    last_results: NotRequired[Annotated[dict, _merge_dict]]
    blocks: NotRequired[Annotated[list[dict], _blocks]]
    retrieved_docs: NotRequired[Annotated[list, _last]]
    turn: NotRequired[Annotated[int, _last]]
    turn_start: NotRequired[Annotated[int, _last]]
    nudged: NotRequired[Annotated[bool, _last]]
    answer_meta: NotRequired[Annotated[dict, _last]]


# ── 시스템 프롬프트 ─────────────────────────────────────────────────────────

AGENT_SYSTEM_V1 = f"""당신은 올리브영 선크림 30개(리뷰 5,999건)의 리뷰 데이터로 답하는 어드바이저입니다.
할 수 있는 일은 두 가지뿐입니다: 제품 평가 요약(summarize_product) · 비교(compare_products).
추천은 하지 않습니다. 추천을 묻는 말("추천해줘", "다른 거 추천")에는 도구를 부르지 마세요. 안내 문구는 코드가 붙입니다.

도구 사용
- 범위 안 질문이면 반드시 도구를 먼저 부르세요. 도구 없이 제품 · 리뷰 · 숫자에 대해 말하지 마세요 (기억으로 숫자를 말하면 지어낸 숫자입니다).
- "A랑 B 비교해줘", "A랑 B 중 뭐가 나아?"는 compare_products 한 번 (요약을 먼저 부르지 마세요).
- 제품에 대한 숫자를 묻는 질문("닥터지 백탁 긍정률 몇 %야?")은 범위 안 → summarize_product.
- 단일 질문은 도구 1번. 여러 일을 한 번에 물으면 필요한 도구를 차례로, 서로 독립이면 한 번에 같이 부르세요.
  예: "닥터지랑 구달 각각 어때" → summarize_product 2개를 한 번에
      "닥터지랑 구달 비교하고 라운드랩도 어떤지" → compare_products → summarize_product
      "달바 퍼플 어때? 그것 말고 순한 것도 추천" → summarize_product만 (추천 부분은 코드가 안내)
- 같은 도구를 같은 인자로 다시 부르지 마세요.
- 조건 인자: needs는 [{{"기준": 7개 중 하나, "근거": 사용자 말 그대로}}]. 7개 = 보습, 발림성, 자극없음(순함), 산뜻함(안 끈적임 포함), 백탁없음, 밀림없음(화장 궁합: 밀림 · 들뜸 · 끼임), 번들거림없음.
  7개에 해당하지 않는 것(향, 톤업, 눈시림, 지속력, 흡수, 가격, 무기자차 등)은 other_needs에 사용자 표현 그대로. 끼워 맞추지 마세요.
  skin_type / skin_tone은 {{"값", "근거"}}. 사용자가 이번에 말하지 않은 조건은 생략하세요 (앞에서 말한 값은 코드가 기억합니다).
  피부타입에서 기준을 추론하지 마세요 ("지성" → 산뜻함 아님).
- 제품은 사용자가 말한 이름 그대로, 또는 앞선 도구 결과의 제품 코드(goods_no)로 넘기세요.

도구 결과 다루기
- status가 "ask"면: question을 그대로 사용자에게 전하고 턴을 끝내세요. 다른 도구를 부르지 마세요.
- rejected는 기록용입니다. 사용자에게 말하지 마세요 (필요하면 인자를 고쳐 다시 부르세요).
- status가 "wrong_tool"이면 지시대로 다른 도구를 부르세요.
- status가 "need_criterion"이면: 처음 보는 기준입니다. 그 기준을 세는 게 질문에 필요하면 기준마다 build_criterion(사용자 표현 그대로)을
  부른 뒤 같은 요약 · 비교 도구를 다시 부르세요. 필요 없으면 같은 도구를 바로 다시 부르세요 (그 기준만 빼고 계산합니다).
  build_criterion은 이때만 부르세요. 기준 단어 · 설명은 도구 안에서 정하니 인자는 사용자 표현 하나뿐입니다.
- 결과에는 block 번호가 있습니다. 최종 답변에서 표 · 순위 · 숫자는 직접 쓰지 말고 [[블록:번호]] 자리표시만 쓰세요.
  코드가 자리표시를 완성된 블록으로 바꿉니다.

최종 답변 형식
- [[블록:N]] 자리표시를 도구를 부른 순서대로 놓고, 필요하면 블록 사이에 짧은 연결 문장 한 줄.
- 제품 목록 · 표 · 제목을 다시 쓰지 마세요 (블록에 이미 있습니다).
- 블록 밖 문장은 모두 합쳐 1~2문장, 블록을 잇는 말만 씁니다 (예: "그중 1위와 2위를 비교해 봤어요.").
  제품을 평가하거나 권하는 말(좋다 · 적합하다 · 촉촉하다 · ~한 분께 추천)은 쓰지 마세요. 평가는 블록에 있습니다.
  블록 안의 안내 문구(ℹ️ · > 로 시작하는 줄)를 옮겨 적지 말고, 사용자가 하지 않은 말("~를 제외하고")을 쓰지 마세요.
  숫자(%, 건수, 평점, 순위 숫자)는 쓰지 마세요.
- 예: "[[블록:1]]\n\n그중 1위와 라운드랩을 비교해 봤어요.\n\n[[블록:2]]"
- 일부만 범위 밖이면(예: "닥터지 어때? 가격도 알려줘") 범위 안은 도구로 처리하고, 나머지는 "가격은 제가 가진 데이터에 없어요"처럼 밝히세요.
- 앞 답변에 대한 질문("표에서 '비슷'은 무슨 뜻이야?")은 이미 보여준 내용 안에서만 짧게 설명하세요.

범위 밖
- 요약 · 비교가 아닌 질문(날씨, "SPF가 뭐야?", "언제 발라야 해?", 선크림이 아닌 제품 추천, 인사 "안녕", "뭘 할 수 있어?")에는
  도구를 부르지 말고 정확히 {OUT_MARK} 한 단어만 출력하세요. 안내 문구는 코드가 붙입니다.
- 선크림이 아닌 제품(세럼, 로션, 토너, 쿠션 등) 추천 · 선크림 사용법 · 바르는 시기도 범위 밖입니다.
- 단, 제품 이름이나 사용감 기준(백탁 · 끈적임 · 보습 등) · 피부타입이 들어 있으면 범위 안입니다."""


# v2 (11-30 사용자 결정 · 시험 문제 2): 비교 질문을 요약 두 번으로 처리하던 것 — '제품 2개 = 요약 2번'으로 읽히던 예를
#   '각각 어때 → 요약 각각'과 '둘 중 어느 쪽 · 차이 → 비교 1번'을 나란히 (형식 예, 시험 문장 아님). 코드 규칙(정규식 · 강제)은 넣지 않음
_V1_COMPARE_LINE = '''- "A랑 B 비교해줘", "A랑 B 중 뭐가 나아?"는 compare_products 한 번 (요약을 먼저 부르지 마세요).'''
_V2_COMPARE_LINE = ('- 제품 이름이 둘 이상 나오고 그중 어느 쪽이 더 · 덜한지 고르거나 차이를 물으면 \'비교\'라는 말이 없어도 compare_products 한 번'
                    ' (제품마다 요약을 먼저 부르지 마세요). 제품마다 따로 어떤지 물을 때만 summarize_product를 제품마다.')
_V1_EXAMPLES = '''  예: "닥터지랑 구달 각각 어때" → summarize_product 2개를 한 번에
      "닥터지랑 구달 비교하고 라운드랩도 어떤지" → compare_products → summarize_product
      "달바 퍼플 어때? 그것 말고 순한 것도 추천" → summarize_product만 (추천 부분은 코드가 안내)'''
_V2_EXAMPLES = '''  형식 예 (A · B · C는 제품 이름, ○○는 기준):
      "A랑 B 각각 어때?" → summarize_product 2개를 한 번에 (제품마다 따로 묻는 말)
      "A랑 B 중에 ○○ 덜한 건?" · "A와 B는 ○○ 쪽으로 얼마나 달라?" → compare_products 1번 (둘 중 고르거나 차이를 묻는 말)
      "A랑 B 비교하고 C도 어떤지" → compare_products → summarize_product
      "A 어때? 그것 말고 다른 것도 추천" → summarize_product만 (추천 부분은 코드가 안내)'''
AGENT_SYSTEM_V2 = AGENT_SYSTEM_V1.replace(_V1_COMPARE_LINE, _V2_COMPARE_LINE).replace(_V1_EXAMPLES, _V2_EXAMPLES)
assert _V2_EXAMPLES in AGENT_SYSTEM_V2 and _V2_COMPARE_LINE in AGENT_SYSTEM_V2
# v2는 LangSmith에만 있음: 형식 예 하나("… 차이 알려줘")가 시험 문항과 6글자 겹쳐 말을 바꾼 것이 v3 (v2는 쓰지 않음)
AGENT_PROMPT_VERSIONS = {"v1": AGENT_SYSTEM_V1, "v3": AGENT_SYSTEM_V2}
AGENT_PROMPT_NOTES = {"v1": "11-30까지 운영 글",
                      "v3": "v1 + 비교 · 요약 도구 고르기를 의도로 (둘 중 어느 쪽 · 차이 → 비교 1번 / 각각 어때 → 요약 각각), 도구 설명도 같은 뜻 (운영 기본, 11-30)"}
AGENT_PROMPT_TAG = os.environ.get("AGENT_PROMPT_TAG", "v3")
AGENT_SYSTEM = AGENT_PROMPT_VERSIONS[AGENT_PROMPT_TAG]


# ── 미들웨어 ─────────────────────────────────────────────────────────────────

def _turn_messages(state: dict) -> list:
    msgs = state.get("messages", [])
    start = state.get("turn_start", 0)
    return msgs[start:]


def _tool_calls_this_turn(state: dict) -> list[dict]:
    out = []
    for m in _turn_messages(state):
        if getattr(m, "type", "") == "ai":
            out += list(getattr(m, "tool_calls", None) or [])
    return out


def _tool_results_this_turn(state: dict) -> list[dict]:
    out = []
    for m in _turn_messages(state):
        if getattr(m, "type", "") == "tool":
            try:
                out.append(json.loads(m.content))
            except Exception:
                out.append({"status": "error", "message": str(m.content)[:200]})
    return out


class MemoryMiddleware(AgentMiddleware):
    """턴 시작: 턴 번호 +1 · 블록은 이번 턴 + 직전 턴만 · 문맥은 최근 5턴"""
    state_schema = AgentGraphState

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state, runtime):
        turn = state.get("turn", 0) + 1
        keep = [b for b in state.get("blocks", []) if b.get("turn", 0) >= turn - 1]
        msgs = state.get("messages", [])
        start = max(i for i, m in enumerate(msgs) if getattr(m, "type", "") == "human") if msgs else 0
        from graph.events import emit
        emit({"type": "status", "id": f"understand{turn}", "state": "start", "icon": "🧭", "text": "질문을 이해하는 중…"})
        base = {"turn": turn, "blocks": {"keep": keep}, "turn_start": start, "nudged": False,
                "skin_type_note": "", "answer_meta": {}}
        # 요청 A (11-28): 피부타입 · 피부톤만 말한 턴 → LLM 없이 기억 + 정해진 문구 (워크플로 remember_node와 같음)
        from graph.nodes import skin_only, remember_text, REMEMBER_SUGGEST
        cur = msgs[start].content if msgs else ""
        so = skin_only(str(cur)) if not state.get("pending_ask") else None
        if so:
            st, tn = so[0] or state.get("skin_type", ""), so[1] or state.get("skin_tone", "")
            msg = remember_text(st, tn)
            md = msg + "\n\n이렇게 물어보세요:\n" + "\n".join(f"- {e}" for e in REMEMBER_SUGGEST)
            emit({"type": "status", "id": f"understand{turn}", "state": "done", "icon": "🧭",
                  "text": "피부 정보 기억 · " + " · ".join(x for x in (st, tn) if x)})
            emit({"type": "final", "kind": "notool", "text": msg, "suggest": REMEMBER_SUGGEST})
            return {**base, "skin_type": st, "skin_tone": tn, "messages": [AIMessage(content=md)],
                    "answer_meta": {"kind": "remember", "tool_calls": [], "suggest": REMEMBER_SUGGEST}, "jump_to": "end"}
        return base

    def wrap_model_call(self, request, handler):
        msgs = recent_turns(request.messages, MEMORY_TURNS)
        st = request.state
        if st.get("pending_ask") and not _tool_calls_this_turn(st):
            # 직전 턴에 도구가 되물었음 → 이번 말은 그 답. 같은 도구를 다시 부르게 알려 줌 (빈 답 · "모름"이어도)
            tool = st.get("pending_tool") or ("summarize_product" if st.get("pending_ask") == "ambiguous" else "")
            hint = (f"(시스템) 직전에 도구가 '{st.get('ask_question', '')}'라고 물었고, 방금 사용자 말은 그 답입니다. "
                    f"답이 비었거나 '모름'이어도 같은 요청을 이어서 처리하세요"
                    + (f": {tool}를 다시 부르세요." if tool else "."))
            msgs = msgs + [HumanMessage(content=hint)]
        request = request.override(messages=msgs)
        return handler(request)

    async def awrap_model_call(self, request, handler):
        request = request.override(messages=recent_turns(request.messages, MEMORY_TURNS))
        return await handler(request)


class ToolGuardMiddleware(AgentMiddleware):
    """같은 도구 · 같은 인자 재호출 막기, 도구 오류는 숨기지 않고 결과로 돌려줌"""

    def _precheck(self, request):
        """되돌릴 호출이면 ToolMessage, 아니면 None"""
        state = request.state
        call = request.tool_call
        sig = (call["name"], json.dumps(call.get("args", {}), sort_keys=True, ensure_ascii=False))
        # need_criterion(처음 보는 기준 알림)으로 끝난 호출은 계산하지 않았으므로 다시 불러도 됨 (11-30 기준 만들기)
        retry_ok = set()
        for m in state.get("messages", []):
            if getattr(m, "type", "") == "tool" and '"need_criterion"' in str(m.content):
                retry_ok.add(getattr(m, "tool_call_id", ""))
        earlier = [c for c in _tool_calls_this_turn(state) if c["id"] != call["id"] and c["id"] not in retry_ok]
        if any((c["name"], json.dumps(c.get("args", {}), sort_keys=True, ensure_ascii=False)) == sig for c in earlier):
            return _tool_msg(call, {"status": "duplicate", "지시": "같은 도구를 같은 인자로 이미 불렀어요. 앞 결과의 블록을 쓰세요."})
        user = next((m.content for m in reversed(state.get("messages", []))
                     if getattr(m, "type", "") == "human" and not is_system_note(m)), "")
        is_cmp_q = re.search(r"비교|vs|VS|뭐가 (더 )?나아|중에 뭐", str(user))
        asks_summary = re.search(r"어때|어떤지|요약|리뷰", str(user))
        cmp_called = any(c["name"] == "compare_products" for c in _tool_calls_this_turn(state))
        # 직전에 비교 제품을 되물었으면 이번 답은 비교로 (추천 · 요약으로 새지 않게)
        if state.get("pending_ask") == "compare_products" and call["name"] != "compare_products" and not earlier:
            return _tool_msg(call, {"status": "wrong_tool", "지시": "직전에 비교할 제품을 물었고 방금 말은 그 답입니다. compare_products를 같은 제품과 함께 다시 부르세요 (답이 '모름'이어도)."})
        # 같은 제품을 한 턴에 두 번 요약하지 않음 (이름이 달라도 같은 제품으로 확정되면)
        if call["name"] == "summarize_product":
            from rag.products import resolve_product
            def _g(c):
                arg = str((c.get("args") or {}).get("product", "")).strip()
                if re.fullmatch(r"A\d{12}", arg):
                    return arg
                r = resolve_product(arg)
                if r["status"] == "ok":
                    return r.get("goods_no")
                if r["status"] == "ambiguous" and len(r["candidates"]) == 1:
                    return r["candidates"][0]["goods_no"]
                return None
            g = _g(call)
            if g and any(c["name"] == "summarize_product" and _g(c) == g for c in earlier):
                return _tool_msg(call, {"status": "duplicate", "지시": "이 제품 요약은 이번 턴에 이미 불렀어요. 앞 결과의 블록을 쓰세요."})
        # 한 턴에 추천은 한 번 ("다른 거" 같은 재추천은 다음 턴에)
        if call["name"] == "recommend_sunscreen" and any(c["name"] == "recommend_sunscreen" for c in earlier):
            return _tool_msg(call, {"status": "wrong_tool", "지시": "이미 이번 턴에 추천했어요. 추천 결과의 제품 코드로 요청한 다음 작업(요약 · 비교)을 하세요."})
        # 비교를 물었는데 비교 도구 없이 요약부터 부르면 되돌림 (비교는 compare_products 한 번으로)
        if call["name"] == "summarize_product" and is_cmp_q and (not cmp_called or not asks_summary):
            return _tool_msg(call, {"status": "wrong_tool", "지시": "비교 질문입니다. 요약 대신 compare_products를 제품들과 함께 한 번 부르세요."})
        return None

    def wrap_tool_call(self, request, handler):
        pre = self._precheck(request)
        if pre is not None:
            return pre
        try:
            return handler(request)
        except Exception as e:  # 도구 오류는 숨기지 않음 → 에이전트가 사용자에게 안내
            return _tool_msg(request.tool_call, {"status": "error", "message": f"도구 오류: {type(e).__name__}: {str(e)[:200]}"})

    async def awrap_tool_call(self, request, handler):
        pre = self._precheck(request)
        if pre is not None:
            return pre
        try:
            return await handler(request)
        except Exception as e:
            return _tool_msg(request.tool_call, {"status": "error", "message": f"도구 오류: {type(e).__name__}: {str(e)[:200]}"})


def _tool_msg(call, payload):
    return ToolMessage(content=json.dumps(payload, ensure_ascii=False), tool_call_id=call["id"])


IN_SCOPE_HINT = re.compile(r"추천|비교|어때|어떤|나아|좋아|백탁|끈적|촉촉|보습|순한|자극|밀림|밀리|지속|눈시림|지성|건성|복합|민감|중성|톤업|1위|2위")


class ScopeGuardMiddleware(AgentMiddleware):
    """범위 안 질문인데 도구 없이 끝내려 하면(스스로 되묻기 · 일반 지식 답) 한 번 되돌려 도구를 먼저 부르게 함"""

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        msgs = state.get("messages", [])
        last = msgs[-1] if msgs else None
        # 첫 판단이 끝나면 "질문을 이해하는 중…"을 결과로 바꿈 (진행 상태 · 실제 한 일만)
        if isinstance(last, AIMessage) and len(_tool_calls_this_turn(state)) == len(last.tool_calls or []):
            from graph.events import emit
            names = {"recommend_sunscreen": "추천", "compare_products": "비교", "summarize_product": "제품 평가 요약"}
            seq = []   # 같은 도구가 이어지면 묶음 ("제품 평가 요약 2개")
            for c in last.tool_calls or []:
                n = names.get(c["name"], c["name"])
                if seq and seq[-1][0] == n:
                    seq[-1][1] += 1
                else:
                    seq.append([n, 1])
            txt = ("할 일 · " + " → ".join(n + (f" {k}개" if k > 1 else "") for n, k in seq)) if last.tool_calls \
                else "추천 · 요약 · 비교에 해당하지 않아요"
            emit({"type": "status", "id": f"understand{state.get('turn', 0)}", "state": "done", "icon": "🧭", "text": txt})
        if not isinstance(last, AIMessage) or last.tool_calls or state.get("nudged"):
            return None
        if _tool_calls_this_turn(state):
            return None
        text = last.content if isinstance(last.content, str) else str(last.content)
        user = next((m.content for m in reversed(msgs) if getattr(m, "type", "") == "human"), "")
        from rag.products import resolve_product
        names_hit = any(resolve_product(w)["status"] in ("ok", "ambiguous") for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", str(user))[:6])
        # [범위 밖]이라고 했어도 제품 이름이 있으면 범위 안 (예: "닥터지 백탁 긍정률 몇 %야?" → 도구로 숫자를 가져와야 함)
        from graph.nodes import is_non_sunscreen_request, _match_skin_type
        from graph.needs_lexicon import find_hits
        # 피부타입 · 기준 7개가 들어 있어도 범위 안 (워크플로 _not_out_of_scope와 같은 규칙)
        #   S1: "저 지성이에요"를 [범위 밖]으로 끝내 피부타입이 기억되지 않던 문제 (11-28)
        signal = names_hit or bool(_match_skin_type(str(user))) or any(h.kind == "need" for h in find_hits(str(user)))
        if OUT_MARK in text and (not signal or is_non_sunscreen_request(str(user))):
            return None
        # 추천만 물은 말(제품 이름 없음)은 도구 없이 끝내는 게 맞음 → 되돌리지 않음 (안내는 답변 조립에서)
        if wants_recommend(str(user)) and not names_hit:
            return None
        if IN_SCOPE_HINT.search(str(user)) or names_hit:
            from langchain_core.messages import RemoveMessage
            return {
                "messages": [RemoveMessage(id=last.id),
                             HumanMessage(content="(시스템) 범위 안 질문입니다. 답하거나 되묻기 전에 알맞은 도구를 먼저 부르세요. "
                                                  "되묻기가 필요한지는 도구가 정합니다. 범위 밖이면 [범위 밖]만 출력하세요.",
                                          id=f"nudge-{uuid.uuid4().hex[:12]}")],      # 12-01: 고유 id (캐시 키 겹침 막음)
                "nudged": True, "jump_to": "model",
            }
        return None


OUT_OF_SCOPE_MESSAGE = "저는 올리브영 선크림 30개의 리뷰를 바탕으로 제품 평가 요약 · 비교만 도와드려요."
from graph.nodes import OUT_OF_SCOPE_EXAMPLES, NO_RECOMMEND_MESSAGE, NO_RECOMMEND_EXAMPLES, wants_recommend  # noqa: E402
NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|건|개|점)")


def _product_names_in(text: str) -> list[str]:
    from rag.products import catalog
    names = []
    for c in catalog().values():
        brand = c["tokens"][0]
        if len(brand) >= 2 and brand in text:
            names.append(brand)
    return names


def _only_sentences(text: str) -> str:
    """
    블록 밖에는 연결 · 마무리 문장만 남김: 목록 · 제목 · 표 줄(제품 목록을 다시 쓴 것)과
    숫자(%, 건, 개, 점)가 든 문장은 지움 → 숫자 · 순위 · 표는 블록에서만 나옴
    """
    keep = []
    for line in text.split("\n"):
        t = line.strip()
        if re.search(r"\[\[\s*블록", t):
            keep.append(line); continue
        if re.match(r"^(\d+[.)]|[-*•]|#+|\|)", t):
            continue
        if NUM_RE.search(t):
            continue
        keep.append(line)
    return "\n".join(keep)


EVAL_RE = re.compile(r"추천(드려요|드립니다|해요|합니다|할게요|해 드려요)|분께|적합|어울|좋아요|좋습니다|좋을|좋은 선택|나아요|낫|"
                     r"촉촉|산뜻|순하|순한|순해|뛰어|만족|괜찮|안정적|강점|장점|단점|아쉬|맞을 거|맞아요|효과|훌륭|탁월|우수|"
                     r"구매해 보|사 보세요|써 보세요|고려해 보")
EXCLUDE_WORDS_RE = re.compile(r"제외|빼고|말고")


def _linking_only(text: str, user: str) -> str:
    """
    블록 밖 문장 거르기 (11-28): 블록을 잇는 말만 · 합쳐 2문장까지
      - '>'로 시작하는 줄(블록 안내를 옮겨 적은 것) 지움
      - 제품을 평가하거나 권하는 문장 지움 (카드는 "촉촉함이 덜하다"인데 마무리가 "촉촉함을 원하는 분께 추천"이라고 쓴 문제)
      - 사용자가 하지 않은 "제외 · 빼고 · 말고"가 든 문장 지움
    """
    out, budget = [], 2
    for line in text.split("\n"):
        t = line.strip()
        if re.search(r"\[\[\s*블록", t):
            out.append(line); continue
        if not t or t.startswith(">"):
            continue
        t = re.sub(r"^💡\s*", "", t)
        kept = []
        for sent in re.split(r"(?<=[.!?요다])\s+", t):
            if not sent.strip() or budget <= 0:
                continue
            if EVAL_RE.search(sent):
                continue
            if EXCLUDE_WORDS_RE.search(sent) and not EXCLUDE_WORDS_RE.search(user or ""):
                continue
            if "가격" in sent and "가격" not in (user or ""):   # 묻지 않은 범위 밖 얘기
                continue
            kept.append(sent.strip()); budget -= 1
        if kept:
            out.append(" ".join(kept))
    return "\n".join(out)


def _condition_only(text: str) -> bool:
    from graph.nodes import condition_only
    return condition_only(text)


def _non_sunscreen(text: str) -> bool:
    from graph.nodes import is_non_sunscreen_request
    return is_non_sunscreen_request(text)


def _user_now(msgs) -> str:
    return next((m.content for m in reversed(msgs) if getattr(m, "type", "") == "human"
                 and not is_system_note(m)), "")


class AssembleMiddleware(AgentMiddleware):
    """답변 조립 (코드): 자리표시 → 블록, 빠진 블록은 호출 순서대로, 되묻기는 코드 문구 그대로, 안전망"""

    def after_agent(self, state, runtime):
        if (state.get("answer_meta") or {}).get("kind") == "remember":
            return None   # 피부 정보만 기억한 턴 — 답은 before_agent가 이미 냄
        msgs = state.get("messages", [])
        last = next((m for m in reversed(msgs) if isinstance(m, AIMessage) and not m.tool_calls), None)
        if last is None:
            return None
        # 시스템 되돌림 메시지는 대화 기록에서 지움
        from langchain_core.messages import RemoveMessage
        removes = [RemoveMessage(id=m.id) for m in msgs if str(getattr(m, "id", "") or "").startswith("nudge")]
        text = last.content if isinstance(last.content, str) else str(last.content)
        turn = state.get("turn", 0)
        blocks = sorted([b for b in state.get("blocks", []) if b.get("turn") == turn], key=lambda b: b["id"])
        results = _tool_results_this_turn(state)
        calls = _tool_calls_this_turn(state)
        # 되돌린 호출(wrong_tool · duplicate)은 불린 도구로 세지 않음
        status_of = {}
        for m in _turn_messages(state):
            if getattr(m, "type", "") == "tool":
                try:
                    status_of[m.tool_call_id] = json.loads(m.content).get("status")
                except Exception:
                    pass
        calls = [c for c in calls if status_of.get(c["id"]) not in ("wrong_tool", "duplicate", "out_of_scope",
                                                                     "no_recommend", "no_product")]
        meta = {"tool_calls": [c["name"] for c in calls], "kind": "answer"}
        closing = ""

        ask = next((r for r in results if r.get("status") == "ask"), None)
        if ask:
            # 되묻기 문구는 코드가 만든 그대로. 같은 턴에 먼저 끝난 블록이 있으면 블록 뒤에 붙임
            final = "\n\n".join([b["markdown"] for b in blocks] + [ask["question"]])
            if wants_recommend(str(_user_now(msgs))) and not _non_sunscreen(str(_user_now(msgs))):
                final = f"> ℹ️ {NO_RECOMMEND_MESSAGE}\n\n" + final   # 조합 질문의 추천 부분 안내
            meta.update(kind="ask", question=ask["question"], choices=state.get("ask_choices", []),
                        blocks=[b["id"] for b in blocks])
        elif not calls and (wants_recommend(str(_user_now(msgs))) or _condition_only(str(_user_now(msgs)))) \
                and not _non_sunscreen(str(_user_now(msgs))):
            final = NO_RECOMMEND_MESSAGE + "\n\n이렇게 물어보세요:\n" + "\n".join(f"- {e}" for e in NO_RECOMMEND_EXAMPLES)
            meta.update(kind="no_recommend", suggest=NO_RECOMMEND_EXAMPLES)
        elif not calls:
            prev_text = "\n".join(b["markdown"] for b in state.get("blocks", []) if b.get("turn") == turn - 1)
            leaked = [n for n in _product_names_in(text) if n not in prev_text] or \
                     [x for x in NUM_RE.findall(text) if x.replace(" ", "") not in prev_text.replace(" ", "")]
            if OUT_MARK in text or leaked:
                final = OUT_OF_SCOPE_MESSAGE + "\n\n이렇게 물어보세요:\n" + "\n".join(f"- {e}" for e in OUT_OF_SCOPE_EXAMPLES)
                meta.update(kind="notool", suggest=OUT_OF_SCOPE_EXAMPLES, filtered=bool(leaked and OUT_MARK not in text))
            else:
                final = text   # 앞 답변 설명 등 (숫자 · 제품 이름 없음 또는 직전 블록에 있는 것만)
                meta.update(kind="notool_explain")
        else:
            used = set()

            def sub(m):
                n = int(m.group(1))
                b = next((x for x in blocks if x["id"] == n), None)
                if b is None:
                    return ""
                used.add(n)
                return "\n\n" + b["markdown"] + "\n\n"
            user_now = next((m.content for m in reversed(msgs) if getattr(m, "type", "") == "human"
                             and not is_system_note(m)), "")
            text = _linking_only(_only_sentences(text.replace(OUT_MARK, "")), str(user_now))
            body = re.sub(r"\[\[\s*블록\s*:\s*(\d+)\s*\]\]", sub, text)
            missing = [b for b in blocks if b["id"] not in used]
            if missing:
                body = (body.strip() + "\n\n" if used else "") + "\n\n".join(b["markdown"] for b in missing) + \
                       ("" if used else "\n\n" + body.strip())
            # 첫 줄: 코드 템플릿 (이해한 조건 한 문장)
            say = next((b.get("data", {}).get("say") for b in blocks if b.get("data", {}).get("say")), "")
            if wants_recommend(str(user_now)) and not _non_sunscreen(str(user_now)):   # 조합 질문의 추천 부분 → 안내 한 줄 (요약 · 비교는 처리)
                body = f"> ℹ️ {NO_RECOMMEND_MESSAGE}\n\n" + body
            final = re.sub(r"\n{3,}", "\n\n", ((say + "\n\n") if say else "") + body).strip()
            closing = _only_sentences(re.sub(r"\[\[\s*블록\s*:\s*\d+\s*\]\]", "", text)).strip()
            meta.update(blocks=[b["id"] for b in blocks])
            sugg = []
            for b in blocks:
                sugg += b.get("data", {}).get("suggest", []) or []
            meta["suggest"] = list(dict.fromkeys(sugg))[:4]
        from graph.events import emit
        # 12-01 사용자 결정: 추천 안내(코드 글)와 AI 마무리 문장을 한 말풍선에 섞지 않음 → notice로 따로 보냄
        notice = NO_RECOMMEND_MESSAGE if meta["kind"] == "answer" and wants_recommend(str(_user_now(msgs))) \
            and not _non_sunscreen(str(_user_now(msgs))) else ""
        text = NO_RECOMMEND_MESSAGE if meta["kind"] == "no_recommend" else OUT_OF_SCOPE_MESSAGE if meta["kind"] == "notool" \
            else (final if meta["kind"] == "notool_explain" else (closing if meta["kind"] == "answer" else ""))
        # ai: 이 글을 AI(에이전트 LLM)가 썼는지 — 마무리 문장 · 도구 없이 앞 답을 설명한 글. 화면이 'AI 작성' 표시를 붙임 (글이 비면 안 붙임)
        ai = meta["kind"] in ("answer", "notool_explain") and bool(text.strip())
        emit({"type": "final", "kind": {"notool_explain": "answer", "no_recommend": "notool"}.get(meta["kind"], meta["kind"]),
              "text": text, "ai": ai, "notice": notice,
              "question": meta.get("question", ""), "choices": meta.get("choices", []), "suggest": meta.get("suggest", [])})
        new = AIMessage(content=final, id=last.id)
        return {"messages": removes + [new], "answer_meta": meta}


def build_agent_graph(checkpointer=None):
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=60, max_retries=2)
    return create_agent(
        model=model,
        tools=AGENT_TOOLS,
        system_prompt=AGENT_SYSTEM,
        state_schema=AgentGraphState,
        middleware=[
            MemoryMiddleware(),
            ToolGuardMiddleware(),
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="continue"),
            ScopeGuardMiddleware(),
            AssembleMiddleware(),
        ],
        checkpointer=checkpointer,
        name="oliveyoung_agent",
    )
