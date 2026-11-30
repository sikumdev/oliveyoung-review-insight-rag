"""
graph/nodes.py
메인 그래프 노드 정의
"""

from graph.josa import josa
from graph.fmt import pct
from rag.retriever import MIN_MENTION  # noqa: E402  문턱 하나 (11-30)
import json
import re
from collections import defaultdict

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.types import interrupt

from graph.state import GraphState
from graph.prompts import (
    IntakeResult,
    intake_model,
    intake_structured,
    unpack_structured,
    asked_of,
    ProductsExtractResult,
    BatchInsightResult,
    GenerateResult,
    INTAKE_SYSTEM, INTAKE_HUMAN_CONTEXT,
    GENERATE_SYSTEM, GENERATE_GUIDE, GENERATE_HUMAN,
    REVIEW_INSIGHT_SYSTEM, REVIEW_INSIGHT_HUMAN,
    SKIN_TYPE_EXTRACT_SYSTEM,
    PRODUCTS_EXTRACT_SYSTEM,
)
from graph.needs import needs_from_breakdown, refine_needs, carry_needs
from graph.needs_lexicon import NEEDS_BY_KEY
from graph.memory import recent_turns, is_reference_name, resolve_references, MEMORY_TURNS
from rag.retriever import (
    SKIN_TYPE_MAP, SKIN_TONE_MAP, AXES_TO_ASPECT, NEEDS_TO_STAT,
    normalize_skin_type, load_review_summary, load_product_stats, recent_review_note,
)

# ── LLM 싱글톤 (graph/llm.py에서 관리) ──────────────────────────────────────
from graph.llm import get_llm


# ── 노드 1: intake_node ──────────────────────────────────────────────────────

def intake_node(state: GraphState) -> dict:
    """
    질문 분류 + 피부타입/제품명/user_needs 추출
    rewritten_question은 state 필드에 저장 (messages에 넣으면 사용자 말풍선이 중복으로 보임)

    메시지 이력을 문자열 변환 없이 객체 그대로 언패킹해서 전달
    → role 구조 보존, 토큰 효율 향상
    """
    from graph.events import start, done
    sid            = start("🧭", "질문을 이해하는 중…")
    cur_text = next((m.content for m in reversed(state.get("messages", [])) if getattr(m, "type", "") == "human"), "")
    so = skin_only(str(cur_text))
    if so:   # 요청 A: 피부타입 · 피부톤만 → LLM 없이 기억 (새로 말한 값만 덮어씀)
        st, tn = so
        done(sid, "🧭", "피부 정보 기억 · " + " · ".join(x for x in (st, tn) if x))
        return {"query_type": "기억", "needs_skin_type": False,
                "skin_type": st or state.get("skin_type", ""), "skin_tone": tn or state.get("skin_tone", ""),
                "needs_carried": False, "products_mentioned": [], "turn": state.get("turn", 0) + 1,
                "last_query_type": state.get("query_type", "")}
    llm            = get_llm()
    structured_llm = intake_structured(llm)      # 12-01: 버전별 칸(asked_items / asked_terms) · 원본도 받음 · v3.1은 strict
    rec_last       = (state.get("last_results") or {}).get("recommend") or {}
    # 기억 범위(MEMORY_TURNS) 안의 추천만 문맥으로 넘김 — 오래된 결과를 LLM이 채워 넣지 않게
    fresh          = state.get("turn", 0) + 1 - rec_last.get("turn", -99) <= MEMORY_TURNS
    recommended    = rec_last.get("names", []) if fresh else []
    history        = recent_turns(state["messages"])   # 최근 MEMORY_TURNS턴 (턴 단위)

    # 컨텍스트 정보는 system 프롬프트 뒤 별도 SystemMessage로 주입
    context_msg = INTAKE_HUMAN_CONTEXT.format(
        recommended_products=", ".join(f"{i}위 {n}" for i, n in enumerate(recommended, 1)) if recommended else "없음",
        selected_products=", ".join(state.get("selected_products", [])) or "없음",
        last_query_type=state.get("last_query_type", "") or "없음",
    )


    result = structured_llm.invoke([
        SystemMessage(content=INTAKE_SYSTEM),
        SystemMessage(content=context_msg),  # 컨텍스트 주입
        *history,                            # 대화 이력 그대로 언패킹 (최근 5턴)
    ])
    result, intake_raw = unpack_structured(result)      # 12-01: 파싱 전 AI 원본 글 (실행 기록)


    # 피부타입·피부톤은 대화가 끝날 때까지 기억 (질문 유형과 무관)
    # - 이번 질문에서 새로 말했으면 덮어쓰기
    # - 말하지 않았으면 기존 값 유지 (최근 6개 메시지 밖으로 밀려도, rewrite 루프로 재진입해도 유지)
    # - 허용 목록 밖의 값(예: "전체", "모름")은 버림 → "전체"는 가중치 내부 대체값으로만 쓰임
    skin_type = _valid_skin_type(result.skin_type) or state.get("skin_type", "")
    skin_tone = result.skin_tone if result.skin_tone in SKIN_TONE_MAP else ""
    skin_tone = skin_tone or state.get("skin_tone", "")

    # 되묻기는 코드가 정함: 추천인데 피부타입이 없을 때만, 대화에서 1번 (이미 물었으면 "모름"으로 진행)
    # 비교 · 요약은 묻지 않음. 피부톤만 있어도 추천이면 피부타입을 물음
    asked = list(state.get("asked") or [])
    needs_skin_type = (
        result.query_type in ("추천", "refine")
        and not skin_type
        and "skin_type" not in asked
        and not state.get("skin_asked", False)
    )

    # 기준 7개 필드 → user_needs 목록 (다음 노드가 쓰는 형태 그대로)
    # 근거 문구가 사용자 말에 실제로 없으면 그 기준은 버림
    user_texts = [
        m.content for m in history
        if getattr(m, "type", "") == "human" and isinstance(m.content, str)
    ]
    from graph.needs import intake_inputs
    user_needs, quotes, ai_other = intake_inputs(result, user_texts)     # 12-01 v4: needs · other_needs 칸 없음 → asked_items로
    current_text = user_texts[-1] if user_texts else ""
    user_needs, quotes, other_needs = refine_needs(
        user_needs, quotes, ai_other, current_text, result.products_mentioned,
        asked_terms=asked_of(result)[0], asked_choices=asked_of(result)[1],
    )
    query_type = result.query_type
    # 질문에 브랜드 · 제품 이름이 있으면 추천보다 제품 확정이 먼저 (에이전트와 같은 규칙, 11-28)
    #   "나 달바 선크림 사려고 하는데 어떤거 사야할까?"가 앞 대화(추천 기준)에 따라 추천으로 가던 문제
    #   예외: "X 말고 · 빼고"(제외), "X와 비슷한"(비슷한 제품 추천)
    #   제품 이름이 하나뿐이고 비교하는 말(비교 · vs · ~랑)이 없는데 "비교"로 분류한 경우도 요약으로
    #   ("어떤거 사야할까?"를 비교로 분류 → 제품을 고른 뒤 "비교할 제품을 알려주세요"로 가던 문제)
    named = []
    from graph.agent_tools import names_in_text, name_first
    # "추천"이라는 말이 없는데 제품 이름이 있으면 무조건 제품 확정 ("닥터지 어때?"를 LLM이 추천으로 분류한 경우, 11-28)
    if query_type in ("추천", "refine") and (name_first(current_text) or not wants_recommend(current_text)):
        named = [h["query"] for h in names_in_text(current_text)]
        if named:
            query_type = "비교" if len(named) >= 2 else "필터해석"
            needs_skin_type = False
    elif query_type == "비교" and not re.search(r"비교|vs|VS|이랑|랑|하고|중에|중 ", current_text):
        named = [h["query"] for h in names_in_text(current_text)]
        if len(named) == 1:
            query_type = "필터해석"   # 제품 하나 + 비교하는 말 없음 → 요약 ("달바 퍼플 어떤지 알려주고, 그것 말고 …")
        else:
            named = []
    # 11-30 사용자 결정: 제품 이름 없이 줄 세우기 말('제일 · 가장 · 순위 · 평균보다' 등)이면 추천 요청 → 추천 안 함 안내
    #   (AI 분류가 요약 · 필터로 붙여도 코드가 정함. 선크림이 아닌 물건이면 범위 밖 규칙을 그대로 둠)
    if RANK_RE.search("".join(ch for ch in current_text if ch.isalnum())) and wants_recommend(current_text) \
            and not is_non_sunscreen_request(current_text) and query_type not in ("추천", "refine"):
        query_type = "추천"
    from rag.products import resolve_product as _rp
    names_ok = any(_rp(p)["status"] in ("ok", "ambiguous") for p in result.products_mentioned)
    if query_type in ("추천", "refine") and is_non_sunscreen_request(current_text) and not names_ok:
        query_type = "기타"      # 선크림이 아닌 제품 추천은 범위 밖
    # 제품도 조건(피부타입 · 피부톤 · 기준)도 없는 해석 질문("선크림 언제 발라야 해?")은 리뷰로 답할 게 없음 → 범위 밖
    if query_type in ("필터해석", "follow_up") and not names_ok and not _products_with_scan([], current_text, query_type) \
            and not (_valid_skin_type(result.skin_type) or result.skin_tone in SKIN_TONE_MAP or user_needs or other_needs) \
            and not find_references_text(current_text):
        query_type = "기타"
    if query_type == "기타":
        # 억지로 기타로 보내지 않게: 제품 이름 · 기준 7개 · 피부타입이 들어 있으면 기타가 아님 (코드 규칙)
        query_type = _not_out_of_scope(result, user_needs, current_text)
    if query_type == "기타":
        needs_state = {"needs_carried": False}   # 기억한 기준은 그대로 두고 이번 답에는 쓰지 않음
        if re.search(r"기준\s*(없이|빼고)", current_text):   # "기준 없이 다시 봐줘" → 기억한 기준을 비움
            needs_state = {"user_needs": [], "need_quotes": [], "other_needs": [], "needs_carried": False}
        needs_skin_type = False
    else:
        needs_state = carry_needs(state, current_text, user_needs, quotes, other_needs, query_type)
        if needs_skin_type is False and query_type in ("추천", "refine"):
            needs_skin_type = not skin_type and "skin_type" not in asked and not state.get("skin_asked", False)

    cond = [x for x in (skin_type, skin_tone) if x] + [NEEDS_BY_KEY[n].label for n in needs_state.get("user_needs", []) if n in NEEDS_BY_KEY] \
        + list(needs_state.get("other_needs", []))
    done(sid, "🧭", "추천 · 요약 · 비교에 해당하지 않아요" if query_type == "기타" else "조건 확인 · " + (" · ".join(cond) or "조건 없음"))
    return {
        **needs_state,
        "asked_terms":        asked_of(result)[0],                # 11-30 실행 기록용
        "asked_choices":      [list(x) for x in asked_of(result)[1]],   # 12-01 v3: 표현마다 고른 기준 (실행 기록용)
        "intake_raw":         intake_raw,                        # 12-01: 파싱 전 원본 (실행 기록용)
        "query_type":         query_type,
        "needs_skin_type":    needs_skin_type,
        "skin_type":          skin_type,
        "skin_tone":          skin_tone,
        "products_mentioned": named or _products_with_scan(
            _fix_llm_product_names([p for p in result.products_mentioned if not is_reference_name(p)], current_text),
            current_text, query_type),
        "resolved_map":       {},
        "resolve_notices":    [],
        "last_query_type":    state.get("query_type", ""),
        "turn":               state.get("turn", 0) + 1,
        "review_insights":    {},
        "rewritten_question": result.rewritten_question,
    }


def _fix_llm_product_names(names: list[str], text: str) -> list[str]:
    """
    AI가 뽑은 제품 이름이 30개 제품으로 안 정해지는데, 코드가 질문에서 찾은 제품 이름(names_in_text)을 품고 있으면
    그 코드 이름으로 바꿈 (11-30: "닥터지 커버"처럼 항목까지 붙여 와 "30개 제품에 없어요"로 끝나던 것)
    """
    from rag.products import resolve_product
    from graph.agent_tools import names_in_text
    code = [x["query"] for x in names_in_text(text)]
    out = []
    for p in names:
        if resolve_product(p)["status"] in ("ok", "ambiguous"):
            out.append(p); continue
        hit = next((c for c in code if compact_name(c) and compact_name(c) in compact_name(p)), None)
        out.append(hit or p)
    return list(dict.fromkeys(out))


def _products_with_scan(names: list[str], text: str, query_type: str) -> list[str]:
    """intake가 제품 이름을 못 뽑았을 때 질문 속 단어로 보충 (코드): '달바 어때?' → ['달바']"""
    if names or query_type not in ("비교", "필터해석", "follow_up"):
        return names
    from rag.products import resolve_product, STOPWORDS
    found = []
    for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", text or ""):
        w = re.sub(r"(이랑|랑|하고|은|는|이|가|을|를|도|요|와|과)$", "", w)
        if len(w) < 2 or w in found or w in STOPWORDS or w.startswith(("선크림", "선세럼", "수분", "톤업")):
            continue
        r = resolve_product(w)
        # 모호해도 한 브랜드 안의 후보일 때만 (예: '달바' → 핑크/퍼플/그린). '수분'처럼 여러 브랜드에 걸리는 말은 제외
        if r["status"] == "ok" or (r["status"] == "ambiguous" and len({c["name"].split()[0] for c in r["candidates"]}) == 1):
            found.append(w)
    return found


def find_references_text(text: str) -> bool:
    from graph.memory import find_references
    r = find_references(text)
    return bool(r["ranks"] or r["that"])


def compact_name(n: str) -> str:
    return "".join(ch for ch in (n or "") if ch.isalnum())


def _not_out_of_scope(result, user_needs: list[str], text: str) -> str:
    """intake가 '기타'라고 해도 제품 이름 · 기준 7개 · 피부타입이 있으면 범위 안으로 되돌림"""
    from rag.products import resolve_product
    names = [p for p in result.products_mentioned if not is_reference_name(p)]
    if any(resolve_product(n)["status"] in ("ok", "ambiguous") for n in names):
        return "필터해석"
    # 30개에 없는 제품이라도 선크림 제품 이름이면 범위 안 → "없는 제품" 안내로 (일반 지식 답 금지)
    generic = {"선크림", "선세럼", "선스틱", "썬크림", "로션", "크림", "스킨", "토너", "에센스", "파운데이션"}
    if any(compact_name(n) not in generic for n in names) and re.search(r"선크림|선세럼|선스틱|썬크림|썬스크린", text):
        return "필터해석"
    if _products_with_scan([], text, "필터해석"):
        return "필터해석"
    # 7개 밖이라도 리뷰로 판별할 수 있는 기준(눈시림 · 지속력 · 향 …)을 말했으면 범위 안 (11-28: 눈시림 · 지속력이 내려가며)
    from graph.needs_lexicon import other_category, OTHER_BY_KEY
    from graph.needs import ai_other_terms
    judgeable = [o for o in ai_other_terms(result) if other_category(o) and OTHER_BY_KEY[other_category(o)].judgeable]
    if user_needs or judgeable or _valid_skin_type(result.skin_type) or _match_skin_type(text):
        return "추천"
    return "기타"


NON_SUNSCREEN = re.compile(r"(?<!선)(세럼|로션|토너|스킨|에센스|앰플|쿠션|파운데이션|클렌저|폼클렌징|립)(?!.*선)")


def is_non_sunscreen_request(text: str) -> bool:
    """'비타민C 세럼 추천해줘'처럼 선크림이 아닌 제품을 묻는지 (선세럼 · 선크림은 제외)"""
    return bool(NON_SUNSCREEN.search(text or "")) and not re.search(r"선크림|선세럼|선스틱|썬|자외선", text or "")


OUT_OF_SCOPE_MESSAGE = "저는 올리브영 선크림 30개의 리뷰를 바탕으로 제품 평가 요약 · 비교만 도와드려요."
OUT_OF_SCOPE_EXAMPLES = ["닥터지 그린 마일드 업 선 백탁 어때?", "라운드랩 수분 선크림 어때?", "닥터지랑 구달 비교해줘"]

# 추천 기능을 뺌 (11-28 사용자 결정): 기준 점수로 줄 세우면 상위가 대부분 만점 · "비슷"이라 1등을 가릴 수 없음
#   → 추천을 묻는 말에는 검색 · 도구 · LLM 답변 없이 코드가 만든 안내 + 실제로 되는 예시(요약 · 비교)
#   추천 코드(tools.recommend · rec_subgraph_node · 측정 스크립트 · 로그)는 지우지 않고 경로만 끊음
NO_RECOMMEND_MESSAGE = "추천은 하지 않아요. 제품을 말해 주시면 리뷰 평가를 요약하거나, 두 제품을 비교해 드려요."
NO_RECOMMEND_EXAMPLES = ["닥터지 그린 마일드 업 선 어때?", "라운드랩 자작나무 수분 선크림 백탁 어때?", "닥터지랑 구달 비교해줘"]


# 줄 세우기 말 (11-30 사용자 결정): 최상급 · 순위 · 기준선과 견주어 고르는 말 — 제품 이름이 없을 때만 추천 요청으로 봄
RANK_RE = re.compile(r"제일|가장|최고|최상|1등|일등|1위|순위|랭킹|베스트|best|top|평균보다", re.I)


def wants_recommend(text: str) -> bool:
    """추천을 해 달라는 말이 들어 있는지 ("추천" · "골라 줘") — 조합 질문의 추천 부분 안내에도 씀
    11-30: 제품 이름 없이 줄 세우기 말('제일 · 가장 · 순위 · 평균보다' 등)이 있으면 추천 요청 (추천 안 함 안내로 받음)
      제품 이름이 하나라도 있으면 줄 세우기 말로는 추천으로 보지 않음 (두 제품 중 덜한 쪽 = 비교, 한 제품의 가장 좋은 점 = 요약)"""
    c = "".join(ch for ch in (text or "") if ch.isalnum())
    if "추천" in c or "골라줘" in c or "골라주" in c:
        return True
    if RANK_RE.search(c):
        from graph.agent_tools import names_in_text
        return not names_in_text(text)
    return False


def out_of_scope_node(state: GraphState) -> dict:
    """범위 밖 질문 · 인사 · 사용법 → 검색도 LLM 답변도 하지 않고 정해진 안내 문구"""
    from graph.events import emit
    md = OUT_OF_SCOPE_MESSAGE + "\n\n이렇게 물어보세요:\n" + "\n".join(f"- {e}" for e in OUT_OF_SCOPE_EXAMPLES)
    emit({"type": "final", "kind": "notool", "text": OUT_OF_SCOPE_MESSAGE, "suggest": OUT_OF_SCOPE_EXAMPLES})
    return {
        "messages": [AIMessage(content=md)],
        "tool_result": {"status": "ok", "data": {"tool": "notool", "suggest": OUT_OF_SCOPE_EXAMPLES},
                        "markdown": md, "notices": []},
    }


def condition_only(text: str) -> bool:
    """제품 이름 없이 피부타입 · 기준만 들어 있는 말 ("지성 유저들은 뭘 좋아해?", "건성한테 좋은 건 뭐야?")"""
    from graph.agent_tools import names_in_text
    from graph.needs_lexicon import find_hits, OTHER_BY_KEY
    if names_in_text(text):
        return False
    hits = [h for h in find_hits(text) if h.kind == "need" or (h.kind == "other" and OTHER_BY_KEY[h.key].judgeable)]
    return bool(hits or _match_skin_type(text))


# 요청 A (11-28): 피부타입 · 피부톤만 말한 턴 ("저 지성이에요", "나 쿨톤이야") → 기억 + 코드 문구 + 버튼, 검색 · LLM 답변 없음
REMEMBER_SUGGEST = ["닥터지 그린 마일드 업 선 어때?", "닥터지랑 구달 비교해줘", "라운드랩 자작나무 수분 선크림 보습 어때?"]
_ASK_WORDS = re.compile(r"추천|비교|어때|어떤|어떻|요약|리뷰|뭐|좋은|좋아|나아|알려|골라|있어\?|있나|\?")


def skin_only(text: str) -> tuple[str, str] | None:
    """피부타입 · 피부톤만 말했는지 → (피부타입, 피부톤) / 아니면 None.
    기준 · 제품 이름 · 요청하는 말(추천 · 비교 · 어때 · 물음표 등)이 있으면 지금처럼 처리"""
    from graph.agent_tools import names_in_text
    from graph.needs_lexicon import find_hits
    t = text or ""
    st, tn = _match_skin_type(t), _match_skin_tone(t)
    if not (st or tn):
        return None
    if _ASK_WORDS.search(t) or names_in_text(t) or find_hits(t):
        return None
    return st, tn


def remember_text(skin_type: str, skin_tone: str) -> str:
    label = " · ".join(x for x in (skin_type, skin_tone) if x)
    return f"{label} 피부로 기억할게요. 무엇을 도와드릴까요?"


def remember_node(state: GraphState) -> dict:
    """피부타입 · 피부톤만 말한 턴: state에 저장(intake가 이미 함) + 정해진 문구 + 버튼"""
    from graph.events import emit
    msg = remember_text(state.get("skin_type", ""), state.get("skin_tone", ""))
    md = msg + "\n\n이렇게 물어보세요:\n" + "\n".join(f"- {e}" for e in REMEMBER_SUGGEST)
    emit({"type": "final", "kind": "notool", "text": msg, "suggest": REMEMBER_SUGGEST})
    return {"messages": [AIMessage(content=md)],
            "tool_result": {"status": "ok", "data": {"tool": "remember", "suggest": REMEMBER_SUGGEST}, "markdown": md, "notices": []}}


def no_recommend_node(state: GraphState) -> dict:
    """추천 질문 → 검색 · 도구 · LLM 없이 정해진 안내 + 예시 버튼 (요약 · 비교)"""
    from graph.events import emit
    md = NO_RECOMMEND_MESSAGE + "\n\n이렇게 물어보세요:\n" + "\n".join(f"- {e}" for e in NO_RECOMMEND_EXAMPLES)
    emit({"type": "final", "kind": "notool", "text": NO_RECOMMEND_MESSAGE, "suggest": NO_RECOMMEND_EXAMPLES})
    return {
        "messages": [AIMessage(content=md)],
        "tool_result": {"status": "ok", "data": {"tool": "no_recommend", "suggest": NO_RECOMMEND_EXAMPLES},
                        "markdown": md, "notices": []},
    }


# ── 노드 2: ask_skin_type_node ───────────────────────────────────────────────

ASK_SKIN_PROMPT = (
    "피부타입을 알려주세요 (예: 지성, 건성, 복합성). 피부톤도 알면 같이 적어 주세요.\n"
    "모르면 '모름'이라고 해도 괜찮아요."
)
# 피부타입 · 원하는 기준 둘 다 없을 때: 묻는 김에 같이 (5단계)
ASK_SKIN_AND_NEEDS_PROMPT = (
    "피부타입과 중요하게 보는 점(보습 · 발림성 · 순함 · 산뜻함 · 백탁 · 화장 궁합 · 번들거림)을 알려주세요. "
    "피부톤도 알면 같이 적어 주세요.\n모르면 '모름'이라고 해도 괜찮아요."
)

# LLM이 돌려줄 수 있는 피부타입 (그 밖의 값, "모름" 포함은 피부타입 없음으로 처리)
_LLM_SKIN_TYPES = {"지성", "건성", "복합성", "민감성", "중성", "복합건성", "복합지성"}
_UNKNOWN_WORDS  = ("모름", "몰라", "모르겠", "모르는", "글쎄")
# 피부톤 단어를 지운 뒤 이것만 남으면 "피부톤만 답함"으로 봄
_TONE_ONLY_REST = {"", "이에요", "예요", "에요", "이요", "요", "입니다", "이고", "인데", "인데요", "이야", "임", "이"}


def _is_tone_only(text: str) -> bool:
    """'웜톤이에요'처럼 피부톤 말고는 내용이 없는 답인지"""
    if not _match_skin_tone(text):
        return False
    rest = text
    for kw in sorted(_TONE_KEYWORDS_ALL, key=len, reverse=True):
        rest = rest.replace(kw, "")
    rest = "".join(ch for ch in rest if ch.isalnum() or "가" <= ch <= "힣")
    return rest in _TONE_ONLY_REST


def _skin_type_from_answer(text: str) -> tuple[str, str]:
    """
    되묻기 답 → (피부타입, 답변에 밝힐 해석 문장)
    피부타입을 정할 수 없으면 ("", "") = "모름" — 지어내지 않음

    1. 빈 값                    → 모름 (LLM 안 씀)
    2. 피부타입 단어 있음       → 그대로 (LLM 안 씀)
    3. "모름"류 / 피부톤만 답함  → 모름 (LLM 안 씀)
    4. 그 밖(묘사형 "건조하고 잘 당겨요") → LLM이 해석. 확실하지 않으면 "모름"
       해석했으면 어떻게 해석했는지 답변에 밝힐 문장을 함께 반환
    """
    if not text:
        return "", ""
    matched = _match_skin_type(text)
    if matched:
        return matched, ""
    if any(w in text for w in _UNKNOWN_WORDS) or _is_tone_only(text):
        return "", ""

    response = get_llm().invoke([
        {"role": "system", "content": SKIN_TYPE_EXTRACT_SYSTEM},
        {"role": "human",  "content": text},
    ])
    result = response.text.strip()  # .text: content가 문자열/블록 목록 어느 쪽이어도 문자열로 (langgraph-api 0.19 서버에서 목록으로 옴)
    if result not in _LLM_SKIN_TYPES:
        return "", ""
    quoted = text if len(text) <= 30 else text[:30] + "…"
    return result, f"'{quoted}'라고 하셔서 {result} 기준으로 봤어요."


def ask_skin_type_node(state: GraphState) -> dict:
    """
    피부타입 되묻기 — 대화에서 최대 1번 (skin_asked)
    답에서 피부타입을 정하지 못하면 다시 묻지 않고 "모름"(skin_type="")으로 진행
    → 아래 단계는 전체 사용자 기준으로 답하고, 답변에 그 사실을 밝힘
    """
    with_needs = not state.get("user_needs") and not state.get("other_needs")
    prompt = ASK_SKIN_AND_NEEDS_PROMPT if with_needs else ASK_SKIN_PROMPT
    text = _answer_text(interrupt({"kind": "skin_type", "question": prompt, "choices": []}))

    skin_type, note = _skin_type_from_answer(text)
    skin_tone = _match_skin_tone(text) or state.get("skin_tone", "")
    needs_update = {}
    if with_needs and text and not any(w in text for w in _UNKNOWN_WORDS + ("상관없",)):
        needs_update = _needs_from_answer(text)

    update = {
        "skin_type":       skin_type,
        "skin_tone":       skin_tone,
        "skin_type_note":  note,
        "skin_asked":      True,
        "asked":           list(dict.fromkeys(list(state.get("asked") or []) + ["skin_type"])),
        "needs_skin_type": False,
    }
    update.update(needs_update)
    if text:  # 빈 답은 대화 기록에 빈 말풍선으로 남기지 않음
        update["messages"] = [HumanMessage(content=text)]
    return update


def _needs_from_answer(text: str) -> dict:
    """되묻기 답에서 원하는 기준: intake와 같은 필드별 판별 + 근거 문구 검사 + 표현 사전"""
    from graph.prompts import NeedsOnlyResult, NEEDS_ONLY_SYSTEM
    try:
        r: NeedsOnlyResult = get_llm().with_structured_output(NeedsOnlyResult).invoke([
            {"role": "system", "content": NEEDS_ONLY_SYSTEM},
            {"role": "human", "content": text},
        ])
        needs, quotes = needs_from_breakdown(r.needs, [text])
        other, asked = r.other_needs, r.asked_terms
    except Exception:
        needs, quotes, other, asked = [], [], [], []
    needs, quotes, other = refine_needs(needs, quotes, other, text, asked_terms=asked)
    if not needs and not other:
        return {}
    return {"user_needs": needs, "need_quotes": quotes, "other_needs": other, "needs_carried": False}


# ── 노드 3: 제품 확정 · 되묻기 (3단계) ────────────────────────────────────────

def _answer_text(value) -> str:
    """interrupt 답 → 문자열 (Studio는 문자열, 화면은 {"answer": ...}로 보낼 수 있음)"""
    if isinstance(value, dict):
        value = value.get("answer") or value.get("text") or ""
    return str(value or "").strip()


def resolve_products_node(state: GraphState) -> dict:
    """
    언급한 이름 · 지칭('그중 1위', '아까 그 제품') → 제품 코드
    - 이름이 여러 제품에 걸리면 ambiguous로 남김 (아직 안 물었으면 되묻기, 이미 물었으면 리뷰 수 최다 제품)
    - 30개에 없으면 not_found
    - 지칭이 기억 범위(최근 결과 · MEMORY_TURNS) 밖이면 stale_reference (지어내지 않고 다시 묻는다)
    """
    from rag.products import resolve_product, most_reviewed
    rmap = dict(state.get("resolved_map") or {})
    asked = list(state.get("asked") or [])
    text = _last_user_text(state)
    refs, stale = resolve_references(text, state.get("last_results") or {}, state.get("turn", 0))
    resolved = list(refs)
    ambiguous, not_found, notices = [], [], []
    names = state.get("products_mentioned", [])
    names = merge_split_names(names, text)
    if stale:   # 오래된 결과를 가리킴 → 사용자가 직접 쓴 이름만 인정 (LLM이 채운 이름은 버림)
        names = [n for n in names if compact_name(n) and compact_name(n) in compact_name(text)]
    for name in names:
        if name in rmap:
            resolved.append(rmap[name]); continue
        r = resolve_product(name)
        if r["status"] == "ok":
            resolved.append(r["goods_no"])
        elif r["status"] == "ambiguous":
            if "ambiguous" in asked:
                g = most_reviewed([c["goods_no"] for c in r["candidates"]])
                rmap[name] = g; resolved.append(g)
                notices.append(f"{josa(name, '은/는', True)} 리뷰가 가장 많은 {josa(_product_name(g), '으로/로')} 봤어요.")
            else:
                ambiguous.append(r)
        else:
            not_found.append(r)
    resolved = list(dict.fromkeys(resolved))
    return {
        "resolved_goods": resolved, "ambiguous": ambiguous, "not_found": not_found,
        "stale_reference": stale and not resolved and not ambiguous, "resolved_map": rmap,
        "resolve_notices": list(dict.fromkeys(list(state.get("resolve_notices") or []) + notices)),
    }


def merge_split_names(names: list[str], text: str) -> list[str]:
    """intake가 '달바 퍼플'을 ['달바', '퍼플']로 쪼갠 경우: 질문에 붙어 나온 두 이름을 합쳐 한 제품으로 확정되면 합침"""
    from rag.products import resolve_product
    out, i = [], 0
    ct = compact_name(text)
    while i < len(names):
        if i + 1 < len(names):
            both = f"{names[i]} {names[i + 1]}"
            if compact_name(both) in ct and resolve_product(both)["status"] == "ok":
                out.append(both); i += 2; continue
        out.append(names[i]); i += 1
    return out


def _product_name(goods_no: str) -> str:
    from graph.tools import product_meta
    return product_meta(goods_no)["name"]


def ask_product_node(state: GraphState) -> dict:
    """모호한 이름 → 후보를 보여 주고 한 번 되묻기 (비교에서 둘 다 모호하면 한 질문에 같이)"""
    from rag.products import ask_ambiguous_question, resolve_product, most_reviewed, _compact
    items = state.get("ambiguous", [])
    question = ask_ambiguous_question(items)
    choices = [c["label"] for it in items for c in it["candidates"]]
    text = _answer_text(interrupt({"kind": "ambiguous", "question": question, "choices": choices}))
    rmap = dict(state.get("resolved_map") or {})
    notices = list(state.get("resolve_notices") or [])
    ct = _compact(text)
    for it in items:
        cands = it["candidates"]
        hit = pick_candidate(text, cands)
        if hit is None and text:
            r = resolve_product(text, within=[c["goods_no"] for c in cands])
            hit = next((c for c in cands if r["status"] == "ok" and c["goods_no"] == r["goods_no"]), None)
        if hit is not None:
            rmap[it["query"]] = hit["goods_no"]
        else:
            g = most_reviewed([c["goods_no"] for c in cands])
            rmap[it["query"]] = g
            notices.append(f"{josa(it['query'], '은/는', True)} 리뷰가 가장 많은 {josa(_product_name(g), '으로/로')} 봤어요.")
    update = {
        "resolved_map": rmap, "resolve_notices": notices,
        "asked": list(dict.fromkeys(list(state.get("asked") or []) + ["ambiguous"])),
    }
    if text:
        update["messages"] = [HumanMessage(content=text)]
    return update


def pick_candidate(text: str, cands: list[dict]) -> dict | None:
    """
    되묻기 답에서 후보 하나 고르기 (코드)
    - 후보끼리 서로 다른 단어(핑크/퍼플/그린, 톤업)가 답에 있으면 그 후보
    - 다른 단어가 하나도 없는 기본 후보('자작나무 수분')는 답에 공통 단어만 있고 다른 후보의 단어가 없을 때
    """
    from rag.products import _compact
    ct = _compact(text)
    if not ct:
        return None
    toks = {c["goods_no"]: set(c["label"].split()) for c in cands}
    common = set.intersection(*toks.values()) if toks else set()
    distinct = {g: t - common for g, t in toks.items()}
    hits = [c for c in cands if any(_compact(w) in ct for w in distinct[c["goods_no"]])]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        base = [c for c in cands if not distinct[c["goods_no"]]]
        if len(base) == 1 and any(_compact(w) in ct for w in common):
            return base[0]
    return None


ASK_COMPARE_PROMPT = "어떤 제품과 비교할까요? 제품 이름을 알려주세요."


def ask_compare_product_node(state: GraphState) -> dict:
    """비교인데 제품이 2개 미만 → 한 번만 되묻기 (그래도 1개면 그 제품 요약으로)"""
    have = state.get("resolved_goods", [])
    q = (f"{josa(_product_name(have[0]), '과/와')} 비교할 제품을 알려주세요." if have else ASK_COMPARE_PROMPT)
    text = _answer_text(interrupt({"kind": "compare_products", "question": q, "choices": []}))
    names = list(state.get("products_mentioned", []))
    if text and not any(w in text for w in ("모름", "몰라", "없어", "상관없")):
        structured_llm = get_llm().with_structured_output(ProductsExtractResult)
        result: ProductsExtractResult = structured_llm.invoke([
            {"role": "system", "content": PRODUCTS_EXTRACT_SYSTEM},
            {"role": "human",  "content": text},
        ])
        names = list(dict.fromkeys(names + [p for p in result.products if not is_reference_name(p)]))[:4]
    update = {
        "products_mentioned": names,
        "asked": list(dict.fromkeys(list(state.get("asked") or []) + ["compare_products"])),
    }
    if text:
        update["messages"] = [HumanMessage(content=text)]
    return update


def not_found_node(state: GraphState) -> dict:
    """30개에 없는 제품 → LLM 일반 지식으로 답하지 않고 코드가 안내"""
    lines = []
    for r in state.get("not_found", []):
        line = f"{josa(r['query'], '은/는', True)} 수집한 올리브영 선크림 30개 제품에 없어요."
        if r.get("similar"):
            line += " 비슷한 이름: " + ", ".join(r["similar"])
        lines.append(line)
    if not lines:
        lines.append("말씀하신 제품을 찾지 못했어요. 제품 이름을 다시 알려주세요.")
    from graph.events import emit
    emit({"type": "final", "kind": "answer", "text": " ".join(lines), "suggest": []})
    return {"messages": [AIMessage(content="\n".join(f"> ℹ️ {l}" for l in lines))], "tool_result": {}}


def stale_reference_node(state: GraphState) -> dict:
    """가리킨 결과가 기억 범위 밖 → 지어내지 않고 다시 알려 달라고 함"""
    msg = ("말씀하신 제품이 최근 대화에서 찾을 수 없어요 (최근 "
           f"{MEMORY_TURNS}턴까지만 기억해요). 제품 이름을 다시 알려주세요.")
    from graph.events import emit
    emit({"type": "final", "kind": "answer", "text": msg, "suggest": []})
    return {"messages": [AIMessage(content=f"> ℹ️ {msg}")], "tool_result": {}}


# ── 노드 4~6: 도구 노드 (state에서 값을 꺼내 도구 함수를 부르고 결과를 state에 넣는 얇은 층) ──

def rec_subgraph_node(state: GraphState) -> dict:
    from graph import tools
    refine = state.get("query_type") == "refine" or wants_other_products(_last_user_text(state))
    r = tools.recommend(
        skin_type=state.get("skin_type", ""), skin_tone=state.get("skin_tone", ""),
        needs=state.get("user_needs", []), other_needs=state.get("other_needs", []),
        exclude=state.get("recommended_products", []) if refine else [],
        question=_get_last_human_message(state),
        skin_type_note=state.get("skin_type_note", ""),
        needs_carried=state.get("needs_carried", False),
    )
    return {"tool_result": r, "retrieved_docs": r["data"].get("docs", [])}


def cmp_subgraph_node(state: GraphState) -> dict:
    from graph import tools
    goods = state.get("resolved_goods", [])
    r = tools.compare(
        goods_nos=goods, needs=state.get("user_needs", []),
        other_needs=state.get("other_needs", []), skin_type=state.get("skin_type", ""),
        skin_tone=state.get("skin_tone", ""), question=_get_last_human_message(state),
        skin_type_note=state.get("skin_type_note", ""),
        extra_notices=list(state.get("resolve_notices") or []),
    )
    return {"tool_result": r, "retrieved_docs": r["data"].get("docs", [])}


def sum_node(state: GraphState) -> dict:
    """제품 평가 요약 — 확정된 제품의 리뷰만 (여러 개면 첫 제품, 그렇게 밝힘)"""
    from graph import tools
    goods = state.get("resolved_goods", [])
    extra = list(state.get("resolve_notices") or [])
    if state.get("query_type") == "비교" and len(goods) == 1:
        extra.append("비교할 제품이 하나뿐이라 그 제품 요약으로 답했어요.")
    if len(goods) > 1 and state.get("query_type") != "비교":
        extra.append(f"한 번에 한 제품씩 요약해요. 먼저 {josa(_product_name(goods[0]), '을/를')} 봤어요.")
    r = tools.summarize(
        goods_no=goods[0], skin_type=state.get("skin_type", ""), skin_tone=state.get("skin_tone", ""),
        needs=state.get("user_needs", []), other_needs=state.get("other_needs", []),
        question=_get_last_human_message(state), asked_now=not state.get("needs_carried", False),
        skin_type_note=state.get("skin_type_note", ""), extra_notices=extra,
    )
    return {"tool_result": r, "retrieved_docs": r["data"].get("docs", [])}


def fil_subgraph_node(state: GraphState) -> dict:
    """제품 없이 조건만 물은 질문 ("지성 유저들은 뭘 좋아해?") — 지금 방식 유지"""
    from graph import tools
    r = tools.overview(
        products=[], skin_type=state.get("skin_type", ""),
        skin_tone=state.get("skin_tone", ""), needs=state.get("user_needs", []),
        other_needs=state.get("other_needs", []), question=_get_last_human_message(state),
        query_type=state.get("query_type", "필터해석"),
        skin_type_note=state.get("skin_type_note", ""), needs_carried=state.get("needs_carried", False),
    )
    return {"tool_result": r, "retrieved_docs": r["data"].get("docs", [])}


OTHER_PRODUCT_WORDS = ("다른거", "다른것", "다른제품", "다른선크림", "말고", "또추천", "더추천", "다른걸")


def wants_other_products(text: str) -> bool:
    """'다른 거 추천해줘'처럼 이미 추천한 제품을 빼 달라는 말인지 (코드 규칙)"""
    c = "".join(ch for ch in (text or "") if ch.isalnum())
    return any(w in c for w in OTHER_PRODUCT_WORDS)


def _last_user_text(state: dict) -> str:
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", "") == "human":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def finish_node(state: GraphState) -> dict:
    """도구가 만든 블록 + 안내 문구를 대화에 넣음. 추천 결과는 제품 코드로 기억"""
    r = state.get("tool_result") or {}
    data = r.get("data", {})
    answer = r.get("markdown", "") or "답변할 결과를 만들지 못했어요."
    # 조합 질문에 추천이 끼어 있으면(요약 · 비교는 처리) 추천 부분만 안내
    if wants_recommend(_last_user_text(state)) and not is_non_sunscreen_request(_last_user_text(state)) \
            and NO_RECOMMEND_MESSAGE not in (r.get("notices") or []):
        r = {**r, "notices": list(r.get("notices") or []) + [NO_RECOMMEND_MESSAGE]}
    if r.get("notices"):
        answer = "\n".join(f"> ℹ️ {n}" for n in r["notices"]) + "\n\n" + answer
    if data.get("say"):
        answer = data["say"] + "\n\n" + answer     # 첫 줄: 코드 템플릿 (이해한 조건 한 문장)
    from graph.events import emit
    emit({"type": "block", "id": 1, "tool": data.get("tool"), "markdown": r.get("markdown", ""),
          "data": {k: v for k, v in data.items() if k != "docs"}, "notices": r.get("notices", [])})
    # 12-01 사용자 결정: 비교 한 줄 결론(AI)은 카드에 'AI 작성' 표시와 함께 있으므로 말풍선으로 다시 내지 않음
    emit({"type": "final", "kind": "answer", "text": data.get("closing") or "",
          "suggest": data.get("suggest", [])})
    update = {"messages": [AIMessage(content=answer)], "skin_type_note": ""}
    last = dict(state.get("last_results") or {})
    if data.get("tool") == "recommend":
        update["recommended_products"] = list(dict.fromkeys(state.get("recommended_products", []) + data["goods_nos"]))
        last["recommend"] = {
            "goods_nos": data["goods_nos"], "names": [it["name"] for it in data["items"]],
            "needs": data.get("needs", []),
        }
    elif data.get("tool") in ("compare", "summarize"):
        last[data["tool"]] = data.get("memo", {})
    for k in ("recommend", "compare", "summarize"):
        if data.get("tool") == k and k in last:
            last[k] = {**last[k], "turn": state.get("turn", 0)}
    update["last_results"] = last
    return update


# ── 노드 7: review_insight_node ──────────────────────────────────────────────

def review_insight_node(state: GraphState) -> dict:
    """
    retrieved_docs → 제품별 인사이트 추출 (배치 처리)
    with_structured_output(BatchInsightResult) 사용 — LLM 1번 호출
    """
    docs = state.get("retrieved_docs", [])
    if not docs:
        return {"review_insights": {}}

    llm        = get_llm()
    skin_type  = state.get("skin_type", "")

    # 제품별로 리뷰 묶기
    product_docs: dict[str, list] = defaultdict(list)
    for doc in docs:
        goods_no = doc.metadata.get("goods_no", "unknown")
        product_docs[goods_no].append(doc)

    # 배치 프롬프트 구성
    batch_text = ""
    for goods_no, pdocs in product_docs.items():
        reviews_text = "\n".join(
            f"- {doc.page_content[:120]}" for doc in pdocs[:4]
        )
        batch_text += f"\n[{goods_no}]\n{reviews_text}\n"

    # structured_output으로 LLM 1번 호출
    structured_llm = llm.with_structured_output(BatchInsightResult)
    result: BatchInsightResult = structured_llm.invoke([
        {"role": "system", "content": REVIEW_INSIGHT_SYSTEM},
        {"role": "human",  "content": REVIEW_INSIGHT_HUMAN.format(
            skin_type=skin_type or "미입력",
            batch_text=batch_text,
       )},
    ])

    return {
        "review_insights": {
            item.goods_no: item.model_dump(exclude={"goods_no"})
            for item in result.insights
        },
        "retrieved_docs": docs,
    }


# ── 노드 8: generate_answer_node ─────────────────────────────────────────────

def generate_answer_node(state: GraphState) -> dict:
    """그래프 노드: compose_answer 결과에 안내 문구를 붙여 대화에 넣음"""
    body, recommended = compose_answer(state)
    notices = _answer_notices(state)
    answer = body
    if notices:
        answer = "\n".join(f"> ℹ️ {n}" for n in notices) + "\n\n" + body
    merged = list(dict.fromkeys(state.get("recommended_products", []) + recommended))
    return {
        "messages":             [AIMessage(content=answer)],
        "recommended_products": merged,
        "skin_type_note":       "",  # 해석 안내는 되묻기 직후 답변에서 한 번만
    }


def compose_answer(state: dict) -> tuple[str, list[str]]:
    """
    답변 본문 생성 — with_structured_output(GenerateResult) 사용 (안내 문구는 붙이지 않음)
    반환: (마크다운 본문, LLM이 추천한 제품명 목록)
    - 비교: structured_compare_result + product_summaries (review_insight 스킵됨)
    - 추천/필터: review_insights + retrieved_docs
    """
    llm               = get_llm()
    query_type        = state.get("query_type", "일반")
    guide             = GENERATE_GUIDE.get(query_type, GENERATE_GUIDE["필터해석"])
    product_summaries = state.get("product_summaries", [])
    review_insights   = state.get("review_insights", {})
    structured_result = state.get("structured_compare_result", {})
    compare_axes      = state.get("compare_axes", [])

    if query_type == "비교" and product_summaries:
        compare_text = _format_compare_summaries(product_summaries)
        axes_info    = f"비교 기준: {', '.join(compare_axes)}\n\n" if compare_axes else ""
        if structured_result and "judgments" in structured_result:
            axis_text = _format_structured_result(structured_result["judgments"])
            docs_text = f"{axes_info}[축별 판정 결과]\n{axis_text}\n\n[제품별 상세 요약]\n{compare_text}"
        else:
            docs_text = axes_info + compare_text
    elif review_insights:
        insight_text = _format_insights(
            review_insights,
            skin_type=state.get("skin_type", ""),
            skin_tone=state.get("skin_tone", ""),
        )
        # 참고 리뷰는 insight가 있으면 생략 (토큰 절약)
        raw_text     = "" if review_insights else _format_docs(state.get("retrieved_docs", []))
        docs_text    = f"[제품별 리뷰 인사이트]\n{insight_text}\n\n[참고 리뷰]\n{raw_text}"
    else:
        docs_text = _format_docs(state.get("retrieved_docs", []))

    # skin_type / skin_tone → generate 프롬프트에 전달
    # LLM이 유저 피부 조건을 인식하고 주의 항목에서 모순 방지
    skin_type = state.get("skin_type", "") or "모름 (전체 사용자 기준)"
    skin_tone = state.get("skin_tone", "") or "미입력"

    # structured_output으로 answer + recommended 동시 추출 (원칙 ② 준수)
    result: GenerateResult = llm.with_structured_output(GenerateResult).invoke([
        {"role": "system", "content": GENERATE_SYSTEM},
        {"role": "human",  "content": GENERATE_HUMAN.format(
            query_type=query_type,
            skin_type=skin_type,
            skin_tone=skin_tone,
            guide=guide,
            question=_get_last_human_message(state),
            docs=docs_text,
       )},
    ])

    # 질문한 기준의 숫자를 먼저 보여주기 위한 우선순위
    #   비교: 질문에서 뽑은 비교 기준 / 추천·필터: 사용자가 말한 니즈
    if query_type == "비교":
        priority = [AXES_TO_ASPECT.get(ax) for ax in compare_axes]
    else:
        priority = [NEEDS_TO_STAT.get(n, "").replace("_pos", "") for n in state.get("user_needs", [])]
    priority = [a for a in dict.fromkeys(priority) if a]

    # mention 수치 + 평점을 답변에 직접 주입
    # 비교일 때는 product_summaries에서 goods_no 추출
    if query_type == "비교" and product_summaries:
        compare_insights = {}
        for s in product_summaries:
            d = s if isinstance(s, dict) else {}
            gno = d.get("goods_no", "")
            pname = d.get("product_name", "")
            if gno:
                # product_name을 함께 저장해서 답변에서 짧은 이름으로 검색 가능하게
                compare_insights[gno] = {"product_name": pname}
        answer = _inject_mention_stats(result.answer, compare_insights, priority)
        if structured_result and structured_result.get("judgments"):
            answer = _put_compare_table(answer, structured_result["judgments"], product_summaries)
    else:
        answer = _inject_mention_stats(result.answer, review_insights, priority)

    return answer, list(result.recommended)


def _answer_notices(state: GraphState) -> list[str]:
    """
    답변 맨 위에 코드가 고정으로 붙이는 안내 (LLM이 빠뜨리지 않게)
    1. 되묻기 답을 해석했으면 어떻게 해석했는지
    2. 피부타입 없이 답했으면 그 사실 (추천·필터해석·refine만 / 비교는 원래 전체 사용자 기준)
    3. 7개 밖 기준이 있으면 집계 데이터가 없다는 것
    """
    notices = []
    query_type = state.get("query_type", "")
    if state.get("skin_type_note"):
        notices.append(state["skin_type_note"])
    if not state.get("skin_type") and query_type in ("추천", "필터해석", "refine"):
        tone = state.get("skin_tone", "")
        if tone and query_type == "추천":    # recommend.py 케이스 4: 피부톤 리뷰로 제품 선정
            notices.append(f"피부타입 없이 {tone} 사용자 리뷰 기준으로 답했어요.")
        elif tone:                            # filter.py: 피부톤 리뷰 + 제품 전체 리뷰가 섞임
            notices.append(f"피부타입 없이 답했어요 ({tone} 사용자 리뷰 일부 반영).")
        else:
            notices.append("피부타입 없이 전체 사용자 기준으로 답했어요.")
    if state.get("needs_carried") and state.get("user_needs"):
        labels = ", ".join(f"'{NEEDS_BY_KEY[n].label}'" for n in state["user_needs"] if n in NEEDS_BY_KEY)
        notices.append(f"앞에서 말씀하신 {labels} 기준으로 봤어요.")
    other = [n.replace("선크림", "").strip() for n in state.get("other_needs", [])]
    other = [n for n in dict.fromkeys(other) if n]
    if other and query_type != "비교":
        quoted = ", ".join(f"'{n}'" for n in other)
        notices.append(f"{quoted} 기준은 집계 데이터가 없어 리뷰 일부로만 답했어요.")
    return notices


# ── 헬퍼 함수 ────────────────────────────────────────────────────────────────

def _get_last_human_message(state: GraphState) -> str:
    """
    검색·생성에 쓸 질문 반환
    1순위: intake/rewrite가 만든 rewritten_question
    2순위: messages의 마지막 HumanMessage
    (되묻기 답변 "건성이에요"가 마지막 메시지여도 원래 질문 기준으로 검색되도록)
    """
    if state.get("rewritten_question"):
        return state["rewritten_question"]
    for msg in reversed(state["messages"]):
        if hasattr(msg, "type") and msg.type == "human":
            return msg.content
    return ""


def _match_skin_type(text: str) -> str:
    """
    키워드 매칭으로 피부타입 추출 (LLM 없음)
    긴 단어부터 확인: "복합건성"이 안에 든 "건성"에 먼저 걸려 건성이 되는 것 방지
    반환은 정식 이름 ("복합" → "복합성", "민감" → "민감성")
    """
    for label in sorted(SKIN_TYPE_MAP, key=len, reverse=True):
        if label in text:
            return normalize_skin_type(label)
    return ""


def _valid_skin_type(value: str) -> str:
    """intake LLM이 뽑은 피부타입 검증: SKIN_TYPE_MAP에 있는 값만 (정식 이름으로), 그 밖("전체", "모름" 등)은 버림"""
    value = (value or "").strip()
    return normalize_skin_type(value) if value in SKIN_TYPE_MAP else ""


# 구어체 포함 피부톤 키워드
_TONE_KEYWORDS = {
    "여름쿨": ["여름쿨", "여쿨"],
    "봄웜":   ["봄웜"],
    "가을웜": ["가을웜", "갈웜"],
    "쿨톤":   ["쿨톤", "파란끼", "분홍빛"],
    "웜톤":   ["웜톤", "노란끼", "황톤", "노르스름"],
    "뉴트럴": ["뉴트럴"],
    "모름":   ["모름", "몰라", "모르겠"],
}
_TONE_KEYWORDS_ALL = [kw for tone, kws in _TONE_KEYWORDS.items() if tone != "모름" for kw in kws]


def _match_skin_tone(text: str) -> str:
    """키워드 매칭으로 피부톤 추출 (LLM 없음)"""
    for tone, keywords in _TONE_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                # "모름"은 빈 문자열로 처리 (피부톤 없이 진행)
                return "" if tone == "모름" else tone
    return ""


def _format_docs(docs: list) -> str:
    if not docs:
        return "관련 리뷰를 찾지 못했습니다."
    parts = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        name = m.get('goods_name') or m.get('goods_no', '')
        parts.append(
            f"[리뷰 {i}] 제품: {name} | "
            f"평점: {m.get('score', '')} | "
            f"피부타입: {m.get('skin_type', '미입력')} | "
            f"재구매: {'예' if m.get('is_repurchase') else '아니오'}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)


def _bar(score: float, length: int = 8) -> str:
    """0~1 스코어 → 텍스트 바 (예: ██████░░ 78%)"""
    filled = round(score * length)
    return "█" * filled + "░" * (length - filled) + f" {pct(score)}%"


def _clean_product_name(name: str) -> str:
    """[태그] 제거 후 핵심 제품명만 반환"""
    import re
    return re.sub(r"\[.*?\]", "", name).strip()


def _inject_mention_stats(answer: str, review_insights: dict, priority_aspects: list[str] | None = None) -> str:
    """
    LLM 답변에 mention 바 차트 + 헤더 평점/리뷰수 직접 주입

    priority_aspects: 질문한 기준(예: ["no_pilling"]). 있으면 그 기준을 먼저 보여주고,
                      남는 자리는 언급이 많은 기준으로 채운다.
                      (2026-11 수정: 이전에는 항상 '가장 많이 언급된 기준'만 보여줘서
                       "뭐가 덜 밀려?"에 산뜻함·끈적임 숫자가 붙었음)
    """
    priority_aspects = priority_aspects or []
    if not review_insights:
        return answer
    try:
        ps = load_product_stats()
        if not ps:
            return answer
        summary = load_review_summary()
        aspects_kr = {n.stat: n.label for n in __import__("graph.needs_lexicon", fromlist=["NEEDS"]).NEEDS}
        injected = set()
        for goods_no, insight_data in review_insights.items():
            if goods_no in injected:
                continue
            item = summary.get(goods_no, {})
            raw_name = item.get("goods_name", "") if isinstance(item, dict) else ""
            if not raw_name:
                continue
            clean_name = _clean_product_name(raw_name)
            # 비교 모드에서는 product_name(짧은 이름)도 활용
            product_name = insight_data.get("product_name", "") if isinstance(insight_data, dict) else ""
            # mention 바 차트 계산
            s = ps.get(goods_no, {})
            total = s.get("total_reviews", 1) or 1
            m_items = []
            for asp, kr in aspects_kr.items():
                mention = s.get(asp + "_mention", 0) or 0
                pos     = s.get(asp + "_pos")
                if mention >= MIN_MENTION and pos is not None:
                    rank = priority_aspects.index(asp) if asp in priority_aspects else len(priority_aspects)
                    m_items.append((rank, -mention / total, mention, pos, kr))
            m_items.sort()  # 질문한 기준 먼저 → 그다음 언급 비율 높은 순
            m_items = [(-neg_ratio, mention, pos, kr) for _, neg_ratio, mention, pos, kr in m_items]
            stats_block = ""
            if m_items:
                stat_lines = []
                for ratio, mention, pos, kr in m_items[:3]:
                    filled = int(pos * 8)
                    bar = "█" * filled + "░" * (8 - filled)
                    stat_lines.append(
                        "> " + bar + " **" + kr + "** " +
                        str(mention) + "건 언급 · 긍정률 " + str(pct(pos)) + "%"
                    )
                # 줄 끝 공백 2칸 = 인용 블록 안 줄바꿈 유지
                # 끝의 빈 줄 = 뒤따르는 표가 인용 블록에 흡수되지 않도록 분리
                stats_block = "  \n".join(stat_lines) + "\n\n"
            # 메타 정보
            meta = item.get("metadata", {}) if isinstance(item, dict) else {}
            rating    = meta.get("stat_rating")
            rev_count = meta.get("stat_review_count")
            suffix = ""
            if rating:
                suffix += "  ⭐" + str(rating)
            if rev_count:
                suffix += " · " + format(rev_count, ",") + "개 리뷰"
            if recent_review_note(goods_no):
                suffix += f" · ⚠️ {recent_review_note(goods_no)}"
            # ── 추천 헤더(1️⃣, 2️⃣...) 검색 ──
            found = False
            for search in [clean_name, clean_name[:12]]:
                for emoji in ["1️⃣", "2️⃣", "3️⃣", "4️⃣"]:
                    idx = answer.find(emoji)
                    while idx != -1:
                        eol = answer.find("\n", idx)
                        if eol == -1:
                            break
                        header_line = answer[idx:eol]
                        if search in header_line:
                            if suffix and str(rating or "") not in header_line:
                                answer = answer[:eol] + suffix + answer[eol:]
                                eol += len(suffix)
                            if stats_block:
                                answer = answer[:eol+1] + stats_block + answer[eol+1:]
                            found = True
                            break
                        idx = answer.find(emoji, idx + 1)
                    if found:
                        break
                if found:
                    break
            # ── 비교 모드: "이런 분께 추천해요" bullet 검색 ──
            if not found and stats_block:
                # product_name(짧은 이름) 또는 clean_name 앞부분으로 bullet 검색
                search_names = []
                if product_name:
                    search_names.append(product_name)
                search_names.append(clean_name[:6])
                for sname in search_names:
                    bullet = "- **" + sname
                    idx = answer.find(bullet)
                    if idx != -1:
                        eol = answer.find("\n", idx)
                        if eol != -1:
                            cmp_block = "\n".join(
                                "  " + line
                                for line in stats_block.strip().split("\n")[:2]
                            ) + "\n"
                            answer = answer[:eol+1] + cmp_block + answer[eol+1:]
                            found = True
                            break
            injected.add(goods_no)
    except Exception:
        pass
    return answer


COMPARE_TABLE_MARK = "[[비교표]]"


def _build_compare_table(judgments: list, product_summaries: list) -> str:
    """
    비교표를 코드가 직접 그림 (2026-11 수정)

    이전: LLM이 표 전체를 작성 → 칸은 리뷰 4개 요약("엇갈림")이고 판정은 DB 기준이라
          같은 행 안에서 내용이 어긋남, 판정 근거의 숫자도 LLM이 빼먹음
    현재: DB 기준(basis=DB 긍정률)은 칸에 '긍정률(언급 수)'을 넣고,
          DB 컬럼이 없는 기준(향 등)만 LLM 요약문을 넣음
    """
    names = [s.get("product_name", "") for s in product_summaries if isinstance(s, dict)]
    recent = [
        f"{s.get('product_name', '')}: {recent_review_note(s.get('goods_no', ''))}"
        for s in product_summaries if isinstance(s, dict) and recent_review_note(s.get("goods_no", ""))
    ]
    llm_cells = {}  # (product, axis) → 요약 analysis
    for s in product_summaries:
        if not isinstance(s, dict):
            continue
        for item in s.get("axes", []) or []:
            if isinstance(item, dict):
                llm_cells[(s.get("product_name", ""), item.get("axis", ""))] = item.get("analysis", "")

    lines = [
        "| 기준 | " + " | ".join(names) + " | 판정 |",
        "|:----:|" + "|".join([":----:"] * len(names)) + "|------|",
    ]
    for j in judgments:
        axis   = j.get("axis", "")
        values = j.get("values") or {}
        cells = []
        for n in names:
            if j.get("basis") == "DB 긍정률":
                v = values.get(n) or {}
                pos, mention = v.get("pos"), v.get("mention", 0)
                cells.append(f"{pct(pos)}% ({mention}건)" if pos is not None and mention >= MIN_MENTION else "언급 부족")
            elif j.get("basis") == "올리브영 공식":
                score = (values.get(n) or {}).get("score")
                cells.append(f"공식 {pct(score)}%" if score is not None else "점수 없음")
            else:
                text = llm_cells.get((n, axis), "")
                cells.append(text[:20] + ("…" if len(text) > 20 else ""))
        if j.get("draw"):
            verdict = "🤝 무승부"
        else:
            verdict = f"✅ {j.get('winner', '')}"
        if j.get("basis") == "리뷰 요약(LLM)":
            verdict += " (집계 데이터 없음 · 리뷰 요약 기준)"
        lines.append(f"| {axis} | " + " | ".join(cells) + f" | {verdict} |")

    basis_note = "> 숫자 = 그 기준을 언급한 리뷰 중 긍정 비율 (언급 수). 차이 5%p 미만은 무승부"
    official = [j.get("axis", "") for j in judgments if j.get("basis") == "올리브영 공식"]
    if official:
        basis_note += (
            f"\n> {', '.join(official)}: '공식 N%' = 올리브영 공식 {', '.join(official)} 점수"
            " (리뷰 설문 '아주 만족해요' 비율). 차이 5%p 미만은 무승부"
        )
    if recent:
        basis_note += "\n> ⚠️ " + " · ".join(recent)
    return "\n".join(lines) + "\n\n" + basis_note


def _put_compare_table(answer: str, judgments: list, product_summaries: list) -> str:
    """[[비교표]] 자리에 코드가 만든 표를 넣음. LLM이 표를 직접 썼으면 그 표를 교체"""
    table = _build_compare_table(judgments, product_summaries)
    if COMPARE_TABLE_MARK in answer:
        return answer.replace(COMPARE_TABLE_MARK, table, 1)

    lines = answer.split("\n")
    start = next((i for i, l in enumerate(lines) if l.lstrip().startswith("|")), None)
    if start is not None:
        end = start
        while end < len(lines) and lines[end].lstrip().startswith("|"):
            end += 1
        return "\n".join(lines[:start] + [table] + lines[end:])

    # 표도 자리표시도 없으면 첫 제목 바로 아래에
    head = next((i for i, l in enumerate(lines) if l.startswith("#")), -1)
    return "\n".join(lines[: head + 1] + ["", table, ""] + lines[head + 1:])


def _is_contradictory(text: str, skin_type: str, skin_tone: str) -> bool:
    """
    failure_points 항목이 유저 조건과 모순되는지 확인

    1. 유저 피부타입 직접 매칭
       예) 유저=지성, text="지성 피부에는 유분감" → True

    2. 다른 피부타입 언급도 제거
       예) 유저=민감성, text="지성 피부에서 번들거림" → True
       (민감성 피부 추천인데 지성 피부 관련 주의는 의미없음)

    3. 유저 피부톤 직접 매칭
       예) 유저=여쿨, text="쿨톤에 어울리지 않을 수 있음" → True
    """
    ALL_SKIN_TYPES = ["지성", "건성", "복합성", "민감성", "중성", "복합건성", "복합지성", "수부지"]

    # 유저 피부타입 직접 매칭
    if skin_type and skin_type in text:
        return True

    # 유저 피부타입이 있으면 다른 피부타입 언급도 제거
    if skin_type:
        for other in ALL_SKIN_TYPES:
            if other != skin_type and other in text:
                return True

    # 유저 피부톤 직접 매칭 (동의어 포함)
    SKIN_TONE_SYNONYMS = {
        "쿨톤":   ["쿨톤"],
        "웜톤":   ["웜톤"],
        "여름쿨": ["여름쿨", "여쿨", "쿨톤"],
        "봄웜":   ["봄웜", "웜톤"],
        "가을웜": ["가을웜", "갈웜", "웜톤"],
        "뉴트럴": ["뉴트럴"],
    }
    if skin_tone:
        for kw in SKIN_TONE_SYNONYMS.get(skin_tone, [skin_tone]):
            if kw in text:
                return True

    return False


def _format_insights(insights: dict, skin_type: str = "", skin_tone: str = "") -> str:
    if not insights:
        return ""
    summary = load_review_summary()  # {goods_no: {goods_name, metadata}}
    lines = []
    for goods_no, data in insights.items():
        item   = summary.get(goods_no, {})
        # summary에 goods_name이 없으면 goods_no 그대로 사용
        if isinstance(item, dict) and "metadata" in item:
            meta = item["metadata"]
            raw_name = item.get("goods_name", goods_no)
        else:
            # load_review_summary가 metadata dict만 반환하는 경우 대비
            meta = item
            raw_name = goods_no

        name      = _clean_product_name(raw_name)
        rating    = meta.get("stat_rating")
        rev_count = meta.get("stat_review_count")
        spread    = meta.get("spreadability_score")
        mild      = meta.get("mildness_score")

        # 헤더: 제품명 + 평점 + 리뷰수
        header = f"**{name}**"
        if rating:
            header += f"  ⭐ {rating}"
        if rev_count:
            header += f" · 리뷰 {rev_count:,}개"
        if recent_review_note(goods_no):
            header += f" · {recent_review_note(goods_no)}"
        lines.append(header)

        # 발림성 / 순함 바 차트 — 리뷰 집계가 아닌 올리브영 공식 통계라 출처를 밝힘
        if spread is not None:
            lines.append(f"  올리브영 공식 발림성 {_bar(spread)}")
        if mild is not None:
            lines.append(f"  올리브영 공식 순함   {_bar(mild)}")

        # mention 수치 — RAG Grounding 근거 표시
        # product_stats에서 가장 많이 언급된 aspect top2 표시
        try:
            _ps = load_product_stats()
            if _ps:
                _s  = _ps.get(goods_no, {})
                _total = _s.get("total_reviews", 1) or 1
                _aspects_kr = {n.stat: n.label for n in __import__("graph.needs_lexicon", fromlist=["NEEDS"]).NEEDS}
                _mention_items = []
                for asp, kr in _aspects_kr.items():
                    mention = _s.get(f"{asp}_mention", 0) or 0
                    pos     = _s.get(f"{asp}_pos")
                    if mention >= MIN_MENTION and pos is not None:
                        ratio = mention / _total
                        _mention_items.append((ratio, mention, pos, kr))
                _mention_items.sort(reverse=True)
                if _mention_items:
                    top2 = _mention_items[:2]
                    stats_str = "  📊 " + " · ".join(
                        f"{kr} 언급 {mention}건({ratio:.0%}) 긍정률 {pos:.0%}"
                        for ratio, mention, pos, kr in top2
                    )
                    lines.append(stats_str)
        except Exception:
            pass

        # 인사이트
        if data.get("positive_keywords"):
            lines.append(f"  👍 {', '.join(data['positive_keywords'])}")
        if data.get("negative_keywords"):
            lines.append(f"  👎 {', '.join(data['negative_keywords'])}")
        if data.get("failure_points"):
            # 유저 피부타입/피부톤과 모순되는 항목 코드 레벨에서 필터링
            filtered_fp = [
                fp for fp in data["failure_points"]
                if not _is_contradictory(fp, skin_type, skin_tone)
            ]
            if filtered_fp:
                lines.append(f"  ⚠️  {', '.join(filtered_fp)}")
        if data.get("overall_sentiment"):
            lines.append(f"  전반적 반응: {data['overall_sentiment']}")
        lines.append("")  # 제품 간 빈 줄
    return "\n".join(lines)


def _format_compare_summaries(summaries: list) -> str:
    parts = []
    for s in summaries:
        try:
            data  = json.loads(s) if isinstance(s, str) else s
            name  = data.get("product_name", "")
            axes  = data.get("axes", [])   # list[{axis, analysis}]
            best  = data.get("best_for", "")
            avoid = data.get("avoid_if", "")
            fmt_lines = [f"[{name}]"]
            for item in axes:
                if isinstance(item, dict):
                    fmt_lines.append(f"  {item.get('axis', '')}: {item.get('analysis', '')}")
            lines = fmt_lines
            if best:
                lines.append(f"  추천 대상: {best}")
            if avoid:
                lines.append(f"  주의 대상: {avoid}")
            parts.append("\n".join(fmt_lines))
        except Exception:
            parts.append(str(s))
    return "\n\n".join(parts)


def _format_structured_result(judgments: list) -> str:
    """judgments: list[{axis, winner, draw, reason}]"""
    result_lines = []
    for j in judgments:
        axis = j.get("axis", "")
        if j.get("draw"):
            result_lines.append(f"  {axis}: 무승부 — {j.get('reason', '')}")
        else:
            result_lines.append(f"  {axis}: {j.get('winner', '')} 우세 — {j.get('reason', '')}")
    return "\n".join(result_lines)