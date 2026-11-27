"""
graph/routers.py

LangGraph 라우터 함수 모음 (순수 로직 — LLM 호출 없음)

라우터 목록:
    route_question_router      intake_node 이후 서브그래프 분기
    validate_router            검색 결과 충분 여부 → 다음 단계 결정
    after_ask_skin_type_router 피부타입 입력 후 원래 query_type으로 재분기
    after_ask_compare_router   비교 제품 입력 후 제품 수 확인

라우팅 전체 흐름:

    START
      │
    intake_node  (LLM — IntakeResult structured_output)
      │
    route_question_router
      ├─ needs_skin_type == True          → ask_skin
      │     └─ after_ask_skin_type_router → rec_sub / cmp_sub / ask_compare / fil_sub
      ├─ 추천 / refine                    → rec_sub
      ├─ 비교 + 제품 2개+                 → cmp_sub
      ├─ 비교 + 제품 부족                 → ask_compare
      │     └─ after_ask_compare_router  → cmp_sub (2개 모이면) / ask_compare (루프)
      └─ 필터해석 / follow_up            → fil_sub
           │
         validate_router
           ├─ 비교: product_summaries 있음  → generate  (review_insight 스킵)
           ├─ 추천/refine: docs >= 3        → review_insight → generate
           ├─ 필터해석: docs >= 3           → review_insight → generate
           ├─ follow_up: docs >= 1          → review_insight → generate
           ├─ 부족 & rewrite < 3            → rewrite → intake (재진입)
           └─ 부족 & rewrite >= 3           → fallback
"""

from graph.state import GraphState


# ── 라우터 1: route_question_router ──────────────────────────────────────────

def route_question_router(state: GraphState) -> str:
    """
    intake 이후 분기 (3단계)
    ① 추천인데 피부타입이 없고 아직 안 물음 → ask_skin_type
    ② 추천 / refine                          → rec_subgraph
    ③ 비교 · 요약(필터해석 / follow_up)        → resolve (제품 확정)
       단, 요약인데 제품 이름도 지칭도 없으면   → fil_subgraph (조건만 물은 질문)
    """
    from graph.memory import find_references
    needs_skin_type = state.get("needs_skin_type", False)
    query_type      = state.get("query_type", "필터해석")
    if needs_skin_type:
        return "ask_skin_type"
    if query_type in ("추천", "refine"):
        return "rec_subgraph"
    if query_type == "비교":
        return "resolve"
    text = ""
    for m in reversed(state.get("messages", [])):
        if getattr(m, "type", "") == "human":
            text = m.content if isinstance(m.content, str) else str(m.content)
            break
    refs = find_references(text)
    if state.get("products_mentioned") or refs["ranks"] or refs["that"]:
        return "resolve"
    return "fil_subgraph"


def after_resolve_router(state: GraphState) -> str:
    """
    제품 확정 이후
    - 지칭이 기억 범위 밖                 → stale
    - 모호한 이름 (아직 안 물음)          → ask_product (한 번)
    - 비교: 제품 2개 이상                 → cmp_subgraph
            2개 미만 · 아직 안 물음        → ask_compare (한 번)
            그래도 1개                     → summarize (그 제품 요약)
    - 요약: 제품 1개 이상                 → summarize
    - 확정된 제품 없음 (30개에 없음)       → not_found
    """
    if state.get("stale_reference"):
        return "stale"
    asked = state.get("asked") or []
    if state.get("ambiguous") and "ambiguous" not in asked:
        return "ask_product"
    goods = state.get("resolved_goods", [])
    if state.get("query_type") == "비교":
        if len(goods) >= 2:
            return "cmp_subgraph"
        if "compare_products" not in asked:
            return "ask_compare"
    if goods:
        return "summarize"
    return "not_found"


def _old_route_question_router(state: GraphState) -> str:
    """
    intake_node 이후 분기 결정

    우선순위:
    ① needs_skin_type == True           → ask_skin_type
    ② query_type == "추천" | "refine"   → rec_subgraph
    ③ query_type == "비교" + 제품 2개+  → cmp_subgraph
    ④ query_type == "비교" + 제품 부족  → ask_compare
    ⑤ 필터해석 / follow_up              → fil_subgraph
    """
    needs_skin_type = state.get("needs_skin_type", False)
    query_type      = state.get("query_type", "필터해석")
    products        = state.get("products_mentioned", [])

    if needs_skin_type:
        return "ask_skin_type"

    if query_type in ("추천", "refine"):
        return "rec_subgraph"

    if query_type == "비교":
        return "cmp_subgraph" if len(products) >= 2 else "ask_compare"

    # 필터해석 / follow_up → fil_subgraph
    return "fil_subgraph"


# ── 라우터 2: validate_router ─────────────────────────────────────────────────

def validate_router(state: GraphState) -> str:
    """
    도구 실행 후 결과 충분 여부 확인 (도구가 status로 알려줌)
    - ok             → finish (블록을 대화에 넣음)
    - 부족 & rewrite < 3  → rewrite (질문 재작성 후 intake 재진입)
    - 부족 & rewrite >= 3 → fallback
    """
    if (state.get("tool_result") or {}).get("status") == "ok":
        return "finish"
    if state.get("rewrite_count", 0) >= 3:
        return "fallback"
    return "rewrite"


# ── 라우터 3: after_ask_skin_type_router ─────────────────────────────────────

def after_ask_skin_type_router(state: GraphState) -> str:
    """피부타입 되묻기는 추천에서만 하므로 답을 받으면 추천으로"""
    return "rec_subgraph"


def _old_after_ask_skin_type_router(state: GraphState) -> str:
    """
    ask_skin_type_node 이후 원래 query_type으로 재분기

    피부타입을 받은 뒤 중단된 흐름을 이어받아
    원래 의도한 서브그래프로 재진입
    """
    query_type = state.get("query_type", "필터해석")
    products   = state.get("products_mentioned", [])

    if query_type in ("추천", "refine"):
        return "rec_subgraph"

    if query_type == "비교":
        return "cmp_subgraph" if len(products) >= 2 else "ask_compare"

    return "fil_subgraph"


# ── 라우터 4: after_ask_compare_router ───────────────────────────────────────

def after_ask_compare_router(state: GraphState) -> str:
    """
    ask_compare_product_node 이후 제품 수 확인

    2개 이상 모이면 cmp_subgraph로, 아직 부족하면 다시 ask_compare
    (interrupt 루프 — 최대 2개 제품이 모일 때까지 반복)
    """
    products = state.get("products_mentioned", [])
    return "cmp_subgraph" if len(products) >= 2 else "ask_compare"