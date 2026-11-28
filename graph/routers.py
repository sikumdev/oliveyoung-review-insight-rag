"""
graph/routers.py

LangGraph 라우터 함수 모음 (순수 로직 — LLM 호출 없음)

    START → intake (LLM: 질문 유형 · 피부타입 · 제품 이름 · 원하는 기준)
      │
    route_question_router
      ├─ 기타 (범위 밖 · 인사)                → out_of_scope (정해진 안내 문구) → END
      ├─ 추천 / refine                         → no_recommend (추천은 하지 않는다는 안내, 11-28에 추천 기능을 뺌)
      ├─ 비교 · 제품 평가 요약                 → resolve (제품 확정)
      │     └─ after_resolve_router → stale / ask_product(한 번) / ask_compare(한 번) / cmp_sub / sum_sub / not_found
      └─ 제품 없이 조건만 물은 질문            → fil_sub
    rec_sub / cmp_sub / sum_sub / fil_sub → finish (블록 + 안내 문구) → END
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
    if query_type == "기억":
        return "remember"        # 요청 A: 피부타입 · 피부톤만 말한 턴
    if query_type == "기타":
        return "out_of_scope"
    if query_type in ("추천", "refine"):
        return "no_recommend"     # 추천 기능을 뺌 (11-28) — 피부타입 되묻기도 추천에만 있었으므로 함께 끊김
    if needs_skin_type:
        return "ask_skin_type"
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


# ── 라우터 3: after_ask_skin_type_router ─────────────────────────────────────

def after_ask_skin_type_router(state: GraphState) -> str:
    """피부타입 되묻기는 추천에서만 하므로 답을 받으면 추천으로"""
    return "rec_subgraph"
