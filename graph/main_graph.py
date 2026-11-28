"""
graph/main_graph.py

올리브영 선크림 RAG 챗봇 메인 그래프
라우터 로직은 graph/routers.py에서 관리
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import GraphState
from graph.routers import (
    route_question_router,
    after_ask_skin_type_router,
    after_resolve_router,
)
from graph.nodes import (
    intake_node,
    ask_skin_type_node,
    resolve_products_node,
    ask_product_node,
    ask_compare_product_node,
    not_found_node,
    stale_reference_node,
    rec_subgraph_node,
    cmp_subgraph_node,
    sum_node,
    fil_subgraph_node,
    finish_node,
    out_of_scope_node,
    no_recommend_node,
    remember_node,
)


# ── 그래프 빌드 ───────────────────────────────────────────────────────────────

def build_graph(checkpointer=None):
    builder = StateGraph(GraphState)

    builder.add_node("intake",      intake_node)
    builder.add_node("ask_skin",    ask_skin_type_node)
    builder.add_node("resolve",     resolve_products_node)
    builder.add_node("ask_product", ask_product_node)
    builder.add_node("ask_compare", ask_compare_product_node)
    builder.add_node("not_found",   not_found_node)
    builder.add_node("stale",       stale_reference_node)
    builder.add_node("rec_sub",     rec_subgraph_node)
    builder.add_node("cmp_sub",     cmp_subgraph_node)
    builder.add_node("sum_sub",     sum_node)
    builder.add_node("fil_sub",     fil_subgraph_node)
    builder.add_node("finish",      finish_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("no_recommend", no_recommend_node)
    builder.add_node("remember",     remember_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_question_router, {
        "ask_skin_type": "ask_skin",
        "rec_subgraph":  "rec_sub",
        "resolve":       "resolve",
        # 제품 없이 조건만 물은 질문("지성 유저들은 뭘 좋아해?")도 추천과 같은 안내로 (11-28 사용자 결정)
        #   fil_sub(overview)는 답에 제품 이름이 나와 추천과 같은 일이라 경로만 끊음 (노드 · 함수는 남김)
        "fil_subgraph":  "no_recommend",
        "out_of_scope":  "out_of_scope",
        "no_recommend":  "no_recommend",
        "remember":      "remember",
    })
    builder.add_conditional_edges("ask_skin", after_ask_skin_type_router, {"rec_subgraph": "rec_sub"})
    builder.add_conditional_edges("resolve", after_resolve_router, {
        "stale":        "stale",
        "ask_product":  "ask_product",
        "ask_compare":  "ask_compare",
        "cmp_subgraph": "cmp_sub",
        "summarize":    "sum_sub",
        "not_found":    "not_found",
    })
    builder.add_edge("ask_product", "resolve")
    builder.add_edge("ask_compare", "resolve")

    # "근거 충분?"(리뷰 개수) 확인과 질문 재작성 루프 · fallback(LLM 일반 지식 답변)은 없앰 (5단계)
    # 충분 여부는 도구 안에서: 추천 = 5개 골랐으면 통과(언급 적은 제품은 "언급 적음" 표시),
    # 비교 = 제품 2개 이상 확정(아니면 되묻기), 요약 = 조건을 다 넓혀도 3건 미만이면 그렇게 밝히고 답
    for sub_node in ("rec_sub", "cmp_sub", "sum_sub", "fil_sub"):
        builder.add_edge(sub_node, "finish")

    builder.add_edge("finish",    END)
    builder.add_edge("out_of_scope", END)
    builder.add_edge("no_recommend", END)
    builder.add_edge("remember",     END)
    builder.add_edge("not_found", END)
    builder.add_edge("stale",     END)

    return builder.compile(checkpointer=checkpointer)


# ── 싱글톤 그래프 인스턴스 ────────────────────────────────────────────────────

_graph = None


def get_graph(use_memory: bool = True):
    """
    싱글톤 그래프 반환
    use_memory=True  → MemorySaver 체크포인터 (로컬/테스트용)
    use_memory=False → 체크포인터 없음 (langgraph dev 자동 주입 환경)
    """
    global _graph
    if _graph is None:
        checkpointer = MemorySaver() if use_memory else None
        _graph = build_graph(checkpointer=checkpointer)
    return _graph