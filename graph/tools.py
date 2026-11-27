"""
graph/tools.py
추천 · 비교 · 제품 평가 요약 — GraphState에 의존하지 않는 "도구" 함수

워크플로(그래프 노드)와 에이전트(7단계)가 같은 함수를 부른다.
모두 같은 모양을 돌려준다:
    {
      "status":   "ok" | "insufficient" | ...,
      "data":     구조화된 결과 (순위 · 판정 · 숫자 — 화면 카드와 검사에 씀),
      "markdown": 코드가 조립한 답변 블록 (Studio · eval용),
      "notices":  [답변 맨 위에 붙일 안내 문구],
    }

1단계: 구조만 분리 (동작은 그대로). 내용은 2~4단계에서 고친다.
"""

from langchain_core.messages import HumanMessage


def _pseudo_state(question: str, **kw) -> dict:
    """기존 내부 함수(state dict를 받는)를 그대로 쓰기 위한 임시 state"""
    st = {"messages": [HumanMessage(content=question)], "rewritten_question": question}
    st.update({k: v for k, v in kw.items() if v is not None})
    return st


def _finish(st: dict, docs_key: str = "retrieved_docs") -> dict:
    from graph.nodes import compose_answer, review_insight_node, _answer_notices
    if st.get("query_type") != "비교":
        st.update(review_insight_node(st))
    body, recommended = compose_answer(st)
    return {
        "status": "ok",
        "data": {
            "docs": st.get(docs_key, []),
            "recommended_names": recommended,
            "compare": st.get("structured_compare_result", {}),
            "product_summaries": st.get("product_summaries", []),
            "compare_axes": st.get("compare_axes", []),
        },
        "markdown": body,
        "notices": _answer_notices(st),
    }


def recommend(
    skin_type: str = "",
    skin_tone: str = "",
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    exclude: list[str] | None = None,
    question: str = "",
    query_type: str = "추천",
    skin_type_note: str = "",
    needs_carried: bool = False,
) -> dict:
    from graph.subgraphs.recommend import run_recommend_subgraph
    st = _pseudo_state(
        question, skin_type=skin_type, skin_tone=skin_tone, user_needs=needs or [],
        other_needs=other_needs or [], recommended_products=exclude or [], query_type=query_type,
        skin_type_note=skin_type_note, needs_carried=needs_carried,
    )
    st.update(run_recommend_subgraph(st))
    if len(st.get("retrieved_docs", [])) < 3:
        return {"status": "insufficient", "data": {"docs": st.get("retrieved_docs", [])}, "markdown": "", "notices": []}
    return _finish(st)


def compare(
    products: list[str],
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    skin_type: str = "",
    skin_tone: str = "",
    question: str = "",
    skin_type_note: str = "",
) -> dict:
    from graph.subgraphs.compare import run_compare_subgraph
    st = _pseudo_state(
        question, products_mentioned=products, user_needs=needs or [], other_needs=other_needs or [],
        skin_type=skin_type, skin_tone=skin_tone, query_type="비교", skin_type_note=skin_type_note,
    )
    st.update(run_compare_subgraph(st))
    if not st.get("product_summaries"):
        return {"status": "insufficient", "data": {}, "markdown": "", "notices": []}
    return _finish(st)


def summarize(
    products: list[str],
    skin_type: str = "",
    skin_tone: str = "",
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    question: str = "",
    query_type: str = "필터해석",
    previous: list[str] | None = None,
    skin_type_note: str = "",
    needs_carried: bool = False,
) -> dict:
    from graph.subgraphs.filter import run_filter_subgraph
    st = _pseudo_state(
        question, products_mentioned=products, skin_type=skin_type, skin_tone=skin_tone,
        user_needs=needs or [], other_needs=other_needs or [], query_type=query_type,
        recommended_products=previous or [], skin_type_note=skin_type_note, needs_carried=needs_carried,
    )
    st.update(run_filter_subgraph(st))
    need = 1 if query_type == "follow_up" else 3
    if len(st.get("retrieved_docs", [])) < need:
        return {"status": "insufficient", "data": {"docs": st.get("retrieved_docs", [])}, "markdown": "", "notices": []}
    return _finish(st)
