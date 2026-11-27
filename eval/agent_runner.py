"""
eval/agent_runner.py
intake 전용 eval을 에이전트 경로로 돌리기 (7단계 확인)
→ 에이전트가 도구 인자로 넘긴 조건이 쓰기 전 검사를 거쳐 state에 최종 저장된 값을 v1 추출 결과와 같은 방식으로 채점
"""

import uuid

from langchain_core.messages import HumanMessage

_GRAPH = None
TOOL_TYPE = {"recommend_sunscreen": "추천", "compare_products": "비교", "summarize_product": "필터해석"}


def _graph():
    global _GRAPH
    if _GRAPH is None:
        from langgraph.checkpoint.memory import MemorySaver
        from graph.agent_graph import build_agent_graph
        _GRAPH = build_agent_graph(MemorySaver())
    return _GRAPH


def run_agent_intake(case: dict) -> dict:
    g = _graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    for turn in case["turns"]:
        g.invoke({"messages": [HumanMessage(content=turn)]}, cfg)
    v = g.get_state(cfg).values
    meta = v.get("answer_meta") or {}
    calls = meta.get("tool_calls") or []
    qtype = "기타" if meta.get("kind") == "notool" else (TOOL_TYPE.get(calls[0], "") if calls else "")
    return {
        "user": v.get("user_needs", []),
        "other": v.get("other_needs", []),
        "type": qtype,
        "carried": v.get("needs_carried", False),
        "tools": calls,
    }
