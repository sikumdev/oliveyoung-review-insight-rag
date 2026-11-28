"""
eval/agent_turn_check.py
에이전트 2턴 · 4턴 문제 (가)(나) 확인 (11-28)
마지막 턴에 불린 도구 · 넘긴 값 · 화면 이벤트(진행 상태 · 블록 · 마무리)와 최종 답변을 기록
    에이전트 3번 · 워크플로 1번
결과: eval/stage_logs/agent_turn_check.json
"""
import json
import sys
import uuid
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

CASES = {
    "가": ["나 민감성인데 촉촉한 선크림 추천해줘", "나 달바 선크림 사려고 하는데 어떤거 사야할까?"],
    "나": ["나 지성인데 지속력 높은 선크림 추천해줘", "나 민감성인데 촉촉한 선크림 추천해줘", "1위랑 2위 비교해줘",
           "나 달바 선크림 사려고 하는데 어떤거 사야할까?"],
    "달바 어때": ["달바 어때?"],
    "달바 뭐가 좋아": ["달바 선크림 뭐가 좋아?"],
    "라운드랩 추천": ["라운드랩 선크림 추천해줘"],
}


def run(graph, turns, kind):
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    last = {}
    for i, text in enumerate(turns):
        events, n_before = [], len(graph.get_state(cfg).values.get("messages", []))
        snap = graph.get_state(cfg)
        waiting = bool(snap.next) and any(t.interrupts for t in snap.tasks)
        inp = Command(resume=text) if waiting else {"messages": [HumanMessage(content=text)]}
        for mode, chunk in graph.stream(inp, cfg, stream_mode=["custom", "values"]):
            if mode == "custom":
                events.append(chunk)
        v = graph.get_state(cfg).values
        snap = graph.get_state(cfg)
        ask = ""
        for t in snap.tasks:
            for it in t.interrupts:
                ask = it.value.get("question", "") if isinstance(it.value, dict) else str(it.value)
        new = v.get("messages", [])[n_before:]
        calls = [{"name": c["name"], "args": c.get("args", {})} for m in new if getattr(m, "type", "") == "ai"
                 for c in (getattr(m, "tool_calls", None) or [])]
        results = []
        for m in new:
            if getattr(m, "type", "") == "tool":
                try:
                    r = json.loads(m.content)
                except Exception:
                    r = {"raw": str(m.content)[:200]}
                results.append({k: r.get(k) for k in ("status", "tool", "question", "지시", "rejected", "product", "products") if k in r})
        ai = [m for m in v.get("messages", []) if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None)]
        last = {
            "turn": i + 1, "user": text, "tool_calls": calls, "tool_results": results,
            "status": [e.get("text") for e in events if e.get("type") == "status" and e.get("state") == "done"],
            "blocks": [{"tool": e.get("tool"), "name": (e.get("data") or {}).get("name") or
                        [p.get("name") for p in (e.get("data") or {}).get("items", (e.get("data") or {}).get("products", []))],
                        "notices": e.get("notices")} for e in events if e.get("type") == "block"],
            "final": next(({k: e.get(k) for k in ("kind", "text", "question", "choices", "suggest")}
                           for e in events if e.get("type") == "final"), None),
            "ask": ask,
            "answer_head": (ai[-1].content[:400] if ai else ""),
        }
    return last


if __name__ == "__main__":
    from graph.agent_graph import build_agent_graph
    from graph.main_graph import build_graph
    out = {}
    for name, turns in CASES.items():
        out[name] = {"agent": [], "workflow": None}
        for k in range(3):
            r = run(build_agent_graph(MemorySaver()), turns, "agent")
            out[name]["agent"].append(r)
            print(f"[{name}] agent#{k + 1}: {[c['name'] + json.dumps(c['args'], ensure_ascii=False) for c in r['tool_calls']]}"
                  f" | final={r['final'] and (r['final'].get('question') or r['final'].get('text'))}", flush=True)
        r = run(build_graph(MemorySaver()), turns, "workflow")
        out[name]["workflow"] = r
        print(f"[{name}] workflow: ask={r['ask']} | blocks={r['blocks']} | head={r['answer_head'][:120]!r}", flush=True)
    json.dump(out, open("eval/stage_logs/agent_turn_check.json", "w"), ensure_ascii=False, indent=1, default=str)
