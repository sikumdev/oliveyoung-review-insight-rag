"""
eval/agent_criterion_check.py
에이전트가 처음 보는 기준에서 build_criterion을 부르는지 (11-30, 돈 듦 — 허락받고 실행)
  질문마다: 도구 호출 순서 · 도구 결과 status · 만든 기준(criteria_built 대신 build_criterion 결과) · 답 앞부분
    python eval/cost_meter.py agent_crit -- eval/agent_criterion_check.py   → stage_logs/agent_criterion_check.json
"""
import json
import sys

sys.path.insert(0, ".")
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from eval.graph_runner import run_turns  # noqa: E402
from graph.agent_graph import build_agent_graph  # noqa: E402

QUESTIONS = ["체이싱래빗 커버력 어때?", "유이크 다크닝 있어?", "넘버즈인 3번이랑 체이싱래빗 커버력 비교해줘"]


def main():
    g = build_agent_graph(MemorySaver())
    out = []
    from graph import criteria_builder as B
    for q in QUESTIONS:
        n0 = len(B.BUILD_LOG)
        t = run_turns(g, [q])[-1]
        msgs = t["values"].get("messages", [])
        start = max(i for i, m in enumerate(msgs) if getattr(m, "type", "") == "human")
        calls, statuses = [], []
        for m in msgs[start:]:
            for c in getattr(m, "tool_calls", None) or []:
                calls.append({"name": c["name"], "args": c.get("args")})
            if getattr(m, "type", "") == "tool":
                try:
                    statuses.append(json.loads(m.content))
                except Exception:
                    statuses.append({"raw": str(m.content)[:200]})
        blocks = [b for b in t["values"].get("blocks", []) if b.get("turn") == t["values"].get("turn")]
        stats = [{k: s.get(k) for k in ("label", "pct", "mention", "ai", "basis")} for b in blocks
                 for s in (b.get("data", {}).get("stats") or [])[:2]]
        rows = [{k: r.get(k) for k in ("axis", "verdict", "basis", "cells", "reason")} for b in blocks for r in b.get("data", {}).get("rows", [])]
        out.append({"q": q, "build_history": B.build_log_since(n0), "calls": calls, "statuses": statuses, "stats": stats, "rows": rows,
                    "notices": [n for b in blocks for n in b.get("notices", [])], "answer": t["answer"][:600]})
        print("##", q, "→", [c["name"] for c in calls], [s.get("status") for s in statuses], flush=True)
    json.dump(out, open("eval/stage_logs/agent_criterion_check.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
