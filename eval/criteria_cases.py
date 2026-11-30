"""
eval/criteria_cases.py
7개 밖 기준 시험 문항 실행 — LLM 비용이 듦 (충전 · 허락 뒤 실행, 11-30 기준으로는 아직 안 돌림)
  워크플로 그래프로 eval/criteria_cases.json의 8문항을 한 턴씩 두 번 돌려 확인:
    처음 보는 기준 → data.criteria_built (1번째: saved/reused/failed/unknowable, 2번째: 다시 안 만듦)
    숫자: 언급 5건 이상이면 stats에 instant · ai / 미만이면 숫자 없음 + evidence row rare
    안내(T6 · T7): notices에 '제품 정보' · criteria_built 없음 / T5: 지속력(확인해 둔 기준)
    python eval/criteria_cases.py   → stage_logs/criteria_cases_result.json
"""
import json
import sys

sys.path.insert(0, ".")
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from eval.graph_runner import run_turns  # noqa: E402
from graph.main_graph import build_graph  # noqa: E402


def one(graph, q):
    t = run_turns(graph, [q])[-1]
    tr = t["values"].get("tool_result") or {}
    d = tr.get("data", {})
    ev = d.get("evidence") or {"rows": [], "low": {"visible": [], "more": []}}
    screen = sorted(str(it["id"]) for r in ev["rows"] for it in r["visible"] + r["more"]) + \
        sorted(str(it["id"]) for it in ev["low"]["visible"] + ev["low"]["more"])
    docs = sorted(str(x.metadata["id"]) for x in (d.get("docs") or []))
    return {"query_type": t["values"].get("query_type"), "tool": d.get("tool"), "built": d.get("criteria_built"),
            "stats": [{k: m.get(k) for k in ("label", "pct", "mention", "instant", "ai", "basis")} for m in d.get("stats", [])[:3]],
            "rare_rows": [r["label"] for r in ev["rows"] if r.get("rare")], "notices": tr.get("notices", []),
            "ai_input_eq_screen": sorted(screen) == docs if d.get("evidence") else None, "answer": t["answer"][:500]}


def main():
    cases = json.load(open("eval/criteria_cases.json"))["cases"]
    graph = build_graph(MemorySaver())
    out = []
    for c in cases:
        first, second = one(graph, c["q"]), one(graph, c["q"])
        out.append({"id": c["id"], "q": c["q"], "expect": c["expect"], "first": first, "second_built": second["built"]})
        print(c["id"], c["q"], "→", [b.get("status") for b in first["built"] or []], first["notices"][:1])
    json.dump(out, open("eval/stage_logs/criteria_cases_result.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
