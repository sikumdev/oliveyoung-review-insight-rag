"""
eval/tier3_cases.py
3층(검색 요약) 시험 문항 실행 — LLM · 임베딩 비용이 듦 (충전 뒤 실행, 11-30 기준으로는 아직 안 돌림)
  워크플로 그래프로 eval/tier3_cases.json의 8문항을 한 턴씩 돌려 확인:
    3층: data.tier3에 layer '3층' · 3층 칸에 % 없음 · 인용이 원문에 있음 · 칭찬/불만 양쪽(있으면) · AI 입력 = 화면
    2층(T5): data.instant에 지속력 / 안내(T6 · T7): notices에 '제품 정보' / 거의 없음(T8): rare
    python eval/tier3_cases.py   → stage_logs/tier3_cases_result.json
"""
import json
import sys

sys.path.insert(0, ".")
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from eval.graph_runner import run_turns  # noqa: E402
from graph.main_graph import build_graph  # noqa: E402
from graph.needs import compact  # noqa: E402


def main():
    cases = json.load(open("eval/tier3_cases.json"))["cases"]
    graph = build_graph(MemorySaver())
    out = []
    for c in cases:
        t = run_turns(graph, [c["q"]])[-1]
        tr = t["values"].get("tool_result") or {}
        d, notices, md = tr.get("data", {}), tr.get("notices", []), tr.get("markdown", "")
        t3 = d.get("tier3") or []
        rows = [r for r in (d.get("evidence") or {}).get("rows", []) if r.get("kind") == "search"]
        docs = {str(x.metadata["id"]): x.page_content for x in (d.get("docs") or [])}
        items = [it for r in rows for it in r["visible"] + r["more"]]
        quotes_ok = all(not it["quote"] or compact(it["quote"].strip("…")) in compact(docs.get(it["id"], "")) for it in items)
        sides = sorted({str(it["sentiment"]) for r in rows for it in r["visible"]})
        sec = [x for x in md.splitlines() if "집계하지 않은 기준" in x]
        res = {"id": c["id"], "q": c["q"], "expect": c["expect"], "query_type": t["values"].get("query_type"),
               "tool": d.get("tool"), "tier3": t3, "instant": list((d.get("instant") or {}).values()),
               "notices": notices, "visible_sides": sides, "quotes_in_source": quotes_ok, "tier3_lines": sec,
               "no_percent_in_tier3": all("%" not in x for x in sec), "ai_input_eq_screen": None, "answer": t["answer"][:600]}
        ev = d.get("evidence")
        if ev:
            screen = sorted(it["id"] for r in ev["rows"] for it in r["visible"] + r["more"]) + \
                sorted(it["id"] for it in ev["low"]["visible"] + ev["low"]["more"])
            res["ai_input_eq_screen"] = sorted(screen) == sorted(docs)
        out.append(res)
        print(c["id"], c["q"], "→", res["tool"], [x.get("layer") for x in t3], notices[:1])
    json.dump(out, open("eval/stage_logs/tier3_cases_result.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
