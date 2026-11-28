"""
eval/quote_check.py
추천 인용 확인 (11-28): 기준 8개마다 "지성인데 {기준} 좋은 거 추천해줘" → 5개 제품의 인용 · 한 줄 · 장점 출력
인용이 그 기준을 말하는지는 코딩 세션이 읽고 판단 (stage_logs/quote_check.md)
"""
import json
import sys
sys.path.insert(0, ".")
from eval.graph_runner import run_turns, warm_up  # noqa: E402
from graph.main_graph import build_graph  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from graph.needs_lexicon import NEEDS  # noqa: E402

warm_up()
g = build_graph(MemorySaver())
out = []
for n in NEEDS:
    q = f"지성인데 {n.label} 좋은 거 추천해줘"
    r = run_turns(g, [q])[0]
    v = r["values"]
    data = (v.get("tool_result") or {}).get("data", {})
    items = data.get("items", [])
    out.append({"need": n.key, "question": q, "user_needs": v.get("user_needs"),
                "items": [{"name": it["name"], "quote": it["quote"], "quote_rejected": it.get("quote_rejected"), "quote_raw": it.get("quote_raw", ""),
                           "one_line": it["one_line"], "pros": it["pros"]} for it in items]})
    print(f"\n## {q}  → needs={v.get('user_needs')}")
    for it in items:
        print(f"- {it['name']}\n    인용: {it['quote'] or '(없음)'}{(' [검사 탈락: ' + it.get('quote_raw', '') + ']') if it.get('quote_rejected') else ''}"
              f"\n    한 줄: {it['one_line']}\n    장점: {it['pros']}")
json.dump(out, open("eval/stage_logs/quote_check.json", "w"), ensure_ascii=False, indent=1)
