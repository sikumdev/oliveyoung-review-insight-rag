"""
eval/criteria_cases.py
7개 밖 기준 시험 문항 실행 — LLM 비용이 듦 (충전 · 허락 뒤 실행, 11-30 기준으로는 아직 안 돌림)
  워크플로 그래프로 eval/criteria_cases.json의 8문항을 한 턴씩 두 번 돌려 확인:
    처음 보는 기준 → data.criteria_built (1번째: saved/reused/failed/unknowable, 2번째: 다시 안 만듦)
    숫자: 언급 5건 이상이면 stats에 instant · ai / 미만이면 숫자 없음 + evidence row rare
    안내(T6 · T7): notices에 '제품 정보' · criteria_built 없음 / T5: 지속력(확인해 둔 기준)
    python eval/criteria_cases.py [문항 파일] [결과 파일] [--once]   → 기본 stage_logs/criteria_cases_result.json
    11-30: 되묻기(ask) · 7개 · 7개 밖 기준을 기록
"""
import json
import sys

sys.path.insert(0, ".")
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from eval.graph_runner import run_turns  # noqa: E402
from graph.main_graph import build_graph  # noqa: E402


def one(graph, q):
    from graph import criteria_builder as B
    n0 = len(B.BUILD_LOG)
    t = run_turns(graph, [q])[-1]
    tr = t["values"].get("tool_result") or {}
    d = tr.get("data", {})
    ev = d.get("evidence") or {"rows": [], "low": {"visible": [], "more": []}}
    # 요약 근거 줄은 visible · more, 비교 근거 줄은 by_goods{제품: visible · more} (11-30: H7 비교에서 KeyError로 멈췄음)
    cells = [c for r in ev["rows"] for c in (r["by_goods"].values() if "by_goods" in r else [r])]
    low = ev.get("low") or {"visible": [], "more": []}
    screen = sorted(str(it["id"]) for c in cells for it in c.get("visible", []) + c.get("more", [])) + \
        sorted(str(it["id"]) for it in low["visible"] + low["more"])
    docs = sorted(str(x.metadata["id"]) for x in (d.get("docs") or []))
    return {"query_type": t["values"].get("query_type"), "ask": t.get("ask") or "", "tool": d.get("tool"), "built": d.get("criteria_built"),
            "other_needs": t["values"].get("other_needs"), "user_needs": t["values"].get("user_needs"),
            "stats": [{k: m.get(k) for k in ("label", "pct", "mention", "instant", "ai", "basis")} for m in d.get("stats", [])[:3]],
            "rare_rows": [r.get("label") or r.get("axis") for r in ev["rows"] if r.get("rare")], "notices": tr.get("notices", []),
            "ai_input_eq_screen": sorted(screen) == docs if d.get("evidence") else None, "answer": t["answer"][:500],
            "build_history": B.build_log_since(n0)}   # 11-30: 기준 만들기 이력 (고치기마다 준 리뷰 문장 · 단어 · 건수 · 버린 이유 · prompt_ref)


def main():
    # 문항 파일 · 결과 파일 이름을 인자로 (held-out: eval/heldout_cases.json → stage_logs/heldout_result.json)
    src = sys.argv[1] if len(sys.argv) > 1 else "eval/criteria_cases.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "eval/stage_logs/criteria_cases_result.json"
    twice = "--once" not in sys.argv
    cases = json.load(open(src))["cases"]
    graph = build_graph(MemorySaver())
    out = []
    for c in cases:
        first = one(graph, c["q"])
        second = one(graph, c["q"]) if twice else {"built": None}
        out.append({"id": c["id"], "q": c["q"], "expect": c["expect"], "first": first, "second_built": second["built"]})
        print(c["id"], c["q"], "→", "ask:" + first["ask"][:40] if first["ask"] else "",
              [b.get("status") for b in first["built"] or []], first["notices"][:1], flush=True)
        json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1, default=str)   # 문항마다 저장 (중간에 멈춰도 앞 결과가 남게)


if __name__ == "__main__":
    main()
