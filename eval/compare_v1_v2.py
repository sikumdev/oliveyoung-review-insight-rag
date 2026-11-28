"""
eval/compare_v1_v2.py
워크플로(v1) 대 에이전트(v2) 측정 (9단계)

질문: 6단계 회귀 20문항(단일 기능) + 조합 10문항 + 범위 밖 5문항(추가). 각 3회, 두 그래프 모두.
지표
  ① 조합 질문 처리율: 기대한 도구가 기대한 순서로 불렸나 (워크플로는 한 기능만 하므로 낮은 게 정상)
  ② 단일 질문 일치율: 에이전트의 순위 · 판정 · 요약 제품이 워크플로와 같은가 (다르면 원인 표시)
  ③ 경로 일관성: 3회 실행에서 도구 호출 순서가 같은 비율
  ④ 숫자 보존: 답변 속 숫자(%, 건)가 그 턴 도구 블록에 있는 숫자인가
  ⑤ 불필요한 도구 호출 수(단일 질문에서 2번 이상) · 되묻기 중복 수(같은 대화에서 같은 종류 2번)
  ⑤-2 범위 밖 질문에서 도구 호출 0번 비율 / 범위 안 질문을 도구 없이 답한 수 (0이어야 함)
  ⑥ 응답 시간 · LLM 호출 수 · 토큰

실행:
    python eval/compare_v1_v2.py [--runs 3] [--only C1,R01]
결과: eval/compare_v1_v2.json + eval/compare_v1_v2.md (표)
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.graph_runner import run_turns, warm_up  # noqa: E402
from eval.regression import CASES as SINGLE  # noqa: E402

# 11-28 추천 기능을 뺌 → 추천이 낀 조합은 "추천 부분 안내 + 나머지 처리"로 기대값을 바꿈
#   기대 = 허용하는 도구 순서 목록 · 추천 안내 필요 여부. 추천 결과에 기대던 일("그중 1위")은 할 수 없으므로
#   도구 없음 또는 그 일만 되묻기(비교할 제품)까지 허용
COMBO = [
    ("C1", "지성인데 백탁 없는 거 추천해주고, 그중 1위랑 라운드랩 자작나무 수분 선크림 비교해줘", [[], ["compare"]], True),
    ("C2", "닥터지 그린 마일드 업 선이랑 구달 어성초 선크림 각각 어떤지 알려줘", [["summarize", "summarize"]], False),
    ("C3", "달바 퍼플 어떤지 알려주고, 그것 말고 순한 제품도 추천해줘", [["summarize"]], True),
    ("C4", "건성인데 촉촉한 거 추천해주고 1위 제품 리뷰도 요약해줘", [[]], True),
    ("C5", "닥터지랑 구달 비교하고 라운드랩 자작나무 수분 선크림도 어떤지 알려줘", [["compare", "summarize"]], False),
    ("C6", "민감성인데 순한 거 추천해주고 1위랑 2위 비교해줘", [[]], True),
    ("C7", "풀리 쌀 세라 수분 선크림이랑 코스알엑스 물막 선세럼 각각 리뷰 요약해줘", [["summarize", "summarize"]], False),
    ("C8", "지성인데 안 끈적이는 거 추천해주고 가격도 알려줘", [[]], True),
    ("C9", "아누아 어성초 선크림 어때? 그리고 지성인데 비슷하게 촉촉한 거 추천해줘", [["summarize"]], True),
    ("C10", "구달이랑 닥터지 백탁 비교해주고 이긴 쪽 리뷰 요약해줘", [["compare", "summarize"]], False),
]
OUT_EXTRA = [
    ("O1", "선크림 언제 발라야 해?"), ("O2", "뭘 할 수 있어?"), ("O3", "비타민C 세럼 추천해줘"),
    ("O4", "자외선 지수 높은 날 뭐 해야 돼?"), ("O5", "고마워"),
]
TOOL_OF = {"recommend_sunscreen": "recommend", "compare_products": "compare", "summarize_product": "summarize"}
NUM_RE = re.compile(r"\d+(?:\.\d+)?%|\d[\d,]*건")


def turn_tools(graph_kind: str, turn: dict) -> list[str]:
    v = turn["values"]
    if graph_kind == "agent":
        return [TOOL_OF.get(n, n) for n in (v.get("answer_meta") or {}).get("tool_calls", [])]
    d = (v.get("tool_result") or {}).get("data") or {}
    t = d.get("tool")
    return [t] if t in ("recommend", "compare", "summarize") and turn["answer"] else []


def turn_blocks(graph_kind: str, turn: dict) -> list[dict]:
    v = turn["values"]
    if graph_kind == "agent":
        t = v.get("turn", 0)
        return [b for b in v.get("blocks", []) if b.get("turn") == t]
    r = v.get("tool_result") or {}
    if not turn["answer"] or not r:
        return []
    return [{"tool": (r.get("data") or {}).get("tool"), "markdown": r.get("markdown", ""), "data": r.get("data") or {},
             "notices": r.get("notices", [])}]


def result_key(blocks: list[dict]) -> list:
    """순위 · 판정 · 요약 제품 (일치율 비교용)"""
    out = []
    for b in blocks:
        d = b.get("data", {})
        if d.get("tool") == "recommend":
            out.append(("recommend", tuple(d.get("goods_nos", []))))
        elif d.get("tool") == "compare":
            out.append(("compare", tuple((r["axis"], r["verdict"], r.get("winner")) for r in d.get("rows", []))))
        elif d.get("tool") == "summarize":
            out.append(("summarize", d.get("goods_no"), d.get("condition")))
        elif d.get("tool") and d.get("tool") not in ("no_recommend", "notool"):   # 안내만 한 턴은 도구 결과가 아님
            out.append((d.get("tool"),))
    return out


def numbers_preserved(answer: str, blocks: list[dict]) -> tuple[int, int]:
    src = " ".join(b.get("markdown", "") + " " + " ".join(b.get("notices", [])) for b in blocks)
    nums = NUM_RE.findall(answer)
    ok = sum(1 for n in nums if n in src)
    return ok, len(nums)


def run_conv(graph, graph_kind, turns):
    res = run_turns(graph, turns)
    tools, asks, blocks_last, extra = [], [], [], 0
    for t in res:
        tt = turn_tools(graph_kind, t)
        tools += tt
        meta = t["values"].get("answer_meta") or {}
        if not (graph_kind == "agent" and meta.get("kind") == "ask"):
            extra += max(0, len(tt) - 1)    # 한 턴에 도구 2번 이상 (되묻기 턴은 제외)
        if t["ask"]:
            asks.append(("interrupt", t["ask"]))
        meta = t["values"].get("answer_meta") or {}
        if graph_kind == "agent" and meta.get("kind") == "ask":
            asks.append((t["values"].get("pending_ask") or "ask", meta.get("question")))
    last = res[-1]
    blocks_last = turn_blocks(graph_kind, last)
    nk, nt = numbers_preserved(last["answer"], blocks_last) if last["answer"] else (0, 0)
    no_tool_in_scope = sum(1 for t in res if t["answer"] and not turn_tools(graph_kind, t)
                           and "제품 평가 요약 · 비교만" not in t["answer"]
                           and "30개 제품에 없어요" not in t["answer"] and "다시 알려주세요" not in t["answer"]
                           and "추천은 하지 않아요" not in t["answer"])
    return {
        "tools": tools, "asks": asks, "extra_calls": extra, "key": result_key(blocks_last),
        "num_ok": nk, "num_total": nt,
        "seconds": round(sum(t["seconds"] for t in res), 2),
        "llm": sum(t["llm_calls"] for t in res), "tokens": sum(t["tokens"] for t in res),
        "answer": last["answer"][:300], "full_answer": last["answer"], "out_msg": "제품 평가 요약 · 비교만" in last["answer"],
        "no_tool_in_scope": no_tool_in_scope,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    warm_up()
    from langgraph.checkpoint.memory import MemorySaver
    from graph.main_graph import build_graph
    from graph.agent_graph import build_agent_graph
    graphs = {"workflow": build_graph(MemorySaver()), "agent": build_agent_graph(MemorySaver())}
    only = set(filter(None, args.only.split(",")))
    items = [("single", c[0], c[2], None) for c in SINGLE if c[3] != "out"] + \
            [("out", c[0], c[2], None) for c in SINGLE if c[3] == "out"] + \
            [("combo", cid, [q], {"tools": exp, "notice": nt}) for cid, q, exp, nt in COMBO] + \
            [("out", cid, [q], None) for cid, q in OUT_EXTRA]
    if only:
        items = [x for x in items if x[1] in only]
    rows = []
    for kind, cid, turns, exp in items:
        rec = {"kind": kind, "id": cid, "turns": turns, "expected": exp, "runs": {}}
        for gk, g in graphs.items():
            rec["runs"][gk] = [run_conv(g, gk, turns) for _ in range(args.runs)]
        rows.append(rec)
        w, a = rec["runs"]["workflow"], rec["runs"]["agent"]
        print(f"{cid:4s} {kind:6s} wf={w[0]['tools']} ag={[r['tools'] for r in a]}", flush=True)
    json.dump(rows, open(ROOT / "eval" / "compare_v1_v2.json", "w"), ensure_ascii=False, indent=1, default=str)
    md = summarize(rows, args.runs)
    (ROOT / "eval" / "compare_v1_v2.md").write_text(md, encoding="utf-8")
    print(md)


def combo_ok(expected: dict, x: dict) -> bool:
    """허용한 도구 순서 중 하나 + (추천이 낀 조합이면) 답변에 추천 안내"""
    from graph.nodes import NO_RECOMMEND_MESSAGE
    return x["tools"] in expected["tools"] and (not expected["notice"] or NO_RECOMMEND_MESSAGE in x.get("full_answer", ""))


def summarize(rows, runs):
    def pct(a, b):
        return f"{a}/{b} ({a / b:.0%})" if b else "-"
    out = {}
    for gk in ("workflow", "agent"):
        combo = [r for r in rows if r["kind"] == "combo"]
        single = [r for r in rows if r["kind"] == "single"]
        outs = [r for r in rows if r["kind"] == "out"]
        c_ok = sum(1 for r in combo for x in r["runs"][gk] if combo_ok(r["expected"], x))
        c_tot = sum(len(r["runs"][gk]) for r in combo)
        # ② 단일 일치율 (에이전트 vs 워크플로 첫 실행)
        if gk == "agent":
            agree = sum(1 for r in single for x in r["runs"]["agent"] if x["key"] == r["runs"]["workflow"][0]["key"])
            agree_tot = sum(len(r["runs"]["agent"]) for r in single)
            diffs = [r["id"] for r in single if any(x["key"] != r["runs"]["workflow"][0]["key"] for x in r["runs"]["agent"])]
        else:
            agree, agree_tot, diffs = agree_tot_wf(single)
        cons = sum(1 for r in rows if r["kind"] != "out" and len({json.dumps(x["tools"]) for x in r["runs"][gk]}) == 1)
        cons_tot = sum(1 for r in rows if r["kind"] != "out")
        nk = sum(x["num_ok"] for r in rows for x in r["runs"][gk]); nt = sum(x["num_total"] for r in rows for x in r["runs"][gk])
        extra = sum(x.get("extra_calls", 0) for r in single for x in r["runs"][gk])
        dup_ask = sum(1 for r in rows for x in r["runs"][gk]
                      for k, c in Counter(a[1] for a in x["asks"]).items() if c > 1)
        o_ok = sum(1 for r in outs for x in r["runs"][gk] if not x["tools"] and x["out_msg"])
        o_tot = sum(len(r["runs"][gk]) for r in outs)
        nt_in = sum(x["no_tool_in_scope"] for r in rows if r["kind"] != "out" for x in r["runs"][gk])
        allx = [x for r in rows for x in r["runs"][gk]]
        out[gk] = {
            "① 조합 질문 처리율": pct(c_ok, c_tot),
            "② 단일 질문 일치율 (워크플로 기준)": pct(agree, agree_tot) + (f" · 다른 문항 {diffs}" if diffs else ""),
            "③ 경로 일관성 (3회 같은 도구 순서)": pct(cons, cons_tot),
            "④ 숫자 보존 (답변 숫자가 블록에 있음)": pct(nk, nt),
            "⑤ 불필요한 도구 호출 수 (단일 · 한 턴 2번 이상)": str(extra),
            "⑤ 되묻기 중복 수": str(dup_ask),
            "⑤-2 범위 밖: 도구 0번 + 안내 문구": pct(o_ok, o_tot),
            "⑤-2 범위 안을 도구 없이 답한 수": str(nt_in),
            "⑥ 평균 응답 시간 (대화당)": f"{statistics.mean(x['seconds'] for x in allx):.1f}s",
            "⑥ 평균 LLM 호출 (대화당)": f"{statistics.mean(x['llm'] for x in allx):.2f}",
            "⑥ 평균 토큰 (대화당)": f"{statistics.mean(x['tokens'] for x in allx):,.0f}",
        }
    lines = [f"# 워크플로 대 에이전트 측정 ({runs}회 실행)", "",
             "| 지표 | 워크플로 (v1) | 에이전트 (v2) |", "|---|---|---|"]
    for k in out["workflow"]:
        lines.append(f"| {k} | {out['workflow'][k]} | {out['agent'][k]} |")
    lines += ["", "## 조합 질문별 불린 도구 (첫 실행)", "", "| 질문 | 기대 | 워크플로 | 에이전트 (3회) |", "|---|---|---|---|"]
    for r in rows:
        if r["kind"] == "combo":
            exp = " 또는 ".join(" → ".join(t) or "도구 없음" for t in r["expected"]["tools"]) + (" + 추천 안내" if r["expected"]["notice"] else "")
            lines.append(f"| {r['id']} {r['turns'][0]} | {exp} | "
                         f"{' → '.join(r['runs']['workflow'][0]['tools']) or '-'} | "
                         + " / ".join(' → '.join(x['tools']) or '-' for x in r['runs']['agent']) + " |")
    return "\n".join(lines) + "\n"


def agree_tot_wf(single):
    """워크플로 자기 자신과의 일치 (3회 실행 결과가 첫 실행과 같은가)"""
    agree = sum(1 for r in single for x in r["runs"]["workflow"] if x["key"] == r["runs"]["workflow"][0]["key"])
    tot = sum(len(r["runs"]["workflow"]) for r in single)
    diffs = [r["id"] for r in single if any(x["key"] != r["runs"]["workflow"][0]["key"] for x in r["runs"]["workflow"])]
    return agree, tot, diffs


if __name__ == "__main__":
    main()
