"""
eval/intake_v2_runner.py
intake 시험 v2 실행 · 채점 (11-30 결정 8-1, 돈 듦 — 허락받고 실행)
  층
    L1 추출: needs(7개) · other(확인 기준 · 안내 범주) · skin(타입 · 톤) — state에 남은 값 (에이전트도 도구가 쓴 state)
    L2 끝: ending(summary · compare · ask · no_recommend · out_of_scope · remember · no_product) · goods · 도구 호출 수
    L3 내용: 채점 때 graph.tools.metric() · judge_stat() · judge_official()을 다시 불러 화면 값과 비교 (정답 파일에 숫자 없음)
             summary: 기대 기준 줄의 긍정률 · 언급 수 / compare: 기대 축의 판정 · 우세 제품 / 안내 · 고정 문구 포함
    L4 AI 글 근거: 요약 · 비교 답 글 표본을 따로 저장 (사람 · 하위 에이전트가 읽음, 자동 채점 안 함)
  python eval/intake_v2_runner.py --graph workflow|agent [--split dev|held|all] [--only S01,C02] [--out 파일]
"""
import argparse
import json
import re
import sys
import time

sys.path.insert(0, ".")
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from eval.graph_runner import run_turns  # noqa: E402

CASES = "eval/intake_cases_v2.json"
FILL: list = []          # 12-01 조기 중단용: 물은 항목이 있는 문항에서 asked 칸이 채워졌는지
from graph.prompts import INTAKE_PROMPT_TAG as INTAKE_TAG  # noqa: E402


def rec_ok(v: dict) -> bool:
    """12-01 기록 칸 누락 검사: 질문 해석을 부른 턴이면 asked_choices · intake_raw가 None이 아니어야 함 (v2 꼴은 asked_choices = [])"""
    if v.get("query_type") == "기억":
        return True
    return v.get("asked_choices") is not None and v.get("intake_raw") is not None
BUILD_SKIPPED: list = []     # --no-build로 막은 기준 만들기 (문항별로 기록)     # --cases로 바꿀 수 있음 (heldout_phrasing.json · heldout_agent_compare.json)


def ending_of(t: dict) -> str:
    from graph.nodes import NO_RECOMMEND_MESSAGE, OUT_OF_SCOPE_MESSAGE
    v = t["values"]
    d = (v.get("tool_result") or {}).get("data") or {}
    if t.get("ask"):
        return "ask"
    if d.get("tool") == "summarize":
        return "summary"
    if d.get("tool") == "compare":
        return "compare"
    a = t.get("answer") or ""
    if NO_RECOMMEND_MESSAGE in a or (v.get("answer_meta") or {}).get("kind") == "no_recommend":
        return "no_recommend"
    if OUT_OF_SCOPE_MESSAGE in a or (v.get("answer_meta") or {}).get("kind") == "notool":
        return "out_of_scope"
    if "30개 제품에 없어요" in a:
        return "no_product"
    if "피부로 기억할게요" in a or (v.get("answer_meta") or {}).get("kind") == "remember":
        return "remember"
    return "other"


def goods_of(t: dict) -> list[str]:
    d = ((t["values"].get("tool_result") or {}).get("data")) or {}
    if d.get("tool") == "summarize":
        return [d.get("goods_no")]
    if d.get("tool") == "compare":
        return [p["goods_no"] for p in d.get("products", [])]
    return []


def other_cats(others: list[str]) -> set:
    from graph.needs_lexicon import other_category
    return {other_category(o) or o for o in others or []}


def score(case: dict, t: dict) -> dict:
    from graph.nodes import NO_RECOMMEND_MESSAGE, OUT_OF_SCOPE_MESSAGE
    from graph.tools import metric, judge_stat, judge_official
    from graph.needs_lexicon import NEEDS_BY_KEY
    a, v = dict(case["answer"]), t["values"]
    # 11-30: 다른 시험 파일도 같은 채점 (heldout_phrasing · heldout_agent_compare) — 없는 칸은 빈 값
    a.setdefault("l3", {}); a.setdefault("skin", {}); a.setdefault("other", []); a.setdefault("needs", [])
    if "ending" not in a and a.get("first_tool"):
        a["ending"] = {"compare_products": "compare", "summarize_product": "summary"}[a["first_tool"]]
    end = ending_of(t)
    got_goods = goods_of(t)
    # L2
    end_ok = end == a["ending"] or end in a.get("also_ok", [])
    goods_ok = (not a["goods"]) or sorted(got_goods) == sorted(a["goods"]) or end in a.get("also_ok", [])
    tools = (v.get("answer_meta") or {}).get("tool_calls") or []
    tc_ok = a["l3"].get("tool_calls") is None or len(tools) == a["l3"]["tool_calls"]
    if a.get("tools"):     # 도구 차례가 정답인 문항 (에이전트): 도구 이름 차례가 같으면 끝 · 제품은 마지막 블록 대신 차례로 봄
        end_ok = tools == a["tools"]
        goods_ok = True if len(a["tools"]) > 1 else goods_ok
    L2 = end_ok and goods_ok and tc_ok
    # L1
    needs = set(v.get("user_needs") or [])
    cats = other_cats(v.get("other_needs") or [])
    sk = a.get("skin") or {}

    def skin_ok(key, field):
        want = sk.get(key)
        if not want:
            return True
        want = want if isinstance(want, list) else [want]
        return (v.get(field) or "") in want
    L1 = {"needs": needs == set(a["needs"]) if a["ending"] in ("summary", "compare") else True,
          "other": set(a["other"]) <= cats if a["other"] else True,
          "skin": skin_ok("type", "skin_type") and skin_ok("tone", "skin_tone")}
    # L3
    d = ((v.get("tool_result") or {}).get("data")) or {}
    ans = t.get("answer") or ""
    l3 = a.get("l3") or {}
    L3 = {}
    if l3.get("must_contain"):
        msg = {"NO_RECOMMEND_MESSAGE": NO_RECOMMEND_MESSAGE, "OUT_OF_SCOPE_MESSAGE": OUT_OF_SCOPE_MESSAGE}[l3["must_contain"]]
        L3["fixed_text"] = msg in ans or (end == "no_recommend" and l3["must_contain"] == "NO_RECOMMEND_MESSAGE")
    if l3.get("notice"):
        L3["notice"] = any(l3["notice"] in n or l3["notice"].split("·")[0] in n for n in (v.get("tool_result") or {}).get("notices", []))
    if end == "summary" and "rows" in l3 and d.get("goods_no"):
        rows = {}
        stats = {m.get("label"): m for m in d.get("stats", [])}
        for k in l3["rows"]:
            if k in NEEDS_BY_KEY:
                want = metric(d["goods_no"], k)
                got = stats.get(want["label"])
                rows[k] = bool(got) and got.get("pct") == want["pct"] and got.get("mention") == want["mention"]
            else:                       # 확인 기준: 줄이 있는지만 (숫자는 즉석 판별 저장분이라 따로 다시 부르지 않음)
                rows[k] = any(k in (lb or "") for lb in stats)
        L3["rows"] = rows
    if end == "compare" and "axes" in l3 and got_goods:
        ax = {}
        screen = {r.get("axis"): r for r in d.get("rows", [])}
        for k in l3["axes"]:
            if k in NEEDS_BY_KEY:
                lab = NEEDS_BY_KEY[k].label
                r = screen.get(lab) or screen.get(k)
                if not r:
                    ax[k] = False
                    continue
                want = judge_official(got_goods) if r.get("basis") == "올리브영 공식" else judge_stat(NEEDS_BY_KEY[k].stat, got_goods)
                ax[k] = r.get("verdict") == want["verdict"] and (r.get("winner") == want.get("winner") or want["verdict"] in ("비슷", "판정하지 않음"))
            else:
                ax[k] = any(k in (x or "") for x in screen)
        L3["axes"] = ax
    if l3.get("criteria"):
        built = d.get("criteria_built") or []
        st = [b.get("status") for b in built]
        if l3["criteria"].startswith("reuse:"):
            name = l3["criteria"].split(":", 1)[1]
            L3["criteria"] = any(name in (m.get("label") or "") for m in d.get("stats", []))
        else:
            L3["criteria"] = (bool(built) and all(s in ("saved", "reused", "exists") for s in st)) or \
                any(m.get("ai") for m in d.get("stats", []))
        if l3.get("not"):
            labels = [m.get("label") for m in d.get("stats", [])[:1]]
            L3["not_forced"] = not any(NEEDS_BY_KEY[x].label in labels for x in l3["not"] if x in NEEDS_BY_KEY)
    if l3.get("candidates"):
        L3["ask_choices"] = bool(t.get("ask"))
    if l3.get("not_found"):
        L3["not_found"] = l3["not_found"] in ans
    flat = lambda x: all(flat(y) for y in x.values()) if isinstance(x, dict) else bool(x)
    return {"ending": end, "goods": got_goods, "tools": tools, "L1": L1, "L2": L2, "L3": L3,
            "pass": {"L1": flat(L1), "L2": L2, "L3": flat(L3) if L3 else None}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="workflow", choices=["workflow", "agent"])
    ap.add_argument("--split", default="dev", choices=["dev", "held", "all"])
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="기준 만들기를 막음 (운영 DB 저장 · LLM 없음, 그 문항은 건너뜀으로 기록)")
    args = ap.parse_args()
    if args.no_build:      # 11-30 사용자: 확인 실행에서 기준 만들기가 생기면 저장하지 않고 건너뜀
        from graph import criteria_builder as _B
        def _stub(raw, question="", products=None):
            BUILD_SKIPPED.append(raw)
            return {"status": "failed", "raw": raw, "name": raw, "skipped_by_test": True}
        _B.build = _stub
    cases = json.load(open(args.cases))["cases"]
    for c in cases:                      # 한 턴 문항(q)도 같은 꼴로
        c.setdefault("turns", [c["q"]] if "q" in c else [])
        c.setdefault("group", c["id"][:1]); c.setdefault("split", "held")
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    elif args.split != "all" and args.cases == CASES:
        cases = [c for c in cases if c["split"] == args.split]
    if args.graph == "agent":
        from graph.agent_graph import build_agent_graph as build
    else:
        from graph.main_graph import build_graph as build
    g = build(MemorySaver())
    out, l4 = [], []
    early = ""
    t0 = time.time()
    for c in cases:
        n_skip = len(BUILD_SKIPPED)
        t = run_turns(g, c["turns"])[-1]
        s = score(c, t)
        out.append({"id": c["id"], "group": c["group"], "split": c["split"], "turns": c["turns"], "answer_key": c["answer"],
                    **s, "user_needs": t["values"].get("user_needs"), "other_needs": t["values"].get("other_needs"),
                    "asked_terms": t["values"].get("asked_terms"),      # 11-30: AI가 뽑은 물은 표현 그대로
                    "asked_choices": t["values"].get("asked_choices"),   # 12-01 v3: 표현마다 고른 기준 (워크플로 · 에이전트)
                    "intake_raw": t["values"].get("intake_raw"),         # 12-01: 파싱 전 원본
                    "prompt_tag": INTAKE_TAG,
                    "record_ok": rec_ok(t["values"]),
                    "build_skipped": BUILD_SKIPPED[n_skip:],
                    "skin": [t["values"].get("skin_type"), t["values"].get("skin_tone")], "ask": t.get("ask", ""),
                    "notices": (t["values"].get("tool_result") or {}).get("notices", []), "answer": (t.get("answer") or "")[:800]})
        if s["ending"] in ("summary", "compare") and len(l4) < 10:
            l4.append({"id": c["id"], "turns": c["turns"], "answer": t.get("answer") or ""})
        # 12-01 조기 중단: 물은 항목이 있는 문항(정답 needs · other가 있음) 처음 5개의 채움률이 80% 미만이면 멈춤
        if c["answer"].get("needs") or c["answer"].get("other"):
            FILL.append(bool(t["values"].get("asked_terms")))
        if not args.no_early_stop and len(FILL) == 5 and sum(FILL) / 5 < 0.8:
            early = f"처음 5문항 채움률 {sum(FILL)}/5 < 80% → 멈춤"
            print(early, flush=True)
            break
        p = s["pass"]
        print(f"{c['id']:4s} {c['group']:6s} 끝 {s['ending']:12s} L1 {'O' if p['L1'] else 'X'} L2 {'O' if p['L2'] else 'X'} "
              f"L3 {'-' if p['L3'] is None else ('O' if p['L3'] else 'X')}", flush=True)
    summ = {k: f"{sum(1 for r in out if r['pass'][k])}/{sum(1 for r in out if r['pass'][k] is not None)}" for k in ("L1", "L2", "L3")}
    asked_cases = [r for r in out if r["answer_key"].get("needs") or r["answer_key"].get("other")]
    summ["채움률"] = f"{sum(1 for r in asked_cases if r.get('asked_terms'))}/{len(asked_cases)}"
    summ["기록 칸 누락"] = sum(1 for r in out if not r["record_ok"])
    summ["prompt_tag"] = INTAKE_TAG
    if early:
        summ["조기 중단"] = early
    dst = args.out or f"eval/stage_logs/intake_v2_{args.graph}_{args.split if not args.only else 'only'}.json"
    if args.cases != CASES and not args.out:
        dst = f"eval/stage_logs/{args.cases.split('/')[-1].replace('.json', '')}_{args.graph}.json"
    json.dump({"graph": args.graph, "split": args.split, "only": args.only, "summary": summ, "seconds": round(time.time() - t0),
               "results": out, "l4_samples": l4}, open(dst, "w"), ensure_ascii=False, indent=1, default=str)
    print("합계", summ, "→", dst)


if __name__ == "__main__":
    main()
