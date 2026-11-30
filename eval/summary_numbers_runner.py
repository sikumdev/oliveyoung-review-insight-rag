"""
eval/summary_numbers_runner.py
요약 AI 글이 숫자와 맞는지 — 단어 규칙 채점 (12-01 focus 줄 결정, LLM 심판 없음)
  문항: eval/summary_numbers_cases.json (불만 비율 구간 5개, dev/held). 문항마다 --runs번 (요약 도구 = 워크플로와 같은 함수)
  실패
    - 양 · 비교 표현이 focus · pros · cons에 있음 (QTY: 더 많 · 대부분 · 거의 · 약간 · 조금 · 살짝 · 다소 · 적은 편 · 많은 편 · 일부 · 몇몇 · 소수 · 드물 …)
    - 불만 30% 이상인 그 기준이 pros에 나옴 (기준 이름 · 사전 ① 칭찬 쪽 예시 낱말)
    - 숫자와 반대: 불만 30% 이상인데 focus에 그 기준 낱말 + '없' (예: '백탁이 없어서')
  판단 불가 (따로 모음): '많이' · '적게' · '많은' 처럼 쓰임새로 양 표현인지 갈리는 말
    python eval/cost_meter.py sumnum_dev -- eval/summary_numbers_runner.py --split dev --runs 3
"""
import argparse
import json
import re
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env")

QTY = re.compile(r"더\s*많|더\s*적|대부분|대다수|거의|약간|조금|살짝|다소|적은\s*편|많은\s*편|일부|몇몇|소수|드물|절반|반반|훨씬|상당수")
UNSURE = re.compile(r"많이|적게|많은|적은|많아|적어|많고|많지만")


def crit_words(need: str, label: str) -> list[str]:
    from graph.needs_lexicon import NEEDS_BY_KEY
    ws = [re.sub(r"\s*없음$", "", label)]
    if need in NEEDS_BY_KEY:
        ws += [w.replace(" ", "")[:3] for w in NEEDS_BY_KEY[need].examples.split("/") if len(w.replace(" ", "")) >= 2]
    return [w for w in dict.fromkeys(ws) if w]


def score(case, d, neg):
    focus, pros, cons = d.get("focus_line") or "", d.get("pros") or [], d.get("cons") or []
    fails, unsure = [], []
    for part, texts in (("focus", [focus]), ("pros", pros), ("cons", cons)):
        for t in texts:
            if not t:
                continue
            m = QTY.search(t)
            if m:
                fails.append({"규칙": "양 · 비교 표현", "칸": part, "말": m.group(0), "글": t})
            elif UNSURE.search(t):
                unsure.append({"칸": part, "말": UNSURE.search(t).group(0), "글": t})
    if neg is not None and neg >= 30:
        ws = crit_words(case["need"], case["crit"])
        for t in pros:
            hit = [w for w in ws if w and w in t.replace(" ", "")]
            if hit:
                fails.append({"규칙": "불만 30% 이상 기준이 좋은 점에", "칸": "pros", "말": hit[0], "글": t})
        f = focus.replace(" ", "")
        if any(w in f for w in ws) and re.search(r"없(어|다|는|고|음|었)", f) and not re.search(r"있", f):
            fails.append({"규칙": "숫자와 반대 (불만 많은데 '없')", "칸": "focus", "말": "없", "글": focus})
    return fails, unsure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "held", "all"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    from graph import tools
    from rag.instant import metric_of  # noqa: F401
    cases = [c for c in json.load(open("eval/summary_numbers_cases.json"))["cases"] if args.split == "all" or c["split"] == args.split]
    out = []
    for c in cases:
        for k in range(args.runs):
            r = tools.summarize(c["goods"], needs=[c["need"]] if c["need"] else [], other_needs=[c["other"]] if c["other"] else [],
                                question=c["q"])
            d = r["data"]
            m = next((x for x in d.get("stats", []) if x.get("label") == c["crit"]), {})
            neg = m.get("neg_pct")
            fails, unsure = score(c, d, neg)
            out.append({"id": c["id"], "band": c["band"], "run": k + 1, "칭찬%": m.get("pct"), "불만%": neg, "lead": d.get("lead"),
                        "focus": d.get("focus_line"), "pros": d.get("pros"), "cons": d.get("cons"), "overall": d.get("overall"),
                        "status": d.get("summary_status"), "prompt_ref": d.get("summary_prompt_ref"), "prompt_local": d.get("summary_prompt_local"), "fails": fails, "unsure": unsure})
            print(c["id"], k + 1, c["band"], "실패" if fails else "통과", [f["규칙"] + ":" + f["말"] for f in fails], flush=True)
    summ = {"runs": len(out), "fail_runs": sum(1 for o in out if o["fails"]),
            "qty": sum(1 for o in out for f in o["fails"] if f["규칙"] == "양 · 비교 표현"),
            "reverse": sum(1 for o in out for f in o["fails"] if f["규칙"].startswith("숫자와 반대")),
            "pros_neg30": sum(1 for o in out for f in o["fails"] if f["규칙"].startswith("불만 30%")),
            "unsure": sum(len(o["unsure"]) for o in out)}
    dst = args.out or f"eval/stage_logs/summary_numbers_{args.split}.json"
    json.dump({"summary": summ, "results": out}, open(dst, "w"), ensure_ascii=False, indent=1)
    print("합계", summ, "→", dst)


if __name__ == "__main__":
    main()
