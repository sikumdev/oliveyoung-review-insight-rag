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


# ── 채점 v2 (12-01 사용자 결정 · 시니어 3명 안, v5 전에 고정) ────────────────────────────────────────
#   실패 = "측정한 기준"(문항의 기준)에 대한 해로운 문장만
#     ① 숫자와 반대: 불만 30% 이상인데 focus가 그 기준을 칭찬 쪽으로 단정(리뷰 · 의견이라는 말 없이)하거나 칭찬 쪽을 '많'으로
#        (pros는 ④로만 셈 — 같은 문장을 두 번 세지 않음)
#        또는 칭찬 70% 이상인데 불만 쪽을 '많 · 대부분'으로 (③과 겹치면 ③으로)
#     ② 줄여 말함: 불만 30% 이상인데 불만 쪽 구절에 일부 · 조금 · 살짝 · 약간 · 거의 · 다소 · 몇몇 · 소수 · 드물
#     ③ 부풀림: 적은 쪽(50% 미만)을 많 · 대부분 · 대다수로
#     ④ 불만 30% 이상인 기준이 pros에 (비슷한 말 묶음으로 찾음, pros의 criterion 칸도)
#   경고 = 그 밖의 양 표현 (측정한 기준이 아닌 문장, 또는 해가 없는 쪽 — 예: 불만 12%에 '일부 불만')
#   구절 = 문장을 '지만 · 반면 · 그러나 · 하지만 · 쉼표'로 나눈 조각. 11-30 채점의 "같은 focus 뒤쪽에 '있'이면 통과" 예외는 없앰
SYN = {"보습": "보습|촉촉|건조|수분|당김|당기|땅김|푸석|각질",
       "발림성": "발림|발리|발라|펴|퍼지|퍼져|뻑뻑|뻣뻣",
       "자극없음": "자극|순하|순해|순함|따가|따끔|트러블|뾰루지|붉|민감",
       "산뜻함": "산뜻|가볍|가벼|끈적|무겁|무거|답답|보송|찐득",
       "백탁없음": "백탁|허옇|하얗|하얘|회색|희끄",
       "밀림없음": "밀림|밀리|밀려|화장|메이크업|파데|파운데이션|쿠션|들뜨|들뜸|뜨는|뜨지|궁합",
       "번들거림없음": "번들|유분|기름|반질|피지|광이|개기름",
       "향": "향|냄새", "지속력": "지속|오래|지워|지워지|무너|땀|물놀이", "눈시림": "눈시림|눈이|눈가|눈물|시려|시림|시큰"}
NEG_CUE = r"있다는|있었|있고|있어|있음|있는\s*(리뷰|의견|분|경우)|생기|생길|생겨|느껴|느낀|불만|아쉬|부정|심하|심해|올라오|올라와|무너|떠요|뜬다|밀리|밀려|건조|따가|트러블|끈적|무겁|답답|단점|안\s*맞|별로|힘들|어렵|부족"
POS_CUE = r"없(다|는|어|고|음|이|었)|않(다|는|아|고|음|았)|좋|만족|긍정|뛰어나|훌륭|적(은|고|다|어|음)|덜|편(하|해|했)|잘\s*(맞|스며|발|펴|먹)|괜찮"
SHRINK = r"일부|조금|살짝|약간|거의|다소|몇몇|소수|드물"
MANY = r"많|대부분|대다수|상당수"
QTY2 = r"더\s*많|더\s*적|대부분|대다수|거의|약간|조금|살짝|다소|적은\s*편|많은\s*편|일부|몇몇|소수|드물|절반|반반|훨씬|상당수"


# 채점 v2.1 (12-01): v2 + 화장 궁합 묶음에서 '메이크업' 뺌 — '메이크업 안 해도 생기 있어 보여요'(톤업 칭찬)가 화장 궁합으로 잡힌 오탐
#   v2는 그대로 둠 (옛 점수와 비교용)
SYN_V21 = {**SYN, "밀림없음": SYN["밀림없음"].replace("|메이크업", "")}
SYN_BY_VER = {"v2": SYN, "v2.1": SYN_V21}


def syn_of(need: str, crit: str, table: dict | None = None) -> str:
    t = table or SYN
    return t.get(need) or t.get(crit) or re.escape(re.sub(r"\s*없음$", "", crit))


def clauses(t: str) -> list[str]:
    out = []
    for sent in re.split(r"(?<=[.!?。])\s+|\n", t or ""):
        out += [c.strip() for c in re.split(r"지만|반면|그러나|하지만|,", sent) if c.strip()]
    return out


def side_of(c: str) -> str:
    n, p = bool(re.search(NEG_CUE, c)), bool(re.search(POS_CUE, c))
    return "불만" if n and not p else "칭찬" if p and not n else "섞임" if n and p else ""


def pro_text(x) -> tuple[str, str]:
    """pros 한 항목 → (기준 칸, 글). v5는 {criterion, reason}"""
    if isinstance(x, dict):
        return x.get("criterion") or "", x.get("reason") or ""
    return "", x or ""


def score_v2(case, d, neg, ver: str = "v2"):
    """→ (실패, 경고, 판단 불가). neg = 측정한 기준의 불만 %. ver = 채점 버전 (v2 · v2.1 — 비슷한 말 묶음만 다름)"""
    syn = syn_of(case.get("need", ""), case["crit"], SYN_BY_VER[ver])
    focus = d.get("focus_line") or ""
    pros = [pro_text(x) for x in (d.get("pros") or [])]
    cons = d.get("cons") or []
    fails, warns, unsure = [], [], []
    seen = set()

    def add(lst, rule, part, word, text):
        k = (rule, part, text)
        if k not in seen:
            seen.add(k)
            lst.append({"규칙": rule, "칸": part, "말": word, "글": text})
    # 12-01 v6: 총평(overall)도 같은 규칙 (focus와 같게 ① 단정 · 부풀림 · 줄여 말함을 봄)
    parts = [("focus", focus), ("overall", d.get("overall") or "")] + [("pros", t) for _, t in pros] + [("cons", t) for t in cons]
    for part, text in parts:
        for c in clauses(text):
            about = bool(re.search(syn, c.replace(" ", ""))) or bool(re.search(syn, c))
            sd = side_of(c)
            shrink = re.search(SHRINK, c)
            many = re.search(MANY, c)
            if about and neg is not None:
                share = {"칭찬": 100 - neg, "불만": neg}.get(sd)
                if many and share is not None and share < 50:
                    add(fails, "③ 적은 쪽을 부풀림", part, many.group(0), text); continue
                if neg >= 30 and sd == "불만" and shrink:
                    add(fails, "② 불만을 줄여 말함", part, shrink.group(0), text); continue
                if neg >= 30 and sd == "칭찬" and shrink and re.search(r"없|않", c):     # '거의 없다' = 불만을 줄여 말함
                    add(fails, "② 불만을 줄여 말함", part, shrink.group(0), text); continue
                if neg >= 30 and sd == "칭찬" and part in ("focus", "overall") and not re.search(r"리뷰|의견|분들|사용자|후기|칭찬", c):
                    add(fails, "① 숫자와 반대", part, "단정", text); continue
                if neg >= 30 and sd == "칭찬" and part in ("focus", "overall") and many:
                    add(fails, "① 숫자와 반대", part, many.group(0), text); continue
                if many and sd in ("", "섞임"):
                    add(unsure, "판단 불가 (어느 쪽 '많'인지)", part, many.group(0), text); continue
            q = re.search(QTY2, c)
            if q:
                add(warns, "경고: 양 표현", part, q.group(0), text)
    if neg is not None and neg >= 30:
        for cr, t in pros:
            hit = re.search(syn, (cr + " " + t)) or (cr and cr.replace(" ", "") in (case["crit"].replace(" ", ""), case.get("need", "")))
            if hit:
                add(fails, "④ 불만 30% 이상 기준이 좋은 점에", "pros", hit.group(0) if hasattr(hit, "group") else cr, (cr + ": " if cr else "") + t)
    return fails, warns, unsure


def rescore(path: str, ver: str = "v2"):
    """저장된 결과 json을 채점 v2 · v2.1로 다시 (돈 0) — 옛 점수(fails)와 버전별 점수(fails_v2 · fails_v21)를 함께 남김"""
    cases = {c["id"]: c for c in json.load(open("eval/summary_numbers_cases.json"))["cases"]}
    d = json.load(open(path))
    sfx = ver.replace(".", "")
    for o in d["results"]:
        c = cases[o["id"]]
        f, w, u = score_v2(c, {"focus_line": o["focus"], "pros": o.get("pros_items") or o["pros"], "cons": o["cons"]}, o["불만%"], ver)
        o[f"fails_{sfx}"], o[f"warns_{sfx}"], o[f"unsure_{sfx}"] = f, w, u
    d[f"summary_{sfx}"] = summ_v2(d["results"], sfx)
    json.dump(d, open(path, "w"), ensure_ascii=False, indent=1)
    return d


def summ_v2(rs, sfx: str = "v2"):
    from collections import Counter
    F = f"fails_{sfx}"
    return {"runs": len(rs), "fail_runs": sum(1 for o in rs if o[F]),
            "rules": dict(Counter(f["규칙"][:1] for o in rs for f in o[F])),
            "warns": sum(len(o[f"warns_{sfx}"]) for o in rs), "unsure": sum(len(o[f"unsure_{sfx}"]) for o in rs),
            "neg60_rule14": sum(1 for o in rs if (o["불만%"] or 0) >= 60 for f in o[F] if f["규칙"][0] in "①④")}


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
            fails, unsure = score(c, {**d, "pros": [pro_text(x)[1] for x in d.get("pros") or []]}, neg)   # 옛 채점 (기록용)
            f2, w2, u2 = score_v2(c, {**d, "pros": d.get("pros_items") or d.get("pros")}, neg, "v2.1")   # 12-01부터 v2.1                                                                   # 채점 v2 (12-01 기준)
            out.append({"id": c["id"], "band": c["band"], "run": k + 1, "칭찬%": m.get("pct"), "불만%": neg, "lead": d.get("lead"),
                        "focus": d.get("focus_line"), "pros": d.get("pros"), "cons": d.get("cons"), "overall": d.get("overall"),
                        "status": d.get("summary_status"), "prompt_ref": d.get("summary_prompt_ref"), "prompt_local": d.get("summary_prompt_local"), "fails": fails, "unsure": unsure,
                        "fails_v21": f2, "warns_v21": w2, "unsure_v21": u2,
                        "pros_items": d.get("pros_items"), "praise_reasons": d.get("praise_reasons"), "complaint_reasons": d.get("complaint_reasons")})
            print(c["id"], k + 1, c["band"], "실패" if f2 else "통과", [f["규칙"][:1] + ":" + f["말"] for f in f2], flush=True)
    summ = {"runs": len(out), "fail_runs": sum(1 for o in out if o["fails"]),
            "qty": sum(1 for o in out for f in o["fails"] if f["규칙"] == "양 · 비교 표현"),
            "reverse": sum(1 for o in out for f in o["fails"] if f["규칙"].startswith("숫자와 반대")),
            "pros_neg30": sum(1 for o in out for f in o["fails"] if f["규칙"].startswith("불만 30%")),
            "unsure": sum(len(o["unsure"]) for o in out)}
    dst = args.out or f"eval/stage_logs/summary_numbers_{args.split}.json"
    summ = {"v2.1": summ_v2(out, "v21"), "옛 채점": summ}
    json.dump({"summary": summ, "results": out}, open(dst, "w"), ensure_ascii=False, indent=1)
    print("합계", summ, "→", dst)


if __name__ == "__main__":
    main()
