"""eval/new_word_overlap.py — 시험 문제 3에서 새로 넣은 낱말마다 시험 문항과 2글자 이상 겹침 + 리뷰 빈도 근거 (돈 0)
    python eval/new_word_overlap.py → stage_logs/new_word_overlap.json"""
import glob
import json
import sys

sys.path.insert(0, ".")
from graph.needs_lexicon import NEEDS  # noqa: E402

def questions():
    out = []
    for f in sorted(glob.glob("eval/*cases*.json") + glob.glob("eval/heldout*.json")):
        d = json.load(open(f))
        for c in (d if isinstance(d, list) else d.get("cases", [])):
            for t in c.get("turns") or [c.get("q", "")]:
                out.append((f.split("/")[-1], c["id"], t))
    return out

Q = questions()
neg = json.load(open("eval/stage_logs/negative_words.json"))["criteria"]
words = [(n.key, w.strip()) for n in NEEDS for w in n.neg_examples.split("/") if w.strip()] + [("형식 예", "버석해"), ("형식 예", "발그레해져")]
rep = []
for key, w in words:
    c = w.replace(" ", "")
    subs = {c[i:j] for i in range(len(c)) for j in range(i + 2, len(c) + 1)}
    hit = [(f, i, t) for f, i, t in Q if any(x in t.replace(" ", "") for x in subs)]
    longest = max((x for x in subs if any(x in t.replace(" ", "") for _, _, t in hit)), key=len, default="")
    ev = [x for x in (neg.get(key, {}).get("top", []) if key in neg else []) if x["stem"] in c or c.startswith(x["stem"])]
    rep.append({"기준": key, "낱말": w, "겹친 문항 수": len(hit), "가장 긴 겹침": longest, "예": [f"{f}:{i} {t}" for f, i, t in hit[:3]],
                "리뷰 근거": [{k: x[k] for k in ("stem", "neg_reviews", "lift")} for x in ev]})
json.dump(rep, open("eval/stage_logs/new_word_overlap.json", "w"), ensure_ascii=False, indent=1)
for r in rep:
    print(r["기준"], r["낱말"], "| 겹친 문항", r["겹친 문항 수"], "· 가장 긴", r["가장 긴 겹침"], "| 근거", r["리뷰 근거"])
