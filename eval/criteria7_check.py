"""
eval/criteria7_check.py
기준 7개 재분류 확인 (11-28, _planning/sunscreen/10_기준-정의.md 6절)
    python eval/criteria7_check.py stats    → stage_logs/criteria7_stats.json
    python eval/criteria7_check.py samples  → stage_logs/criteria7_samples.json (읽을 긍정 표본)
"""
import json, random, sys, itertools
sys.path.insert(0, ".")
from eval.relabel_compare import q
from graph.review_text import excerpt
from graph.needs import compact

C7 = ["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음"]
LABEL = {"보습": "보습", "발림성": "발림성", "자극없음": "순함", "산뜻함": "산뜻함", "백탁없음": "백탁 없음",
         "밀림없음": "화장 궁합", "번들거림없음": "번들거림 없음"}
SEED = 1128


def labels(a, table="review_aspects_v2"):
    return {r: (g, s) for r, g, s in q(f"SELECT review_id, goods_no, sentiment FROM {table} WHERE aspect=%s", (a,))}


def stats():
    goods = [g for (g,) in q("SELECT goods_no FROM product_stats")]
    out = {"criteria": {}}
    mention = {}
    for a in C7:
        lab = labels(a)
        per = {g: [0, 0] for g in goods}
        for r, (g, s) in lab.items():
            if s in ("positive", "negative"):
                per[g][0 if s == "positive" else 1] += 1
        pos = sum(v[0] for v in per.values()); neg = sum(v[1] for v in per.values())
        mention[a] = {r for r, (g, s) in lab.items() if s in ("positive", "negative")}
        counts = sorted(v[0] + v[1] for v in per.values())
        out["criteria"][a] = {"label": LABEL[a], "word_reviews": len(lab), "positive": pos, "negative": neg,
                              "none": len(lab) - pos - neg, "mention": pos + neg, "pos_rate": round(pos / max(pos + neg, 1), 3),
                              "few_lt5": sum(1 for c in counts if c < 5), "min_per_product": counts[0],
                              "median_per_product": counts[len(counts) // 2]}
    # 같은 리뷰를 같이 말한 비율: A를 말한 리뷰 중 B도 말한 비율
    out["co_mention"] = {f"{LABEL[a]}→{LABEL[b]}": round(len(mention[a] & mention[b]) / max(len(mention[a]), 1), 3)
                         for a, b in itertools.permutations(C7, 2)}
    # 산뜻함 합치기: 예전 산뜻함 · 끈적임없음 라벨이 같은 리뷰에서 방향이 달랐던 경우 → 새 라벨
    old_f, old_s = labels("산뜻함", "review_aspects_v2_round1"), labels("끈적임없음", "review_aspects_v2_round1")
    new_f = labels("산뜻함")
    both = [r for r in old_f if r in old_s and old_f[r][1] in ("positive", "negative") and old_s[r][1] in ("positive", "negative")]
    diff = [r for r in both if old_f[r][1] != old_s[r][1]]
    out["merge"] = {"both_mentioned": len(both), "direction_differs": len(diff),
                    "differs_new_label": {r: {"산뜻함(전)": old_f[r][1], "끈적임없음(전)": old_s[r][1],
                                              "산뜻함(합친 뒤)": new_f.get(r, (None, "단어 없음"))[1]} for r in diff},
                    "old_fresh_mention": sum(1 for v in old_f.values() if v[1] != "none"),
                    "old_sticky_mention": sum(1 for v in old_s.values() if v[1] != "none"),
                    "old_union_mention": len({r for r, v in old_f.items() if v[1] != "none"} | {r for r, v in old_s.items() if v[1] != "none"}),
                    "old_union_kept_mention": sum(1 for r in ({r for r, v in old_f.items() if v[1] != "none"} | {r for r, v in old_s.items() if v[1] != "none"})
                                                  if new_f.get(r, (0, "none"))[1] != "none")}
    json.dump(out, open("eval/stage_logs/criteria7_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["criteria"], ensure_ascii=False, indent=1))
    print("merge", {k: v for k, v in out["merge"].items() if k != "differs_new_label"})
    print(json.dumps(out["merge"]["differs_new_label"], ensure_ascii=False))
    hi = sorted(out["co_mention"].items(), key=lambda x: -x[1])[:8]
    print("co-mention top", hi)


def samples():
    texts = dict(q("SELECT id::text, content FROM reviews"))
    out = {}
    for a in ["발림성", "번들거림없음", "산뜻함", "밀림없음"]:
        w = tuple(json.loads(q("SELECT words FROM aspect_search_words WHERE aspect=%s", (f"v2:{a}",))[0][0]))
        pos = sorted(r for r, (g, s) in labels(a).items() if s == "positive")
        random.Random(SEED).shuffle(pos)
        out[a] = [{"id": r, "text": excerpt(texts[r], w, limit=200, ctx=60)} for r in pos[:20]]
    json.dump(out, open("eval/stage_logs/criteria7_samples.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__" and sys.argv[1] in ("stats", "samples"):
    {"stats": stats, "samples": samples}[sys.argv[1]]()


def samples_r3(path="eval/stage_logs/criteria7_r3_samples.json"):
    """3차(공통 규칙) 재판별 뒤: 기준마다 긍정 20 · 부정 20 (seed 1128) → stage_logs/criteria7_r3_samples.json"""
    texts = dict(q("SELECT id::text, content FROM reviews"))
    out = {}
    for a in C7:
        w = tuple(json.loads(q("SELECT words FROM aspect_search_words WHERE aspect=%s", (f"v2:{a}",))[0][0]))
        lab = labels(a)
        out[a] = {}
        for sent in ("positive", "negative"):
            ids = sorted(r for r, (g, s) in lab.items() if s == sent)
            random.Random(SEED).shuffle(ids)
            out[a][sent] = [{"id": r, "text": excerpt(texts[r], w, limit=300, ctx=90)} for r in ids[:20]]
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)


def flips(tag="#전"):
    """이전 라벨('{기준}#전' = 2차, '{기준}#3차' = 3차) → 지금 라벨 바뀐 수"""
    out = {}
    for a in C7:
        old = {r: s for r, (g, s) in labels(f"{a}{tag}", "review_aspects_v2_round1").items()}
        new = {r: s for r, (g, s) in labels(a).items()}
        from collections import Counter
        out[a] = {f"{o}→{n}": c for (o, n), c in Counter((old.get(r, "단어 없음"), new.get(r, "단어 없음"))
                                                     for r in set(old) | set(new)).items() if o != n}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__" and sys.argv[1] in ("samples_r3", "flips", "samples_r4", "flips_r4"):
    {"samples_r3": samples_r3, "flips": flips,
     "samples_r4": lambda: samples_r3("eval/stage_logs/criteria7_r4_samples.json"),
     "flips_r4": lambda: json.dump(flips("#3차"), open("eval/stage_logs/criteria7_r4_flips.json", "w"), ensure_ascii=False, indent=1)}[sys.argv[1]]()
