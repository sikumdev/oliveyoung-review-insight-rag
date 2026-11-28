"""
eval/relabel_compare.py
A안 1단계 비교 (2026-11-28): 기존 라벨(reviews 컬럼 · product_stats) 대 새 라벨(review_aspects_v2)
아무것도 바꾸지 않는다 — 새 라벨 숫자는 메모리 안에서만 함수(rank_products)에 넘겨 본다.

    python eval/relabel_compare.py samples   # 읽을 표본 만들기 → stage_logs/relabel_v2_samples.json
    python eval/relabel_compare.py stats     # 표 숫자 → stage_logs/relabel_v2_stats.json
"""
import itertools
import json
import random
import statistics
import sys

sys.path.insert(0, ".")
from rag.retriever import get_conn  # noqa: E402
from graph.needs_lexicon import NEEDS, NEEDS_BY_KEY  # noqa: E402
from graph.needs import compact  # noqa: E402
from graph.review_text import excerpt  # noqa: E402

SEED = 1128
N_POS = {"지속력": 50}
TABLE = "review_aspects_v2"


def q(sql, params=()):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    finally:
        conn.close()


def words_of(aspect):
    (w,) = q("SELECT words FROM aspect_search_words WHERE aspect = %s", (f"v2:{aspect}",))[0]
    return json.loads(w)


def samples():
    texts = dict(q("SELECT id::text, content FROM reviews"))
    out = {}
    for n in NEEDS:
        a = n.key
        words = words_of(a)
        lab = q(f"SELECT review_id, sentiment FROM {TABLE} WHERE aspect = %s ORDER BY review_id", (a,))
        pos = [r for r, s in lab if s == "positive"]
        neg = [r for r, s in lab if s == "negative"]
        rnd = random.Random(SEED)
        rnd.shuffle(pos); rnd.shuffle(neg)
        no_word = sorted(i for i, t in texts.items() if not any(w in compact(t or "") for w in words))
        rnd.shuffle(no_word)
        cut = lambda ids, k: [{"id": i, "text": excerpt(texts[i], tuple(words), limit=400)} for i in ids[:k]]
        out[a] = {"desc": n.description, "positive": cut(pos, N_POS.get(a, 20)), "negative": cut(neg, 10),
                  "no_word": [{"id": i, "text": " ".join((texts[i] or "").split())} for i in no_word[:20]]}
    json.dump(out, open("eval/stage_logs/relabel_v2_samples.json", "w"), ensure_ascii=False, indent=1)
    print({a: (len(v["positive"]), len(v["negative"]), len(v["no_word"])) for a, v in out.items()})


def spearman(a, b):
    ks = list(a)
    ra = {k: r for r, k in enumerate(sorted(ks, key=lambda k: a[k]))}
    rb = {k: r for r, k in enumerate(sorted(ks, key=lambda k: b[k]))}
    xa, xb = [ra[k] for k in ks], [rb[k] for k in ks]
    ma, mb = statistics.mean(xa), statistics.mean(xb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(xa, xb))
    return cov / ((sum((x - ma) ** 2 for x in xa) * sum((y - mb) ** 2 for y in xb)) ** 0.5 or 1)


def stats():
    import rag.retriever as R
    old_rows = {g: dict(v) for g, v in R.load_product_stats().items()}
    goods = sorted(old_rows)
    new_rows = {g: dict(v) for g, v in old_rows.items()}
    res = {"aspects": {}}
    for n in NEEDS:
        a, st = n.key, n.stat
        lab = q(f"SELECT goods_no, sentiment, count(*) FROM {TABLE} WHERE aspect = %s GROUP BY 1, 2", (a,))
        per = {g: {"positive": 0, "negative": 0, "none": 0} for g in goods}
        for g, s, c in lab:
            per.setdefault(g, {"positive": 0, "negative": 0, "none": 0})[s] = c
        tot = {s: sum(p[s] for p in per.values()) for s in ("positive", "negative", "none")}
        (old_pos, old_neg), = q(f"SELECT count(*) FILTER (WHERE {st}='positive'), count(*) FILTER (WHERE {st}='negative') FROM reviews")
        for g in goods:
            m = per[g]["positive"] + per[g]["negative"]
            new_rows[g][f"{st}_mention"] = m
            new_rows[g][f"{st}_pos"] = (per[g]["positive"] / m) if m else None
        old_sm = R.smoothed_rates(st, list(old_rows.values()))
        new_sm = R.smoothed_rates(st, list(new_rows.values()))
        new_m = tot["positive"] + tot["negative"]
        res["aspects"][a] = {
            "word_reviews": sum(tot.values()), "new": tot,
            "old_mention": old_pos + old_neg, "old_pos_rate": round(old_pos / max(old_pos + old_neg, 1), 3),
            "new_mention": new_m, "new_pos_rate": round(tot["positive"] / max(new_m, 1), 3),
            "few_old": sum(1 for g in goods if (old_rows[g].get(f"{st}_mention") or 0) < 5),
            "few_new": sum(1 for g in goods if new_rows[g][f"{st}_mention"] < 5),
            "rank_corr": round(spearman({g: old_sm[g]["p"] for g in goods}, {g: new_sm[g]["p"] for g in goods}), 2),
        }
    # 기존 점검에서 '맞음'이었던 리뷰가 새 라벨에서 positive인지
    old_sample = json.load(open("eval/stage_logs/label_audit_sample.json"))
    judged = json.load(open("eval/stage_logs/label_audit_judged.json"))
    for a in res["aspects"]:
        ids = [old_sample[a]["sample"][i - 1]["id"] for i in judged[a]]
        lab = dict(q(f"SELECT review_id, sentiment FROM {TABLE} WHERE aspect = %s AND review_id = ANY(%s)", (a, [str(i) for i in ids])))
        res["aspects"][a]["old_correct_kept"] = [sum(1 for i in ids if lab.get(str(i)) == "positive"), len(ids),
                                                 {s: sum(1 for i in ids if lab.get(str(i), "단어 없음") == s) for s in ("positive", "negative", "none", "단어 없음")}]

    # 순위: 기존 대 새 (새 값은 캐시에만 넣어 함수에 넘김 — DB는 그대로)
    names = {g: n for g, n in q("SELECT goods_no, goods_name FROM products")}
    short = lambda g: names.get(g, g)[:18]

    def ranks(rows):
        R._PRODUCT_STATS_CACHE = rows
        keys = [n.key for n in NEEDS]
        combos = [[]] + [[k] for k in keys] + [list(c) for c in itertools.combinations(keys, 2)]
        top1 = {}
        for c in combos:
            g = R.rank_products(c)[0][0]
            top1[short(g)] = top1.get(short(g), 0) + 1
        singles = {k: [short(g) for g, _ in R.rank_products([k])[:5]] for k in keys}
        return {"combos": len(combos), "top1": dict(sorted(top1.items(), key=lambda x: -x[1])), "singles": singles}

    res["rank_old"] = ranks(old_rows)
    res["rank_new"] = ranks(new_rows)
    R._PRODUCT_STATS_CACHE = None
    json.dump(res, open("eval/stage_logs/relabel_v2_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"samples": samples, "stats": stats}[sys.argv[1]]()
