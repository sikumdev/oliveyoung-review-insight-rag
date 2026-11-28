"""
eval/relabel_round2.py
2차 보강(지속력 · 밀림 · 보습) 전 → 후 비교 (11-28). 1차 = review_aspects_v2_round1 · 'v2r1:' 검색 단어
    python eval/relabel_round2.py samples   → stage_logs/relabel_round2_samples.json (읽을 표본)
    python eval/relabel_round2.py stats     → stage_logs/relabel_round2_stats.json
"""
import json, random, sys
sys.path.insert(0, ".")
from eval.relabel_compare import q
from graph.needs import compact
from graph.review_text import excerpt
from graph.needs_lexicon import NEEDS_BY_KEY

A = ["지속력", "밀림없음", "보습"]
SEED = 1128


def words(key):
    return json.loads(q("SELECT words FROM aspect_search_words WHERE aspect = %s", (key,))[0][0])


def labels(table, a):
    return dict(q(f"SELECT review_id, sentiment FROM {table} WHERE aspect = %s", (a,)))


def samples():
    texts = dict(q("SELECT id::text, content FROM reviews"))
    out = {}
    for a in A:
        w2, r1, r2 = tuple(words(f"v2:{a}")), labels("review_aspects_v2_round1", a), labels("review_aspects_v2", a)
        rnd = random.Random(SEED)
        pos2 = sorted(i for i, s in r2.items() if s == "positive"); rnd.shuffle(pos2)
        new_pos = sorted(i for i, s in r2.items() if s == "positive" and i not in r1); rnd.shuffle(new_pos)
        no_word = sorted(i for i, t in texts.items() if not any(x in compact(t or "") for x in w2)); rnd.shuffle(no_word)
        cut = lambda ids, k, lim=220: [{"id": i, "text": excerpt(texts[i], w2, limit=lim, ctx=70)} for i in ids[:k]]
        out[a] = {"positive_all": cut(pos2, 50 if a == "지속력" else 0), "positive_new": cut(new_pos, 20),
                  "no_word": [{"id": i, "text": " ".join(texts[i].split())[:300]} for i in no_word[:20]]}
    json.dump(out, open("eval/stage_logs/relabel_round2_samples.json", "w"), ensure_ascii=False, indent=1)


def stats():
    goods = [g for (g,) in q("SELECT goods_no FROM product_stats")]
    old_sample = json.load(open("eval/stage_logs/label_audit_sample.json"))
    judged = json.load(open("eval/stage_logs/label_audit_judged.json"))
    res = {}
    for a in A:
        r = {}
        for tag, table in (("round1", "review_aspects_v2_round1"), ("round2", "review_aspects_v2")):
            lab = labels(table, a)
            per = {g: [0, 0] for g in goods}
            for g, s, c in q(f"SELECT goods_no, sentiment, count(*) FROM {table} WHERE aspect=%s AND sentiment<>'none' GROUP BY 1,2", (a,)):
                per[g][0 if s == "positive" else 1] += c
            pos = sum(v[0] for v in per.values()); neg = sum(v[1] for v in per.values())
            ids = [str(old_sample[a]["sample"][i - 1]["id"]) for i in judged[a]]
            r[tag] = {"word_reviews": len(lab), "positive": pos, "negative": neg,
                      "none": sum(1 for s in lab.values() if s == "none"),
                      "mention": pos + neg, "pos_rate": round(pos / max(pos + neg, 1), 3),
                      "few": sum(1 for v in per.values() if v[0] + v[1] < 5),
                      "old_correct_kept": [sum(1 for i in ids if lab.get(i) == "positive"), len(ids)]}
        r1 = labels("review_aspects_v2_round1", a)
        r["new_reviews"] = sum(1 for i in labels("review_aspects_v2", a) if i not in r1)
        r["new_positive"] = sum(1 for i, s in labels("review_aspects_v2", a).items() if s == "positive" and i not in r1)
        r["words_added"] = [w for w in words(f"v2:{a}") if w not in words(f"v2r1:{a}")]
        res[a] = r
    json.dump(res, open("eval/stage_logs/relabel_round2_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"samples": samples, "stats": stats}[sys.argv[1]]()
