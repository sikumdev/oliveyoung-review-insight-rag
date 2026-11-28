"""
eval/verdict_distribution.py
비교 판정 분포: 30개 제품의 모든 쌍(435) × 기준마다 judge_stat의 우세 · 약간 우세 · 비슷 비율
    전환 전(product_stats_v1, 예전 8개 기준) 대 전환 뒤(product_stats, 기준 7개) — 11-28
    → stage_logs/verdict_distribution.json
"""
import itertools, json, sys
from collections import Counter
sys.path.insert(0, ".")
import rag.retriever as R
from graph.tools import judge_stat
from eval.relabel_compare import q

OLD = {"산뜻함": "fresh", "끈적임 없음": "non_sticky", "보습": "moisture", "순함": "mild", "백탁 없음": "no_whitecast",
       "밀림 없음": "no_pilling", "지속력": "longevity", "눈시림 없음": "no_eye_irritation"}
NEW = {"보습": "moisture", "발림성": "spreadability", "순함": "mild", "산뜻함": "fresh", "백탁 없음": "no_whitecast",
       "화장 궁합": "no_pilling", "번들거림 없음": "non_oily"}


def table(name):
    rows = q(f"SELECT * FROM {name}")
    cols = [d for d in [c for (c,) in q("SELECT column_name FROM information_schema.columns WHERE table_name=%s ORDER BY ordinal_position", (name,))]]
    return {r[cols.index("goods_no")]: dict(zip(cols, r)) for r in rows}


def dist(stats, crit):
    R._PRODUCT_STATS_CACHE = stats
    goods = sorted(stats)
    out, total = {}, Counter()
    for label, col in crit.items():
        c = Counter(judge_stat(col, list(p))["verdict"] for p in itertools.combinations(goods, 2))
        out[label] = {k: c.get(k, 0) for k in ("우세", "약간 우세", "비슷")}
        total += c
    n = sum(total.values())
    out["전체"] = {k: total.get(k, 0) for k in ("우세", "약간 우세", "비슷")}
    out["전체 비율"] = {k: round(100 * total.get(k, 0) / n, 1) for k in ("우세", "약간 우세", "비슷")}
    return out


res = {"before_8": dist(table("product_stats_v1"), OLD), "after_7": dist(table("product_stats"), NEW)}
R._PRODUCT_STATS_CACHE = None
json.dump(res, open("eval/stage_logs/verdict_distribution.json", "w"), ensure_ascii=False, indent=1)
for k, v in res.items():
    print(k)
    for c, d in v.items():
        print("  ", c, d)
