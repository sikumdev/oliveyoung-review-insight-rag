"""
eval/instant_check.py
10단계 확인
  ① 이미 라벨이 있는 기준(백탁 없음, 보습)을 새 기준처럼 즉석 판별 → product_stats와 비교 (긍정률 차이, 제품 순위 상관)
  ② 질문 4개: 결과 · 판별한 리뷰 수 · 걸린 시간 (처음 / 저장 후 두 번째)
  ③ 톤업 피부톤 묶음(쿨 · 웜 · 뉴트럴) 반쪽 검증: 리뷰를 무작위 반씩 30번 나눠, 제품 평균을 뺀 묶음 고유 차이의 상관
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.graph_runner import run_turns, warm_up  # noqa: E402


def spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x)
        for k, i in enumerate(o):
            r[i] = k
        return r
    ra, rb = rank(a), rank(b)
    return pearson(ra, rb)


def pearson(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else 0.0


def check_known():
    from rag.instant import judge
    from rag.retriever import load_product_stats
    ps = load_product_stats()
    goods = list(ps)
    out = []
    for label, col in (("백탁 없음(검증)", "no_whitecast"), ("보습(검증)", "moisture")):
        r = judge(label, goods)
        a, b, diffs = [], [], []
        for g in goods:
            v = r["per_goods"][g]
            if v["mention"] >= 10 and ps[g].get(f"{col}_pos") is not None and ps[g][f"{col}_mention"] >= 10:
                x, y = v["pos"] / v["mention"], ps[g][f"{col}_pos"]
                a.append(x); b.append(y); diffs.append(abs(x - y))
        out.append({"기준": label, "단어가 든 리뷰": r["reviews"], "비교한 제품": len(a),
                    "긍정률 차이 평균(%p)": round(statistics.mean(diffs) * 100, 1),
                    "긍정률 차이 최대(%p)": round(max(diffs) * 100, 1),
                    "제품 순위 상관(스피어만)": round(spearman(a, b), 2), "걸린 시간(s)": r["seconds"]})
        print(out[-1], flush=True)
    return out


def check_questions():
    from langgraph.checkpoint.memory import MemorySaver
    from graph.main_graph import build_graph
    g = build_graph(MemorySaver())
    qs = ["지성인데 피지 조절 잘 되는 선크림 추천해줘", "지성인데 향 없는 선크림 추천해줘",
          "달바 핑크 톤업이랑 라운드랩 자작나무 수분 선크림 흡수력 비교해줘", "달바 핑크 톤업이랑 라운드랩 자작나무 수분 선크림 향 비교해줘"]
    out = []
    for q in qs:
        for attempt in ("처음", "두 번째"):
            t = run_turns(g, [q])[-1]
            d = (t["values"].get("tool_result") or {}).get("data") or {}
            inst = d.get("instant") or {}
            head = ""
            if d.get("tool") == "recommend":
                head = " / ".join(f"{it['rank']}.{it['name'][:12]} " + " ".join(
                    f"{m['label']} {'' if m['pos'] is None else int(m['pos'] * 100)}%·{m['mention']}건" for m in it["metrics"]) for it in d["items"][:3])
            elif d.get("tool") == "compare":
                head = " / ".join(f"{r['axis']}: {' vs '.join(r['cells'])} → {r['verdict']} {r.get('winner_name', '')}" for r in d["rows"])
            out.append({"질문": q, "실행": attempt, "결과": head, "판별 리뷰": {k: (v["reviews"], v["judged_now"]) for k, v in inst.items()},
                        "걸린 시간(s)": t["seconds"]})
            print(out[-1], flush=True)
    return out


def check_tone_split(runs: int = 30, seed: int = 7):
    """
    톤업 (제품 × 피부톤 묶음) 긍정률 반쪽 검증 (06_로직-재검토.md에서 피부타입에 쓴 방법)
    리뷰를 무작위로 반씩 나눠 각 반에서 묶음 긍정률 − 그 제품 전체 긍정률(묶음 고유 차이)을 구하고, 두 반의 상관
    + 비교용: 제품 간 차이(제품 긍정률 − 전체 평균)의 반쪽 상관
    """
    from rag.instant import TONE_GROUPS
    from rag.retriever import get_conn
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("""SELECT x.goods_no, r.skin_tone, x.sentiment FROM review_aspects_extra x
                       JOIN reviews r ON r.id::text = x.review_id
                       WHERE x.aspect = '톤업' AND x.sentiment IN ('positive','negative')""")
        rows = cur.fetchall()
    conn.close()
    grp_of = {c: k for k, cs in TONE_GROUPS.items() for c in cs}
    rows = [(g, grp_of.get(t), s == "positive") for g, t, s in rows if grp_of.get(t)]
    rng = random.Random(seed)
    tone_r, prod_r, cells = [], [], []
    for _ in range(runs):
        idx = list(range(len(rows))); rng.shuffle(idx)
        halves = [set(idx[: len(idx) // 2]), set(idx[len(idx) // 2:])]
        stats = []
        for h in halves:
            by, prod = {}, {}
            for i in h:
                g, grp, pos = rows[i]
                by.setdefault((g, grp), []).append(pos); prod.setdefault(g, []).append(pos)
            stats.append((by, prod))
        (b1, p1), (b2, p2) = stats
        keys = [k for k in b1 if k in b2 and len(b1[k]) >= 5 and len(b2[k]) >= 5]
        allp = statistics.mean(x for v in p1.values() for x in v)
        d1 = [statistics.mean(b1[k]) - statistics.mean(p1[k[0]]) for k in keys]
        d2 = [statistics.mean(b2[k]) - statistics.mean(p2[k[0]]) for k in keys]
        tone_r.append(pearson(d1, d2) if len(keys) > 2 else 0)
        gs = [g for g in p1 if g in p2 and len(p1[g]) >= 10 and len(p2[g]) >= 10]
        prod_r.append(pearson([statistics.mean(p1[g]) - allp for g in gs], [statistics.mean(p2[g]) - allp for g in gs]))
        cells.append(len(keys))
    res = {"판별된 톤업 리뷰(피부톤 있음)": len(rows), "반복": runs,
           "묶음 고유 차이 상관 평균": round(statistics.mean(tone_r), 2),
           "묶음 고유 차이 상관 범위": [round(min(tone_r), 2), round(max(tone_r), 2)],
           "제품 간 차이 상관 평균": round(statistics.mean(prod_r), 2),
           "비교한 칸 수(평균)": round(statistics.mean(cells), 1)}
    print(res, flush=True)
    return res


if __name__ == "__main__":
    warm_up()
    t0 = time.time()
    out = {"known": check_known(), "questions": check_questions()}
    # 톤업 판별 (30개 제품 전부) 뒤 반쪽 검증
    from rag.instant import judge
    from rag.retriever import load_product_stats
    tj = judge("톤업", list(load_product_stats()))
    print({"톤업 판별": tj["reviews"], "새로": tj["judged_now"], "s": tj["seconds"]}, flush=True)
    out["tone_split"] = check_tone_split()
    json.dump(out, open(ROOT / "eval" / "instant_check.json", "w"), ensure_ascii=False, indent=1)
    print(f"걸린 시간 {time.time() - t0:.0f}s")
