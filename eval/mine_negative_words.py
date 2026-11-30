"""
eval/mine_negative_words.py
7개 기준의 '불만 쪽 표현 가족' 뽑기 (11-30 시험 문제 3 · 사용자 결정, 돈 0 · DB 읽기만)
  출처: reviews 표의 7개 기준 라벨 열(v2 라벨) — 그 기준이 negative인 리뷰 vs 전체 리뷰
  낱말: 공백으로 나눈 낱말에서 끝 조사 · 문장부호를 뗀 꼴(2글자 이상)의 앞 2~3글자 줄기
  고르기: 불만 리뷰에서 5건 이상 · 불만 리뷰 비율 ÷ 전체 비율(lift) 3 이상, lift × 건수 순 상위 8 → 사람이 읽고 기준마다 3~5개
    python eval/mine_negative_words.py   → stage_logs/negative_words.json
"""
import json
import re
import sys
from collections import Counter

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env")
from rag.retriever import get_conn  # noqa: E402
from graph.needs_lexicon import NEEDS  # noqa: E402

JOSA = re.compile(r"(이랑|에서|으로|이|가|은|는|을|를|도|만|랑|로|의|에|요|고|서|며|지만|는데)$")
SQL = "SELECT content, {col} FROM reviews"


def stems(text):
    out = set()
    for w in re.findall(r"[가-힣]+", text or ""):
        w = JOSA.sub("", w)
        for k in (2, 3):
            if len(w) >= k:
                out.add(w[:k])
    return out


def main():
    conn = get_conn()
    res = {}
    with conn.cursor() as cur:
        for n in NEEDS:
            cur.execute(SQL.format(col=n.stat))
            rows = cur.fetchall()
            allc, negc = Counter(), Counter()
            neg_n = 0
            for content, lab in rows:
                st = stems(content)
                allc.update(st)
                if lab == "negative":
                    negc.update(st)
                    neg_n += 1
            total = len(rows)
            cand = []
            for w, c in negc.items():
                if c < 5:
                    continue
                lift = (c / neg_n) / (allc[w] / total)
                if lift >= 3:
                    cand.append({"stem": w, "neg_reviews": c, "all_reviews": allc[w], "lift": round(lift, 1)})
            cand.sort(key=lambda x: -(x["lift"] * x["neg_reviews"]))
            res[n.key] = {"label": n.label, "neg_reviews_total": neg_n, "all_reviews": total, "top": cand[:8]}
            print(n.label, neg_n, [(x["stem"], x["neg_reviews"], x["lift"]) for x in cand[:8]], flush=True)
    conn.close()
    json.dump({"source": "reviews 표 7개 기준 라벨 열, " + SQL.format(col="{기준 열}"), "rule": "불만 리뷰 5건 이상 · lift 3 이상, lift × 건수 순",
               "criteria": res}, open("eval/stage_logs/negative_words.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
