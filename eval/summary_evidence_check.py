"""
eval/summary_evidence_check.py
요약 근거 리뷰 확인 (11-30, 돈 안 드는 확인) — 근거 리뷰를 고르는 함수(graph.tools.summary_evidence)만 따로 부름
  - LLM · 임베딩을 부르면 바로 오류가 나게 막고, 부른 횟수를 셈 (0이어야 함)
  - 질문 해석(intake)은 LLM이라 부르지 않고, 질문마다 조건을 손으로 넣음 (아래 CASES)
  - 즉석 판별 '향'은 저장된 라벨(review_aspects_extra)로만 셈. 저장 안 된 리뷰가 있으면 그 수를 적음
    (실제 요약에서는 그 리뷰를 LLM으로 판별한 뒤 고름)
    python eval/summary_evidence_check.py   → stage_logs/summary_evidence_check.json
"""
import json
import sys

sys.path.insert(0, ".")

CALLS = {"llm": 0, "embedding": 0}


def _block(kind):
    def f(*a, **k):
        CALLS[kind] += 1
        raise RuntimeError(f"{kind} 호출 금지 (확인 스크립트)")
    return f


import rag.retriever as R  # noqa: E402
import graph.llm as L  # noqa: E402
R.get_query_embedding = _block("embedding")
L.get_llm = _block("llm")
L.get_judge_llm = _block("llm")
import langchain_openai  # noqa: E402
langchain_openai.ChatOpenAI.invoke = _block("llm")
langchain_openai.OpenAIEmbeddings.embed_query = _block("embedding")
langchain_openai.OpenAIEmbeddings.embed_documents = _block("embedding")

from graph import tools  # noqa: E402
from graph.needs_lexicon import NEEDS  # noqa: E402
from rag.instant import matching_reviews, _judged  # noqa: E402

CASES = [
    {"q": "닥터지 어때?", "skin_type": "", "needs": [], "instant": []},
    {"q": "지성인데 닥터지 어때?", "skin_type": "지성", "needs": [], "instant": []},
    {"q": "닥터지 백탁 어때?", "skin_type": "", "needs": ["백탁없음"], "instant": []},
    {"q": "닥터지 향 어때?", "skin_type": "", "needs": [], "instant": ["향"]},
]


def goods_of(word):
    rows = R.get_conn().cursor()
    rows.execute("SELECT goods_no, goods_name FROM products WHERE goods_name ILIKE %s ORDER BY goods_no", (f"%{word}%",))
    return rows.fetchall()


def stored_pg(cat, g):
    rs = matching_reviews(cat, [g])
    lab = _judged(cat, [r["id"] for r in rs])
    pos = sum(lab.get(r["id"]) == "positive" for r in rs)
    mention = sum(lab.get(r["id"]) in ("positive", "negative") for r in rs)
    return {"pos": pos, "mention": mention, "word_reviews": len(rs)}, sum(r["id"] not in lab for r in rs)


def main():
    prods = goods_of("닥터지")
    g, name = prods[0]
    out = {"product": {"goods_no": g, "name": name, "candidates": prods}, "cases": []}
    for c in CASES:
        ladder, counts, level = tools.summary_level(g, c["skin_type"], "")
        rest = [m for m in (tools.metric(g, x.key) for x in NEEDS) if m["need"] not in c["needs"] and m["pos"] is not None]
        rest.sort(key=lambda m: -m["mention"])
        focus = [tools.metric(g, n) for n in c["needs"]]
        ipg, unjudged = {}, {}
        for cat in c["instant"]:
            ipg[cat], unjudged[cat] = stored_pg(cat, g)
        ev, crit = tools.summary_evidence(g, ladder, level[2], c["needs"], ipg, focus + rest)
        table = []
        for row in ev["rows"]:
            for part in ("visible", "more"):
                for it in row[part]:
                    table.append({"표시": f"{row['label']} " + {"positive": "칭찬", "negative": "불만"}.get(it["sentiment"], "-"),
                                  "보임": part == "visible", "id": it["id"], "별점": it["score"], "쓴 사람": it["who"],
                                  "사다리": it["level"], "인용": it["quote"]})
        for part in ("visible", "more"):
            for it in ev["low"][part]:
                table.append({"표시": "별점 3점 이하" + (f" · {it['criterion']} 불만" if it["criterion"] else ""),
                              "보임": part == "visible", "id": it["id"], "별점": it["score"], "쓴 사람": it["who"],
                              "사다리": it["level"], "인용": it["quote"]})
        docs = __import__("graph.evidence", fromlist=["x"]).to_docs(ev, {x["key"]: x["label"] for x in crit})
        out["cases"].append({"q": c["q"], "condition": level[2], "counts": counts, "criteria": crit,
                             "instant_stored": ipg, "instant_unjudged": unjudged, "rows": table,
                             "llm_docs_ids": [d.metadata["id"] for d in docs],
                             "same_as_screen": sorted(d.metadata["id"] for d in docs) == sorted(t["id"] for t in table)})
    out["calls"] = CALLS
    json.dump(out, open("eval/stage_logs/summary_evidence_check.json", "w"), ensure_ascii=False, indent=1, default=str)
    for c in out["cases"]:
        print(f"\n## {c['q']} — 조건 {c['condition']} · 고른 리뷰 {len(c['rows'])}건 · LLM 입력=화면 {c['same_as_screen']}")
        if c["instant_stored"]:
            print("   즉석 판별(저장분):", c["instant_stored"], "저장 안 된 리뷰:", c["instant_unjudged"])
        for t in c["rows"]:
            print(f"   {'보임' if t['보임'] else '접힘'} | {t['표시']:<16} | {t['id']:>6} | ⭐{t['별점']} | {t['쓴 사람']:<8} | {t['사다리']:<10} | {t['인용'][:60]}")
    print("\n호출:", CALLS)


if __name__ == "__main__":
    main()
