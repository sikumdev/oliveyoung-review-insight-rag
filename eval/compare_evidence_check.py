"""
eval/compare_evidence_check.py
비교 근거 리뷰 확인 (11-30, 돈 0) — graph.tools.compare 전체를 LLM · 임베딩을 막고 끝까지 돌림
  닥터지 vs 라운드랩 자작나무 수분: 기준 없음 / 백탁 / 향 / "지성인데"(기준 없음)
  확인: 고른 리뷰 id · 표시 · 보임 여부 · 사다리 칸, LLM 입력(= data.docs) = 화면 리뷰(evidence), 임베딩 0번
    python eval/compare_evidence_check.py   → stage_logs/compare_evidence_check.json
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
L.get_criteria_llm = _block("llm")
import langchain_openai  # noqa: E402
langchain_openai.ChatOpenAI.invoke = _block("llm")
langchain_openai.OpenAIEmbeddings.embed_query = _block("embedding")
import rag.instant as I  # noqa: E402
I.time.sleep = lambda s: None
from graph import tools  # noqa: E402

CASES = [
    {"q": "닥터지랑 라운드랩 자작나무 수분 비교해줘", "needs": [], "other": [], "skin": ""},
    {"q": "닥터지랑 라운드랩 자작나무 수분 백탁 비교해줘", "needs": ["백탁없음"], "other": [], "skin": ""},
    {"q": "닥터지랑 라운드랩 자작나무 수분 향 비교해줘", "needs": [], "other": ["향"], "skin": ""},
    {"q": "지성인데 닥터지랑 라운드랩 자작나무 수분 비교해줘", "needs": [], "other": [], "skin": "지성"},
]


def goods(sql_like):
    c = R.get_conn().cursor()
    c.execute("SELECT goods_no, goods_name FROM products WHERE goods_name ILIKE %s AND goods_name NOT ILIKE '%%톤업%%' "
              "ORDER BY goods_no LIMIT 1", (sql_like,))
    return c.fetchone()


def main():
    a, b = goods("%닥터지%"), goods("%라운드랩 자작나무 수분%")
    out = {"products": [a, b], "cases": []}
    for c in CASES:
        before = dict(CALLS)
        res = tools.compare([a[0], b[0]], needs=c["needs"], other_needs=c["other"], skin_type=c["skin"], question=c["q"])
        d = res["data"]
        table = []
        for r in d["evidence"]["rows"]:
            for g, cell in r["by_goods"].items():
                if cell["skip"]:
                    table.append({"줄": r["axis"], "제품": g, "보임": None, "표시": cell["skip"]})
                for part in ("visible", "more"):
                    for it in cell[part]:
                        table.append({"줄": r["axis"], "제품": g, "보임": part == "visible", "id": it["id"],
                                      "표시": {"positive": "칭찬", "negative": "불만"}.get(it["sentiment"], "언급"),
                                      "별점": it["score"], "쓴 사람": it["who"], "사다리": it["level"],
                                      "rare": cell["rare"], "인용": it["quote"]})
        screen = sorted(t["id"] for t in table if t.get("id"))
        docs = sorted(str(x.metadata["id"]) for x in d["docs"])
        out["cases"].append({"q": c["q"], "rows": [(x["axis"], x["verdict"], x.get("winner_name")) for x in d["rows"]],
                             "table": table, "ai_input_eq_screen": screen == docs, "n_reviews": len(screen),
                             "notices": res["notices"], "calls": {k: CALLS[k] - before[k] for k in CALLS},
                             "markdown_has_evidence": "🧾 근거 리뷰" in res["markdown"]})
        print(f"\n## {c['q']} — 줄 {[(x[0], x[1]) for x in out['cases'][-1]['rows']]} · 리뷰 {len(screen)}건 · "
              f"LLM 입력=화면 {screen == docs} · 호출 {out['cases'][-1]['calls']}")
        for n in res["notices"]:
            print("   ℹ️", n)
        for t in table:
            if t.get("id"):
                print(f"   {'보임' if t['보임'] else '접힘'} | {t['줄']:<6} | {t['제품']} | {t['표시']} | {t['id']:>5} | "
                      f"⭐{t['별점']} | {t['쓴 사람']:<8} | {t['사다리']:<8} | {t['인용'][:50]}")
            else:
                print(f"   ---- | {t['줄']} | {t['제품']} | {t['표시']}")
    out["calls"] = CALLS
    json.dump(out, open("eval/stage_logs/compare_evidence_check.json", "w"), ensure_ascii=False, indent=1, default=str)
    print("\n호출:", CALLS)


if __name__ == "__main__":
    main()
