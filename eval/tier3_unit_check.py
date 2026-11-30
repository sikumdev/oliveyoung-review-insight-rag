"""
eval/tier3_unit_check.py
3층(검색 요약) 단위 시험 (11-30, 돈 안 드는 확인)
  - LLM · 임베딩은 부르면 바로 오류가 나게 막고 횟수를 셈
  - 3층의 LLM · 임베딩 세 함수(tier3.plan · filter_relevant · _semantic)는 가짜로 바꿔 끼움
    → 흐름(층 나누기, 3건 미만 처리, 표시 문구, 숫자 없음, AI 입력 = 화면 리뷰, 기록)만 봄. 실제 LLM 판단은 충전 뒤 eval/tier3_cases.json
    python eval/tier3_unit_check.py   → stage_logs/tier3_unit_check.json
"""
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, ".")
CALLS = {"llm": 0, "embedding": 0}


def _block(kind):
    def f(*a, **k):
        CALLS[kind] += 1
        raise RuntimeError(f"{kind} 호출 금지 (단위 시험)")
    return f


import rag.retriever as R  # noqa: E402
import graph.llm as L  # noqa: E402
R.get_query_embedding = _block("embedding")
L.get_llm = _block("llm")
L.get_judge_llm = _block("llm")
import langchain_openai  # noqa: E402
langchain_openai.ChatOpenAI.invoke = _block("llm")
langchain_openai.OpenAIEmbeddings.embed_query = _block("embedding")

from graph import tier3, tools, evidence  # noqa: E402

tier3.LOG_PATH = os.path.join(tempfile.mkdtemp(), "tier3_requests.jsonl")
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + str(detail)) if detail else "")


def fake_plan_factory(usable=True, topic="커버력", words=("커버", "가려", "잡티"), pos=("잘가려",), neg=("커버안", "안가려")):
    def fake(raw, question, product):
        return tier3.Tier3Plan(usable=usable, basis=raw, topic=topic, words=list(words), pos_words=list(pos),
                               neg_words=list(neg), exclude=[], pos_query="잡티가 잘 가려져요", neg_query="커버는 안 돼요")
    return fake


def fake_filter_factory(keep=None):
    """keep=None: '안 가려'·'커버 안'이 있으면 불만, 아니면 칭찬 (셋 중 하나는 무관) / keep=n: 앞 n개만 칭찬, 나머지 무관"""
    def fake(topic, texts):
        out = []
        for i, t in enumerate(texts):
            if keep is not None:
                out.append("칭찬" if i < keep else "무관")
            elif i % 3 == 2:
                out.append("무관")
            else:
                out.append("불만" if re.search(r"안\s*가려|커버\s*(는|가)?\s*안|커버력(이|은)?\s*(별로|약|없)", t) else "칭찬")
        return out
    return fake


def goods(word):
    c = R.get_conn().cursor()
    c.execute("SELECT goods_no, goods_name FROM products WHERE goods_name ILIKE %s ORDER BY goods_no LIMIT 1", (f"%{word}%",))
    return c.fetchone()


def main():
    # 1. 층 나누기 (LLM 없음)
    expect = {"커버": "3층", "다크닝": "3층", "각질 부각": "3층", "용기 쓰기 편해": "3층", "화장 지속 잘 돼": "2층",
              "배송 빨라": "안내", "가격 괜찮아": "안내", "향": "2층", "전성분 궁금": "안내", "SPF": "안내"}
    got = {k: tier3.layer_of(k) for k in expect}
    check("층 나누기 10개", all(got[k][0] == v for k, v in expect.items()), {k: list(v) for k, v in got.items()})

    # 2. 우연 일치: 제품 이름 낱말을 지우고 찾음
    check("우연 일치: 제품 이름 낱말을 지움", "닥터지" not in tier3.masked("닥터지 커버 좋아요", ["닥터지"]))

    g, name = goods("닥터지")
    tier3._semantic = lambda goods_no, q, k, ex: []     # 뜻 검색(임베딩)은 가짜로 — 단어 검색만 DB로

    # 3. plan이 usable=false → 안내, 리뷰를 찾지 않음
    tier3.plan = fake_plan_factory(usable=False, topic="배송")
    r = tier3.run("배송 빨라", "닥터지 배송 빨라?", g, name)
    check("usable=false → 안내 · 리뷰 안 찾음", r["layer"] == "안내" and r["candidates"] == 0, tier3.notice(r))

    # 4. 관련 리뷰 3건 이상 → 요약 (숫자 없음, 칭찬 · 불만 양쪽)
    #    닥터지 리뷰 195건에서 '커버'는 1건 · '잡티' 1건뿐이라(DB 확인), 흐름 시험에는 단어를 넓힌 가짜 plan을 씀
    tier3.plan = fake_plan_factory(words=("커버", "가려", "잡티", "톤보정", "모공", "톤업", "화사"))
    tier3.filter_relevant = fake_filter_factory()
    r = tier3.run("커버", "닥터지 커버 어때?", g, name)
    row = tier3.evidence_row(r)
    sides = {x["sentiment"] for x in row["visible"]}
    check("관련 3건 이상 → rare 아님", not r["rare"], f"후보 {r['candidates']} · 관련 {len(r['related'])}")
    check("보이는 리뷰에 칭찬 · 불만 (있으면 양쪽)", "positive" in sides, sorted(map(str, sides)))
    check("인용은 원문에 있는 문장", all(not x["quote"] or tier3.masked(x["quote"], []) in tier3.masked(
        next(rr["content"] for rr in r["related"] if rr["id"] == x["id"]), []) for x in row["visible"] + row["more"]))
    check("안내 문구 (숫자 없이 관련 리뷰 수)", "집계하지 않은 기준" in tier3.notice(r) and "%" not in tier3.notice(r), tier3.notice(r))

    # 5. 관련 2건 → rare (같은 넓힌 단어): 요약하지 않음 + 그 리뷰만
    tier3.filter_relevant = fake_filter_factory(keep=2)
    r2 = tier3.run("커버", "닥터지 커버 어때?", g, name)
    row2 = tier3.evidence_row(r2)
    check("관련 2건 → rare, 그 리뷰 전부 보임", r2["rare"] and len(row2["visible"]) == 2 and not row2["more"], tier3.notice(r2))

    # 6. summarize 전체 (3층만, 관련 충분): 숫자 없음 · 맨 위 안내 · AI 입력 = 화면
    tier3.filter_relevant = fake_filter_factory()
    tier3.plan = fake_plan_factory(words=("커버", "가려", "잡티", "톤보정", "모공", "톤업", "화사"))
    before = CALLS["llm"]
    out = tools.summarize(g, other_needs=["커버"], question="닥터지 커버 어때?")
    md, d = out["markdown"], out["data"]
    # 3층 칸 = "### …집계하지 않은 기준" 줄 + 그 아래 근거 줄("  - ")
    ls = md.splitlines()
    i0 = next((i for i, x in enumerate(ls) if "집계하지 않은 기준" in x and x.startswith("### ")), None)
    sec = "\n".join([ls[i0]] + list(__import__("itertools").takewhile(lambda x: x.startswith("  - "), ls[i0 + 1:]))) if i0 is not None else ""
    check("summarize 3층: 맨 위 안내가 3층 문구", out["notices"] and "집계하지 않은 기준" in out["notices"][0], out["notices"][:1])
    check("summarize 3층: 3층 줄에 숫자(%) 없음", "%" not in sec and "집계하지 않은 기준" in sec, sec.splitlines()[0] if sec else md[:200])
    screen = sorted(x["id"] for x in evidence.all_items({"rows": d["evidence"]["rows"], "low": d["evidence"]["low"]}))
    check("summarize 3층: AI 입력 = 화면 리뷰", sorted(str(x.metadata["id"]) for x in d["docs"]) == screen, f"{len(screen)}건")
    check("summarize 3층: 요약 문장 LLM은 1번 시도(막힘)", CALLS["llm"] - before == 1, CALLS["llm"] - before)
    check("summarize 3층: data.tier3", d["tier3"] and d["tier3"][0]["layer"] == "3층" and d["tier3"][0]["summarized"], d["tier3"])

    # 7. summarize 3층만 · 관련 2건 → 요약 문장 LLM 안 부름, 좋은 점 칸 없음
    tier3.filter_relevant = fake_filter_factory(keep=2)
    before = CALLS["llm"]
    out = tools.summarize(g, other_needs=["커버"], question="닥터지 커버 어때?")
    check("3층 관련 2건만: 요약 LLM 0번 · 좋은 점 없음", CALLS["llm"] == before and "좋은 점" not in out["markdown"]
          and "거의 이야기되지 않아요" in out["notices"][0], out["notices"][:1])

    # 8. 1층 맨 위 문구
    out = tools.summarize(g, needs=["백탁없음"], question="닥터지 백탁 어때?")
    check("1층: '리뷰 ○건을 세어 낸 숫자'", "세어 낸 숫자" in out["notices"][0], out["notices"][0])
    # 9. 2층 문구 (저장된 라벨만 — 판별할 리뷰가 남아 있으면 LLM을 부르다 막힘)
    out = tools.summarize(g, other_needs=["향"], question="닥터지 향 어때?")
    check("2층: '판별해 세어 낸 숫자'", any("판별해 세어 낸 숫자" in n for n in out["notices"]), out["notices"][:1])
    # 10. 안내로 갈 것 (가격 · 배송): 3층 LLM(plan)도 부르지 않음
    calls = {"plan": 0}
    orig = tier3.plan
    tier3.plan = lambda *a, **k: (calls.__setitem__("plan", calls["plan"] + 1), orig(*a, **k))[1]
    out = tools.summarize(g, other_needs=["배송 빨라", "가격 괜찮아"], question="닥터지 배송 빨라?")
    check("가격 · 배송 → 안내, plan 0번", calls["plan"] == 0 and sum("제품 정보" in n for n in out["notices"]) == 2,
          [n for n in out["notices"] if "제품 정보" in n])
    # 11. 기록
    lines = [json.loads(x) for x in open(tier3.LOG_PATH)]
    check("기록: 3층 요청마다 한 줄 (사용자 표현 · 단어 · 관련 수)", len(lines) >= 4 and all({"raw", "words", "related"} <= set(x) for x in lines),
          lines[-1])
    check("임베딩 호출 0", CALLS["embedding"] == 0, CALLS)
    json.dump({"results": RESULTS, "calls": CALLS}, open("eval/stage_logs/tier3_unit_check.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과 · 호출 {CALLS}")


if __name__ == "__main__":
    main()
