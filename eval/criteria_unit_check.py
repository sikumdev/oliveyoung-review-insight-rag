"""
eval/criteria_unit_check.py
7개 밖 기준 한 길 · 기준 만들기 도구 단위 시험 (11-30, 돈 0)
  - LLM · 임베딩은 부르면 바로 오류가 나게 막고 횟수를 셈. 기준 만들기의 LLM 두 함수(draft_llm · fix_llm)는 가짜로 바꿔 끼움
  - 저장소는 시험용 테이블(criteria_defs_unittest)을 쓰고 끝나면 지움. 시험용 판별 라벨(aspect 'ai:시험…')도 끝나면 지움
  확인: 층 나누기 / 도구 흐름(통과 → 저장 · 문제 → 고침 → 2번에서 멈춤 → 단어 빼기 · 단어가 안 남으면 못 셈 ·
        저장분 재사용 · 비슷한 말이면 기존 기준 · 버전 올림) / 실패 묶음 미저장 / 판정 문턱(5 · AI 10) / 평균 표시 / 표시 2종
    python eval/criteria_unit_check.py   → stage_logs/criteria_unit_check.json
"""
import json
import sys

sys.path.insert(0, ".")
CALLS = {"llm": 0, "embedding": 0, "draft": 0, "fix": 0}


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
L.get_criteria_llm = _block("llm")
import langchain_openai  # noqa: E402
langchain_openai.ChatOpenAI.invoke = _block("llm")
langchain_openai.OpenAIEmbeddings.embed_query = _block("embedding")

import rag.instant as I  # noqa: E402
I.time.sleep = lambda s: None                     # 실패 재시도 대기 없앰
from graph import criteria as C, criteria_builder as B, tools  # noqa: E402

C.TABLE = "criteria_defs_unittest"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + str(detail)) if detail else "")


def draft(**kw):
    base = dict(usable=True, same_as="", name="다크닝시험", pos_words=["다크닝없"], neg_words=["다크닝"],
                exclude=[], desc_pos="시간이 지나도 얼굴이 어두워지지 않는다", desc_neg="시간이 지나면 얼굴이 어두워진다(다크닝)",
                desc_none="다크닝 얘기가 아님", anchors=["다크닝"])
    base.update(kw)
    if "anchors" not in kw and ("pos_words" in kw or "neg_words" in kw):
        # 11-30 결정 6: 주제어 필수 — 단어를 바꾼 가짜 초안은 칭찬 쪽 첫 단어를 주제어로 (따로 시험하는 곳은 직접 넘김)
        base["anchors"] = (base["pos_words"] or base["neg_words"])[:1]
    return B.CriterionDraft(**base)


# 11-30: 코드 검사에 '30개 제품 리뷰에서 0건' 규칙이 생겨, 가짜 기준의 단어도 실제 리뷰에 있는 단어로 씀
def fake_draft(d):
    def f(raw, question, products, existing, skip=""):
        CALLS["draft"] += 1
        return d, "test:draft"
    return f


def fake_fix(seq):
    """seq: 고칠 때마다 돌려줄 (pos, neg) 목록"""
    it = iter(seq)

    def f(dr, ch, skip=""):
        CALLS["fix"] += 1
        pos, neg = next(it)
        return B.WordsFix(pos_words=pos, neg_words=neg, exclude=[]), "test:fix"
    return f


def sql(q, p=()):
    conn = R.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(q, p)
            out = cur.fetchall() if cur.description else None
        conn.commit()
        return out
    finally:
        conn.close()


def main():
    C.REUSE_LOG = "eval/stage_logs/criteria_reuse_unit.jsonl"     # 11-30: 재사용 기록은 운영 로그(logs/)와 다른 파일에
    sql(f"DROP TABLE IF EXISTS {C.TABLE}")
    # 1. 층 나누기 (LLM 없음)
    exp = {"촉촉한": "7개", "향": "저장", "지속력": "저장", "가격": "안내", "배송 빨라": "안내", "전성분 궁금": "안내", "다크닝시험": "처음"}
    got = {k: C.resolve(k)["layer"] for k in exp}
    check("층 나누기 7개", got == exp, got)

    # 2-a. 통과 → 저장
    B.draft_llm, B.fix_llm = fake_draft(draft()), fake_fix([])
    r = B.build("다크닝시험", "유이크 다크닝시험 있어?", [])
    check("깨끗한 묶음 → 바로 저장 (고침 0)", r["status"] == "saved" and r["fixes"] == 0 and CALLS["fix"] == 0, r["status"])
    d = C.find_saved("다크닝시험")
    check("저장 칸: 단어 · 설명 · 고친 횟수 · 시각 · 프롬프트 · 모델 · 버전",
          d and d["version"] == 1 and d["prompt_ref"] == "test:draft" and d["model"] and d["created_at"] and d["desc_neg"],
          {k: d[k] for k in ("key", "version", "fix_count", "prompt_ref", "model")} if d else None)
    n0 = CALLS["draft"]
    r2 = B.build("다크닝시험", "", [])
    check("저장분 재사용: 다시 만들지 않음 (LLM 0번)", r2["status"] == "exists" and CALLS["draft"] == n0, r2["status"])
    check("비슷한 말: '다크닝시험 있어' → 저장된 기준", C.resolve("다크닝시험 있어")["layer"] == "저장")

    # 2-b. 문제 → 고침 1번 → 통과
    B.draft_llm = fake_draft(draft(name="광채시험", pos_words=["광채", "촉촉"], neg_words=["번들"]))
    B.fix_llm = fake_fix([(["광채", "광채나"], [])])     # 11-30 결정 6: 고친 단어도 주제어('광채')를 품은 말
    r = B.build("광채시험", "", [])
    check("7개 단어 겹침('촉촉' · '번들') → 고침 1번 → 저장", r["status"] == "saved" and r["fixes"] == 1, r.get("history", [])[-1:])

    # 2-c. 2번 고쳐도 문제 → 멈춤 → 코드가 걸린 단어를 뺌
    B.draft_llm = fake_draft(draft(name="잡티시험", pos_words=["잡티", "촉촉"], neg_words=["건조"]))
    B.fix_llm = fake_fix([(["잡티", "촉촉"], ["건조"]), (["잡티", "촉촉"], ["건조"])])
    nf = CALLS["fix"]
    r = B.build("잡티시험", "", [])
    dd = C.find_saved("잡티시험")
    check("2번 고쳐도 걸림 → 멈춤(고침 2번) → 걸린 단어 빼고 저장",
          r["status"] == "saved" and r["fixes"] == 2 and CALLS["fix"] - nf == 2 and dd and dd["pos_words"] == ["잡티"]
          and set(dd["dropped"]) == {"촉촉", "건조"}, {"dropped": dd and dd["dropped"]})

    # 2-d. 단어가 하나도 안 남음 → 저장 안 함 + 안내
    B.draft_llm = fake_draft(draft(name="안됨시험", pos_words=["촉촉"], neg_words=["안"]))
    B.fix_llm = fake_fix([(["촉촉"], ["안"]), (["촉촉"], ["안"])])
    r = B.build("안됨시험", "", [])
    check("남은 단어 없음 → 저장 안 함 · '아직 세지 못하는 기준'", r["status"] == "failed" and not C.find_saved("안됨시험")
          and "아직 세지 못하는 기준" in B.notice(r), B.notice(r))

    # 2-e. 같은 뜻의 기존 기준 → 새로 만들지 않음
    B.draft_llm = fake_draft(draft(name="수분감", same_as="보습"))
    r = B.build("같은뜻시험가", "", [])
    check("same_as '보습' → 기존 7개 기준을 씀", r["status"] == "reused" and r["resolved"]["layer"] == "7개" and not C.find_saved("수분감"))
    B.draft_llm = fake_draft(draft(name="냄새", same_as="향"))
    r = B.build("같은뜻시험나", "", [])
    check("same_as '향' → 확인해 둔 기준을 씀", r["status"] == "reused" and r["resolved"]["aspect"] == "향")
    B.draft_llm = fake_draft(draft(usable=False, name="배송속도"))
    r = B.build("모름시험다", "", [])
    check("usable=false → 리뷰로 알 수 없음", r["status"] == "unknowable" and "알 수 없어요" in B.notice(r))

    # 2-f. 묶음이 바뀌면 버전 올림 → 판별 열쇠가 바뀜
    old = C.aspect_key(C.find_saved("다크닝시험"))
    C.save({**draft().model_dump(), "pos_words": ["다크닝없", "윤광"]}, "다크닝시험", 0, [], "test", "test")
    new = C.aspect_key(C.find_saved("다크닝시험"))
    check("묶음이 바뀌면 버전 올림 (이전 판별을 쓰지 않음)", old.endswith("@v1") and new.endswith("@v2"), f"{old} → {new}")

    # 2-g. 겹침 규칙 (11-30): 같거나 더 넓은 말은 막고, 7개 단어를 품은 더 긴 말은 허용
    ow = C.check_words(["잘먹"], ["눈따갑"])["words"]
    check("겹침: '잘먹'(= 잘먹 · ⊂ 화잘먹)은 막힘", any("겹침" in p for p in ow["잘먹"]["problems"]), ow["잘먹"]["problems"])
    check("겹침: '눈따갑'(⊃ 따갑, 뜻을 좁힌 말)은 허용", not any("겹침" in p for p in ow["눈따갑"]["problems"]), ow["눈따갑"]["problems"])

    # 2-h. 한 글자 예외 (11-30): 기준 이름 자체가 한 글자일 때만 그 글자 허용 + 흔한 다른 낱말을 자동 제외
    oc1 = C.check_words(["향", "향긋"], ["냄새"], [], name="향")
    oc2 = C.check_words(["향", "향긋"], ["냄새"], [], name="냄새")
    check("한 글자: 기준 이름이 '향'이면 '향' 허용 + 제외 낱말 자동(영향 · 방향 …)",
          "한 글자" not in oc1["words"]["향"]["problems"] and "영향" in oc1["exclude"], oc1["exclude"])
    check("한 글자: 기준 이름이 다르면 '향'은 막힘", "한 글자" in oc2["words"]["향"]["problems"])
    oc3 = C.check_words(["향", "향긋"], ["냄새"], [], name="냄새", raw="향이 강한")
    check("한 글자: AI가 이름을 '냄새'로 바꿔도 사용자가 '향'이라고 했으면 '향' 허용 + 자동 제외",
          "한 글자" not in oc3["words"]["향"]["problems"] and "영향" in oc3["exclude"], C.core_word("향이 강한"))
    B.draft_llm, B.fix_llm = fake_draft(draft(name="냄새시험", pos_words=["향", "향긋"], neg_words=["냄새"],
                                              anchors=["향", "냄새"])), fake_fix([])   # 11-30 결정 6: 주제어를 품은 말만
    st = B.subgraph().invoke({"raw": "향", "question": "", "products": [], "dry_run": True})
    rr = st["result"]
    check("한 글자: 도구 흐름에서도 사용자 표현 '향'이면 '향'이 남고 제외 낱말이 붙음",
          "향" in rr["draft"]["pos_words"] and "영향" in rr["draft"]["exclude"], rr["draft"]["exclude"][:3])

    # 3. 실패한 판별 묶음은 저장하지 않음
    dk = C.find_saved("다크닝시험")
    g = sql("SELECT goods_no FROM products WHERE goods_name ILIKE '%%유이크%%'")[0][0]
    before = sql("SELECT count(*) FROM review_aspects_extra WHERE aspect = %s", (C.aspect_key(dk),))[0][0]
    res = I.judge(C.aspect_key(dk), [g], spec=C.spec_of(dk))
    after = sql("SELECT count(*) FROM review_aspects_extra WHERE aspect = %s", (C.aspect_key(dk),))[0][0]
    check("판별 실패(LLM 막힘) → 저장 0건, 다음에 다시 판별", before == after == 0 and res["failed"] == res["reviews"] > 0,
          {"필터에 걸린 리뷰": res["reviews"], "실패": res["failed"], "저장": after})

    # 4. 판정 문턱
    from rag.instant import judge_pair
    pg = lambda a, b: {"A": {"pos": a[0], "mention": a[1], "word_reviews": a[1]}, "B": {"pos": b[0], "mention": b[1], "word_reviews": b[1]}}
    t = {"언급 4 → 판정 안 함": judge_pair(pg((4, 4), (9, 20)), ["A", "B"], aspect="향")["verdict"] == "판정하지 않음",
         "언급 5 → 판정": judge_pair(pg((5, 5), (9, 20)), ["A", "B"], aspect="향")["verdict"] != "판정하지 않음",
         "AI 기준 언급 9 → 판정 안 함": judge_pair(pg((9, 9), (5, 20)), ["A", "B"], min_mention=10)["verdict"] == "판정하지 않음",
         "AI 기준 언급 10 → 판정": judge_pair(pg((10, 10), (5, 20)), ["A", "B"], min_mention=10)["verdict"] != "판정하지 않음"}
    check("판정 문턱 (5 · AI 기준 10)", all(t.values()), t)
    j = judge_pair(pg((10, 12), (5, 20)), ["A", "B"], aspect="향")
    check("보정 평균 = 판별해 둔 제품 전부 (제품 수 기록)", j["prior"]["products"] >= 2 and "fallback" not in j["prior"], j["prior"])
    low = [(gn, s) for gn, s in R.load_product_stats().items() if 3 <= (s.get("mild_mention") or 0) < 5]
    if low:
        m = tools.metric(low[0][0], "자극없음")
        check("product_stats에 값이 있어도 언급 5건 미만이면 숫자 없음", m["pos"] is None, {"mention": m["mention"]})

    # 5. 평균 표시
    m = tools.metric(g, "백탁없음")
    rows = [(s.get("no_whitecast_pos"), s.get("no_whitecast_mention") or 0) for s in R.load_product_stats().values()]
    avg = sum(p * n for p, n in rows if p is not None) / sum(n for p, n in rows if p is not None)
    # 11-30 화면 결정: 평균은 판정 계산에만 쓰고 글 · 화면에는 안 냄 → 칭찬 % · 불만 % · 건수
    check("30개 평균 = 언급 가중 평균(계산은 남음) · 성적표 글에는 '평균' 없이 칭찬 · 불만 % · 건수",
          abs(m["avg"] - avg) < 1e-9 and "평균" not in tools.metric_text(m)
          and f"칭찬 {m['pct']}%" in tools.metric_text(m) and f"불만 {100 - m['pct']}%" in tools.metric_text(m)
          and m["pos_n"] + m["neg_n"] == m["mention"] and m["neg_pct"] == 100 - m["pct"], tools.metric_text(m))

    # 5-b. (11-30 화면 결정) 칭찬 · 불만 줄 이름표: 7개는 사전, 확인 기준은 ASPECT_LABELS, 서로 다르고 비지 않음
    from graph.needs_lexicon import NEEDS as _N
    from rag.instant import ASPECT_LABELS, ASPECT_DESC as _AD, metric_of
    lab_ok = all(n.label_pos and n.label_neg and n.label_pos != n.label_neg for n in _N) \
        and all(k in _AD and a and b and a != b for k, (a, b) in ASPECT_LABELS.items())
    mm, mi = tools.metric(g, "백탁없음"), metric_of({g: {"pos": 3, "mention": 6}}, g, "향")
    check("이름표: 7개 사전 · 확인 기준 칸이 다 있고, metric · metric_of가 넘김",
          lab_ok and mm["label_neg"] == "하얗게 떠요" and mi["label_pos"] == ASPECT_LABELS["향"][0],
          {"백탁": [mm["label_pos"], mm["label_neg"]], "향": [mi["label_pos"], mi["label_neg"]]})

    # 5-c. (11-30) AI 기준 이름표: 검사(한국어 · 12자 이하 · 숫자 없음 · 서로 다름) · 이름표만 바뀌면 버전 그대로 · metric_of가 넘김
    lb = {"정상": C.check_labels("빗질이 부드러워요", "빗질이 엉켜요") == ("빗질이 부드러워요", "빗질이 엉켜요"),
          "13자 넘음 → 빈 값": C.check_labels("아주아주아주아주아주아주길어요", "짧아요") == ("", ""),
          "숫자 → 빈 값": C.check_labels("1등이에요", "별로예요") == ("", ""),
          "영어 → 빈 값": C.check_labels("good", "나빠요") == ("", ""),
          "같은 말 → 빈 값": C.check_labels("좋아요", "좋아요") == ("", ""),
          "해요체 아님 → 빈 값": C.check_labels("커버력 최고", "커버력 부족") == ("", "")}
    B.draft_llm, B.fix_llm = fake_draft(draft(name="이름표시험", label_pos="다크닝 없어요", label_neg="다크닝 생겨요")), fake_fix([])
    B.build("이름표시험", "", [])
    d1 = C.find_saved("이름표시험")
    C.save({**d1, "label_pos": "어두워지지 않아요", "label_neg": "어두워져요"}, "이름표시험", 0, [], "test", "test")
    d2 = C.find_saved("이름표시험")
    lb["저장 · 이름표만 바꾸면 버전 그대로"] = d1["label_pos"] == "다크닝 없어요" and d2["version"] == d1["version"] and d2["label_neg"] == "어두워져요"
    lb["metric_of가 AI 기준 이름표를 넘김"] = metric_of({g: {"pos": 3, "mention": 6}}, g, "이름표시험", C.spec_of(d2))["label_neg"] == "어두워져요"
    check("AI 기준 이름표: 검사 · 저장 · 버전 그대로 · 넘김 (8경우)", all(lb.values()), lb)

    # 5-d. (11-30) 총평 첫 문장 = 코드 (칭찬 비율 경계는 설계 값: 90 · 70 · 50)
    from graph.tools import praise_phrase, lead_sentence
    ld = {"90": praise_phrase(90) == "대부분 칭찬해요", "89": praise_phrase(89) == "칭찬이 많아요",
          "70": praise_phrase(70) == "칭찬이 많아요", "69": praise_phrase(69) == "칭찬이 많지만 불만도 꽤 있어요",
          "50": praise_phrase(50) == "칭찬이 많지만 불만도 꽤 있어요", "49": praise_phrase(49) == "불만이 더 많아요",
          "'…없음' 떼고 조사": lead_sentence([{"label": "가나 없음", "pct": 65, "mention": 30}]) == "가나는 칭찬이 많지만 불만도 꽤 있어요.",
          "언급 5건 미만 → 없음": lead_sentence([{"label": "가나", "pct": 80, "mention": 4}]) == "",
          "여러 기준 → 문장 여럿": lead_sentence([{"label": "가나", "pct": 95, "mention": 9}, {"label": "다라", "pct": 40, "mention": 9}])
          == "가나는 대부분 칭찬해요. 다라는 불만이 더 많아요."}
    out_ld = tools.summarize(g, needs=["백탁없음"], question="유이크 백탁 어때?")
    want = lead_sentence([tools.metric(g, "백탁없음")])
    _mdl = out_ld["markdown"]
    # 12-01: 판정 문장은 그 기준 숫자 바로 위(맨 위) — 첫 '### ' 줄보다 먼저
    ld["요약 data.lead · 마크다운 맨 위 · 숫자 바로 위 (AI 실패여도)"] = out_ld["data"]["lead"] == want and (
        not want or (f"**{want}**" in _mdl and _mdl.find(f"**{want}**") < _mdl.find("### ")))
    check("총평 첫 문장: 경계 · 말 · 요약에 들어감 (10경우)", all(ld.values()), {**ld, "예": want})

    # 5-e. (11-30 (가)) 요약 글 프롬프트 v2: 숫자를 같이 주고 반대 말 금지 · 불만 30% 이상은 아쉬운 점에
    from graph import summary_prompts as SP
    s2, h2 = SP.texts("v2")
    _qs2 = [t for c in json.load(open("eval/intake_cases.json")) for t in c["turns"]]
    for f in ("eval/criteria_cases.json", "eval/heldout_cases.json", "eval/heldout_cases_v2.json", "eval/heldout_cases_v3_moisture.json",
              "eval/heldout_cases_v4.json", "eval/intake_cases_v2.json"):
        _qs2 += [c["q"] if "q" in c else " ".join(c["turns"]) for c in json.load(open(f))["cases"]]
    _qs2 = [q.replace(" ", "") for q in _qs2]
    _r = (SP.NUMBER_RULES + SP.NUMBERS_HUMAN).replace(" ", "")
    _ovs = sorted({_r[k:k + 6] for k in range(len(_r) - 5) if any(_r[k:k + 6] in q for q in _qs2)})
    nt = SP.numbers_text([tools.metric(g, "백탁없음"), {"label": "가나", "pct": None}])
    sp_ok = {"v2 = v1 + 규칙 · 숫자 칸": s2.startswith(SP.texts("v1")[0]) and SP.NUMBER_RULES in s2 and "{numbers}" in h2,
             "v2 보관": SP.texts("v2")[0].endswith(SP.NUMBER_RULES), "불만 30% 이상 규칙": "30%" in SP.NUMBER_RULES,
             "숫자 칸 글 (숫자 없는 기준은 뺌)": nt.startswith("- 백탁 없음: 칭찬 ") and "불만" in nt and "가나" not in nt,
             "6글자 겹침 없음": not _ovs}
    check("요약 글 프롬프트 v2 (5경우)", all(sp_ok.values()), {**sp_ok, "숫자 칸 예": nt, "겹침": _ovs})
    # 5-f. (11-30) v3: focus도 숫자 방향 — 가짜 LLM으로 실제로 넘기는 글 · 구조화 칸을 잡아 확인
    #   12-01: 운영은 AI 총평 꺼짐 → 보관 버전 시험은 SUMMARY_AI_OVERALL=1로 켜고 봄
    import os as _os0
    _os0.environ["SUMMARY_AI_OVERALL"] = "1"
    import graph.llm as _L
    seen3 = {}

    class _FakeLLM:
        def with_structured_output(self, schema):
            seen3["schema"] = schema

            class _I:
                def invoke(self_, msgs):
                    seen3["msgs"] = msgs
                    raise RuntimeError("가짜 LLM (요청 안 보냄)")
            return _I()
    _old_get = _L.get_llm
    _L.get_llm = lambda *a, **k: _FakeLLM()
    try:
        tools.summarize(g, needs=["백탁없음"], question="유이크 백탁 어때?")
    finally:
        _L.get_llm = _old_get
    _sys3 = seen3["msgs"][0].content if seen3.get("msgs") else ""
    _hum3 = seen3["msgs"][-1].content if seen3.get("msgs") else ""
    _src5 = open("eval/check_summary_vs_numbers.py").read().replace(" ", "")
    _r3 = SP.FOCUS_RULE.replace(" ", "")
    _ov3 = sorted({_r3[k:k + 6] for k in range(len(_r3) - 5) if any(_r3[k:k + 6] in q for q in _qs2) or _r3[k:k + 6] in _src5})
    v3 = {"v3 보관": "v3" in SP.VERSION_NOTES, "v3 = v2 + focus 규칙": SP.texts("v3")[0] == SP.texts("v2")[0] + "\n" + SP.FOCUS_RULE,
          "v3 글에 focus 규칙": SP.FOCUS_RULE in SP.texts("v3")[0],
          "v3 구조화 칸 focus 설명": SP.result_model("v3").model_fields["focus"].description == SP.FOCUS_DESC_V3,
          "v1 · v2 구조화 칸은 그대로": SP.result_model("v2").model_fields["focus"].description != SP.FOCUS_DESC_V3,
          "형식 예가 시험 문항 · 확인 5문항과 6글자 겹침 없음": not _ov3}
    check("요약 글 프롬프트 v3 보관 (6경우)", all(v3.values()), {**v3, "겹침": _ov3})
    # 5-g. (12-01) v4 운영: 판정은 코드(lead)만, AI는 이유 · 상황 — 가짜 LLM이 받은 글 · 구조화 칸 확인
    _src20 = open("eval/summary_numbers_cases.json").read().replace(" ", "")
    _r4 = (SP.V4_RULES + SP.LEAD_HUMAN + SP.FOCUS_DESC_V4 + SP.PROS_DESC_V4 + SP.CONS_DESC_V4).replace(" ", "")
    _ov4 = sorted({_r4[k:k + 6] for k in range(len(_r4) - 5) if any(_r4[k:k + 6] in q for q in _qs2) or _r4[k:k + 6] in _src5
                   or _r4[k:k + 6] in _src20})
    _lead_now = lead_sentence([tools.metric(g, "백탁없음")]) or "(판정 없음 — 언급이 적음)"
    sch = seen3.get("schema")
    _s4, _h4 = SP.texts("v4")
    _m4 = SP.result_model("v4")
    v4 = {"v4 보관": "v4" in SP.VERSION_NOTES,
          "v4 글에 v4 규칙 · 숫자 칸 · 코드 판정 칸": SP.V4_RULES in _s4 and "기준별 칭찬 · 불만" in _h4 and "{lead}" in _h4,
          "v3 형식 예 없음": "아쉽다는 리뷰가 더 많고" not in _s4,
          "구조화 칸 focus · pros · cons 설명 = v4": _m4.model_fields["focus"].description == SP.FOCUS_DESC_V4
          and _m4.model_fields["pros"].description == SP.PROS_DESC_V4 and _m4.model_fields["cons"].description == SP.CONS_DESC_V4,
          "v1 · v2 · v3 구조화 칸은 그대로": SP.result_model("v3").model_fields["focus"].description == SP.FOCUS_DESC_V3,
          "v4 글이 시험 문항 · 확인 문항과 6글자 겹침 없음": not _ov4}
    check("요약 글 프롬프트 v4 보관 (6경우)", all(v4.values()), {**v4, "겹침": _ov4})
    # 5-h. (12-01) v5 운영: 칭찬한 이유 · 불만인 이유 두 칸, 숫자 · 판정 대신 코드가 고른 두 목록, pros = {criterion, reason}
    _m5 = SP.result_model("v5")
    _ok5, _must5 = SP.criteria_lists([tools.metric(g, "백탁없음")] + [tools.metric(g, k) for k in ("보습", "발림성")])
    _r5 = (SP.V5_SYSTEM + __import__("re").sub(r"\{\w+\}", "", SP.V5_HUMAN) + SP.PRAISE_DESC_V5 + SP.COMPLAINT_DESC_V5 + SP.PRO_CRIT_DESC_V5 + SP.PRO_REASON_DESC_V5
           + SP.PROS_DESC_V5 + SP.CONS_DESC_V5).replace(" ", "")
    _ov5 = sorted({_r5[k:k + 6] for k in range(len(_r5) - 5) if any(_r5[k:k + 6] in q for q in _qs2) or _r5[k:k + 6] in _src5
                   or _r5[k:k + 6] in _src20})
    # 가짜 LLM이 v5 꼴로 답하면 코드가 두 칸을 잇고 pros 글 목록 · pros_items를 남기는지
    _w5 = _m5(praise_reasons=["가나 라서"], complaint_reasons=[], pros=[{"criterion": "보습", "reason": "다라 할 때"}],
              cons=["마바 라서"], overall="사아")

    class _Fake5:
        def with_structured_output(self, schema):
            seen3["schema5"] = schema

            class _I:
                def invoke(self_, msgs):
                    seen3["msgs5"] = msgs
                    return _w5
            return _I()
    _L.get_llm = lambda *a, **k: _Fake5()
    import os as _os
    _os.environ["SUMMARY_PROMPT_TAG"] = "v5"      # 12-01: 운영 기본은 v6 — v5 보관 확인은 태그를 바꿔서
    try:
        _o5 = tools.summarize(g, needs=["백탁없음"], question="유이크 백탁 어때?")
    finally:
        _L.get_llm = _old_get
        _os.environ.pop("SUMMARY_PROMPT_TAG", None)
    _d5 = _o5["data"]
    _sys5, _hum5 = seen3["msgs5"][0].content, seen3["msgs5"][-1].content
    _md5 = _o5.get("answer") or _o5.get("markdown") or ""
    v5 = {"v5 보관 · 태그로 부름": "v5" in SP.VERSION_NOTES and seen3.get("schema5") is not None
          and "praise_reasons" in seen3["schema5"].model_fields,
          "보내는 글 = v5 글 하나 (v1 덧붙인 규칙 · 숫자 칸 · 판정 줄 없음)": _sys5 == SP.V5_SYSTEM and "긍정·부정으로 섞여" not in _sys5
          and "기준별 칭찬 · 불만" not in _hum5 and "판정 (코드" not in _hum5 and not __import__("re").search(r"(칭찬|불만) \d+%", _hum5),
          "두 목록이 입력에 (불만 30% 기준)": f"좋은 점에 쓸 수 있는 기준 (코드가 고름): " in _hum5 and "아쉬운 점에 꼭 넣을 기준" in _hum5,
          "목록 계산: 불만 30% 이상은 아쉬운 쪽": all(((tools.metric(g, k)["neg_pct"] or 0) >= 30) == (tools.metric(g, k)["label"] in _must5)
                                            for k in ("백탁없음", "보습", "발림성") if tools.metric(g, k)["pct"] is not None),
          "두 칸을 코드가 이음 · 빈 칸 숨김": _d5["focus_line"] == "칭찬한 이유: 가나 라서" and "불만인 이유" not in _d5["focus_line"],
          "pros 글 목록(화면용) + pros_items": _d5["pros"] == ["다라 할 때"] and _d5["pros_items"] == [{"criterion": "보습", "reason": "다라 할 때"}],
          "pros 칸 = {criterion, reason}": list(_m5.model_fields["pros"].annotation.__args__[0].model_fields) == ["criterion", "reason"],
          "v5 글이 시험 문항 · 확인 문항과 6글자 겹침 없음": not _ov5}
    check("요약 글 프롬프트 v5 보관 — 이유 두 칸 · 코드가 고른 목록 (8경우, 가짜 LLM)", all(v5.values()), {**v5, "겹침": _ov5, "목록": [_ok5, _must5]})
    # 5-i. (12-01) v6 운영: AI는 총평만, 좋은 점 · 아쉬운 점 = 코드가 DB 라벨로 고른 리뷰 인용
    _m6 = SP.result_model("v6")

    class _Fake6:
        def with_structured_output(self, schema, **kw):
            seen3["schema6"] = schema

            class _I:
                def invoke(self_, msgs):
                    seen3["msgs6"] = msgs
                    return _m6(overall="가나다 분께 맞아요")
            return _I()
    _L.get_llm = lambda *a, **k: _Fake6()
    try:
        _o6 = tools.summarize(g, needs=["백탁없음"], question="유이크 백탁 어때?")
    finally:
        _L.get_llm = _old_get
    _d6, _md6 = _o6["data"], _o6["markdown"]
    _sys6, _hum6 = seen3["msgs6"][0].content, seen3["msgs6"][-1].content
    _items = (_d6.get("pros_items") or []) + (_d6.get("cons_items") or [])
    _r6 = (SP.V6_SYSTEM + SP.OVERALL_DESC_V6).replace(" ", "")
    _ov6 = sorted({_r6[k:k + 6] for k in range(len(_r6) - 5) if any(_r6[k:k + 6] in q for q in _qs2) or _r6[k:k + 6] in _src20})
    from graph import evidence as _E
    _lab = {it["id"]: it for it in _items}
    v6 = {"운영 기본 v6 · 칸은 overall 하나": SP.DEFAULT_TAG == "v6" and list(seen3["schema6"].model_fields) == ["overall"],
          "보내는 글 = v6 글 · 숫자 · 판정 없음 · 리뷰에 [기준 칭찬/불만]": _sys6 == SP.V6_SYSTEM and "판정 (코드" not in _hum6
          and not __import__("re").search(r"(칭찬|불만) \d+%", _hum6) and __import__("re").search(r"\[[^\]]+ (칭찬|불만)\]", _hum6) is not None,
          "총평 = AI 글, 좋은 점 · 아쉬운 점 = 코드 인용 (화면 칸은 글 목록)": _d6["overall"] == "가나다 분께 맞아요" and _d6["quotes_by_code"]
          and all(isinstance(x, str) for x in _d6["pros"] + _d6["cons"]) and _d6["pros"] == [_E.quote_line(it) for it in _d6["pros_items"]],
          "인용은 그 기준 라벨 리뷰 · 원문에 있음": all(it["quote"] and it["sentiment"] == ("positive" if it in (_d6.get("pros_items") or []) else "negative")
                                          for it in _items),
          "아쉬운 점 = 꼭 넣을 기준, 좋은 점 = 쓸 수 있는 기준": [it["label"] for it in _d6.get("cons_items") or []] == [x for x in _d6["quote_lists"]["must"]
          if x in [it["label"] for it in _d6.get("cons_items") or []]] and all(it["label"] in _d6["quote_lists"]["ok"] for it in _d6.get("pros_items") or []),
          "마크다운에 '(리뷰 인용)' · 총평은 AI 작성": "(리뷰 인용)" in _md6 and "가나다 분께 맞아요 · AI 작성" in _md6,
          "v6 글이 시험 문항과 6글자 겹침 없음": not _ov6}
    check("요약 v6 — AI는 총평만, 좋은 점 · 아쉬운 점은 코드 인용 (7경우, 가짜 LLM)", all(v6.values()), {**v6, "겹침": _ov6, "목록": _d6["quote_lists"]})
    _os0.environ.pop("SUMMARY_AI_OVERALL", None)
    # 5-j. (12-01) 운영: AI 총평 끔 — 요약 LLM을 부르지 않고 판정 문장 + 숫자 + 리뷰 인용만
    seen3["off_calls"] = 0

    class _FakeOff:
        def with_structured_output(self, schema, **kw):
            seen3["off_calls"] += 1
            raise RuntimeError("부르면 안 됨")
    _L.get_llm = lambda *a, **k: _FakeOff()
    try:
        _of = tools.summarize(g, needs=["백탁없음"], question="유이크 백탁 어때?")
    finally:
        _L.get_llm = _old_get
    _mdo, _do = _of["markdown"], _of["data"]
    _ldo = lead_sentence([tools.metric(g, "백탁없음")])
    off = {"요약 LLM 호출 0": seen3["off_calls"] == 0 and not SP.ai_overall_on(),
           "summary_status = off · 총평 없음": _do["summary_status"] == "off" and not _do["overall"] and "AI 작성" not in _mdo,
           "판정 문장 + 숫자 + 인용": (not _ldo or f"**{_ldo}**" in _mdo) and "칭찬 " in _mdo and "(리뷰 인용)" in _mdo
           and _do["pros"] == [__import__("graph.evidence", fromlist=["x"]).quote_line(it) for it in _do["pros_items"]],
           "v6 글 보관": "v6" in SP.VERSION_NOTES}
    check("운영: AI 총평 끔 — 요약 LLM 호출 없음, 판정 · 숫자 · 리뷰 인용만 (4경우)", all(off.values()), off)

    # 6. 표시 2종 + AI 기준 (언급 5건 미만 → 숫자 없이 필터에 걸린 리뷰만, 요약 LLM 안 부름)
    out = tools.summarize(g, needs=["백탁없음"], question="유이크 백탁 어때?")
    check("7개: '미리 센 숫자'", "미리 센 숫자" in out["notices"][0], out["notices"][0])
    out = tools.summarize(g, other_needs=["향"], question="유이크 향 어때?")
    check("확인해 둔 기준: '지금 판별한 숫자'", any("지금 판별한 숫자" in n and "AI" not in n for n in out["notices"]), out["notices"][:1])
    n_llm = CALLS["llm"]
    out = tools.summarize(g, other_needs=["다크닝시험"], question="유이크 다크닝시험 있어?")
    ev = out["data"]["evidence"]["rows"]
    check("AI 기준 · 언급 0건 → 숫자 없음 + 필터에 걸린 리뷰 전부 + 'AI가 정한 기준' · 요약 LLM 안 부름",
          # 11-30 결정 3: 0건 문구가 바뀜 — 단어 든 리뷰가 있으니 "찾지 못했어요 + 그 리뷰만 보여 드려요"
          any("찾지 못했어요" in n and "그 단어가 든 리뷰만 보여 드려요" in n and "AI가 정한 기준" in n for n in out["notices"])
          and ev and ev[0]["rare"]
          and len(ev[0]["visible"]) == res["reviews"] and "좋은 점" not in out["markdown"],
          {"notices": out["notices"][:1], "보인 리뷰": len(ev[0]["visible"]) if ev else 0, "LLM 시도(판별, 막힘)": CALLS["llm"] - n_llm})
    # AI 기준에 판별 라벨이 5건 이상 있으면 숫자 + 'AI가 정한 기준'
    ids = [r["id"] for r in I.matching_reviews(C.aspect_key(dk), [g], spec=C.spec_of(dk))][:6]
    for i, rid in enumerate(ids):
        sql("INSERT INTO review_aspects_extra (review_id, goods_no, aspect, sentiment, source) VALUES (%s,%s,%s,%s,'시험')",
            (rid, g, C.aspect_key(dk), "positive" if i < 4 else "negative"))
    out = tools.summarize(g, other_needs=["다크닝시험"], question="유이크 다크닝시험 있어?")
    st = [m for m in out["data"]["stats"] if m.get("instant")]
    check("AI 기준 · 언급 6건 → 숫자 + '지금 판별한 숫자 · AI가 정한 기준'",
          st and st[0]["pos"] is not None and st[0]["ai"] and any("지금 판별한 숫자" in n and "AI가 정한 기준" in n for n in out["notices"]),
          {"stat": {k: st[0][k] for k in ("label", "pct", "mention")} if st else None, "notice": out["notices"][:1]})

    # 6-b. 물은 기준이 아무 말 없이 빠지지 않음: 처음 보는 기준을 만들지 않고 계산하면 "아직 세지 못했어요"
    out = tools.summarize(g, other_needs=["완전처음시험"], question="유이크 완전처음시험 어때?", build_unknown=False)
    check("처음 보는 기준을 못 세면 안내: '아직 세지 못했어요'", any("아직 세지 못했어요" in n for n in out["notices"]), out["notices"][:2])

    # 7-a. 에이전트 needs 인자: 7개가 아닌 기준 · 끼워 맞추기 → 7개 밖 기준 후보로 옮김 (11-30, 5단계 확인)
    from graph.agent_tools import other_candidate
    oc_cases = {("커버력", "커버력이 좋다", "체이싱래빗 커버력 어때?"): "커버력",
                ("밀림없음", "커버력 비교", "넘버즈인 3번이랑 체이싱래빗 커버력 비교해줘"): "커버력",   # 끼워 맞추기
                ("백탁없음", "백탁", "닥터지 백탁 어때"): "",                                          # 7개 검색 단어 → 옮기지 않음
                ("산뜻함", "가볍게", "가볍게 발리는 거"): "",                                          # 근거에 그 기준 표현 있음
                ("다크닝", "다크닝", "유이크 어때?"): "",                                              # 사용자 말에 없음
                ("밀림없음", "커버력이 좋고 밀리지 않아서", "체이싱래빗 커버력 어때?"): "커버력"}       # 지어낸 근거 → 사용자 말에 있는 낱말만
    got = {k: other_candidate({"기준": k[0], "근거": k[1]}, k[2]) for k in oc_cases}
    z = C.check_words(["다크닝없다"], ["다크닝생기다"])["words"]
    check("리뷰에서 0건인 단어('…다' 기본형)는 걸림", any("0건" in p for p in z["다크닝생기다"]["problems"]), z["다크닝생기다"]["problems"])
    check("에이전트 needs → 7개 밖 후보 옮기기 · 끼워 맞추기 막기 (6경우)", all(got[k] == v for k, v in oc_cases.items()),
          {f"{k[0]}←{k[1]}": v for k, v in got.items()})

    # 6-c. 물은 표현 전부(asked_terms, 11-30): 7개 · 기타에 안 들어간 표현은 기타로 — 말없이 빠지지 않음
    from graph.needs import refine_needs
    rn = {"7개 표현은 7개로": (refine_needs([], [], [], "A 백탁 어때?", [], asked_terms=["백탁"])[0] == ["백탁없음"]),
          "처음 보는 표현은 기타로": (refine_needs([], [], [], "A 시험항목 어때?", [], asked_terms=["시험항목"])[2] == ["시험항목"]),
          "이번 말에 없는 표현은 버림(근거 검사)": (refine_needs([], [], [], "A 어때?", [], asked_terms=["지어낸말"])[2] == []),
          "제품 이름은 항목 아님": (refine_needs([], [], [], "닥터지 어때?", ["닥터지"], asked_terms=["닥터지"])[2] == []),
          "피부타입은 항목 아님": (refine_needs([], [], [], "지성인데 A 어때?", [], asked_terms=["지성"])[2] == []),
          "이미 기타에 있으면 겹치지 않음": (refine_needs([], [], ["시험항목"], "A 시험항목 어때?", [], asked_terms=["시험항목"])[2] == ["시험항목"]),
          # 제품 이름은 코드가 30개 제품과 맞춘 부분만 지움 (AI의 products_mentioned와 상관없이)
          "AI가 항목까지 제품 이름에 붙여도 항목은 남김": (refine_needs([], [], [], "닥터지 시험항목 어때?", ["닥터지 시험항목"],
                                                         asked_terms=["시험항목"])[2] == ["시험항목"]),
          "AI가 제품 이름을 비워도 제품 이름 속 낱말은 기준이 아님": ("톤업" not in refine_needs([], [], [], "달바 퍼플 톤업 선크림 시험항목 어때?",
                                                                      [], asked_terms=["시험항목"])[2])}
    rn["요청하는 말만('어때')은 항목 아님"] = refine_needs([], [], ["어때"], "A 시험항목 어때?", [], asked_terms=["어때"])[2] == []
    from graph.nodes import _fix_llm_product_names
    rn["AI 제품 이름이 안 정해지면 코드가 찾은 이름으로"] = _fix_llm_product_names(["닥터지 시험항목"], "닥터지 시험항목 어때?") == ["닥터지"]
    rn["AI가 제품 이름에 붙여 온 낱말은 항목 후보로"] = refine_needs([], [], [], "닥터지 시험항목 어때?", ["닥터지 시험항목"],
                                                               asked_terms=["어때"])[2] == ["시험항목"]
    check("물은 표현 전부: 7개 / 기타 / 근거 검사 / 제품 · 피부 · 요청어 거름 (11경우)", all(rn.values()), rn)

    # 6-d. 기준 지우기(retire) → 다시 만들면 버전이 올라 이전 판별 라벨을 쓰지 않음
    B.draft_llm, B.fix_llm = fake_draft(draft(name="지움시험", pos_words=["광채"], neg_words=["광채나"])), fake_fix([])
    r1 = B.build("지움시험", "", [])
    k1 = C.aspect_key(C.find_saved("지움시험"))
    C.retire("지움시험")
    gone = C.find_saved("지움시험") is None and C.resolve("지움시험")["layer"] == "처음"
    r2 = B.build("지움시험", "", [])
    k2 = C.aspect_key(C.find_saved("지움시험"))
    check("기준 지우기 → 찾기에서 빠짐 → 다시 만들면 버전 올림", r1["status"] == "saved" and gone and r2["status"] == "saved"
          and k1.endswith("@v1") and k2.endswith("@v2"), f"{k1} → {k2}")

    # 6-e. (11-30) 고치기 단계에 핵심어가 든 실제 리뷰 문장을 같이 줌 — 모든 기준에 같은 규칙
    seen = {}

    def spy_fix(dr, ch, skip=""):
        CALLS["fix"] += 1
        seen["text"] = ch.get("snippets_text", "")
        return B.WordsFix(pos_words=["잡티커버"], neg_words=[], exclude=[], anchors=["잡티"]), "test:fix"   # 결정 6: 주제어도 고침
    B.draft_llm = fake_draft(draft(name="가림시험", pos_words=["가림시험없"], neg_words=["가림시험있"]))
    B.fix_llm = spy_fix
    r = B.build("잡티 가려지는", "", [])
    sn = C.review_snippets("잡티 가려지는", "가림시험")
    real = sql("SELECT count(*) FROM reviews WHERE replace(content, ' ', '') LIKE %s", ("%잡티%",))[0][0]
    check("고치기: 0건 단어 → 핵심어('잡티')가 든 실제 리뷰 문장을 받아 고침 → 저장",
          r["status"] == "saved" and "'잡티'" in seen.get("text", "") and sn["hits"] == real and sn["sentences"]
          and all("잡티" in C.compact(x) for x in sn["sentences"])
          and [h.get("snippet_word") for h in r["history"] if h["step"] == "fix"] == ["잡티"],
          {"status": r["status"], "hits": sn["hits"], "db": real, "문장": sn["sentences"][:2], "받은 글": seen.get("text", "")[:80]})
    lg = B.BUILD_LOG[-1]
    fx_steps = [h for h in lg["history"] if h["step"] == "fix"]
    ck_steps = [h for h in lg["history"] if h["step"] == "check"]
    check("시험 기록: 기준 만들기 이력(고치기마다 준 문장 · 단어 · 건수 · 버린 이유 · prompt_ref)",
          lg["raw"] == "잡티 가려지는" and fx_steps and fx_steps[0]["snippets"] == sn["sentences"][:len(fx_steps[0]["snippets"])]
          and fx_steps[0]["pos_words"] == ["잡티커버"] and fx_steps[0]["prompt_ref"] == "test:fix"
          and ck_steps[0]["problems"] and all("0건" in " ".join(p) for p in ck_steps[0]["problems"].values())
          and ck_steps[-1]["hits"].get("잡티커버", 0) > 0 and lg["prompt_ref"],
          {"기록 한 건": {**{k: lg[k] for k in ("raw", "status", "fixes", "dropped", "prompt_ref")},
                       "check0": ck_steps[0], "fix1": {**fx_steps[0], "snippets": fx_steps[0]["snippets"][:2]}}})
    check("고치기: 핵심어가 리뷰에 없으면 문장 없이 (빈 칸)", C.snippets_text(C.review_snippets("없는말시험", "")) == "")

    # 6-f. (11-30) 재사용 규칙: v8 만들기 프롬프트 = 뜻 · 방향이 모두 같을 때만 same_as
    from graph import criteria_prompts as CP
    v8 = CP.texts("v8")[CP.DRAFT_NAME][0]
    v9 = CP.texts("v9")[CP.DRAFT_NAME][0]
    check("v8 · v9 만들기 프롬프트: 반대 방향(v8) · 대상과 느끼는 때가 다르면(v9) 재사용하지 않는 규칙",
          CP.SAME_AS_V8 in v8 and CP.SAME_AS_OLD not in v8 and CP.SAME_AS_V9 in v9
          and CP.texts("v8")[CP.FIX_NAME] == CP.texts("v6")[CP.FIX_NAME] == CP.texts("v9")[CP.FIX_NAME])
    # v9 규칙 예시가 시험 질문과 6글자 이상 겹치지 않음 (아래 ov6과 같은 기준을 여기서 따로)
    _qs = [t for c in json.load(open("eval/intake_cases.json")) for t in c["turns"]]
    for f in ("eval/criteria_cases.json", "eval/heldout_cases.json", "eval/heldout_cases_v2.json", "eval/heldout_cases_v3_moisture.json"):
        _qs += [c["q"] for c in json.load(open(f))["cases"]]
    _qs = [q.replace(" ", "") for q in _qs]
    _r = CP.SAME_AS_V9.replace(CP.SAME_AS_V8, "").replace(" ", "")
    _ov = sorted({_r[k:k + 6] for k in range(len(_r) - 5) if any(_r[k:k + 6] in q for q in _qs)})
    check("v9 규칙 글이 시험 질문과 6글자 이상 겹치지 않음", not _ov, _ov)
    v10d, v10f = CP.texts("v10")[CP.DRAFT_NAME][0], CP.texts("v10")[CP.FIX_NAME][0]
    _r10 = (CP.ANCHOR_RULE + CP.FIX_ANCHOR_RULE).replace(" ", "")
    _ov10 = sorted({_r10[k:k + 6] for k in range(len(_r10) - 5) if any(_r10[k:k + 6] in q for q in _qs)})
    check("v10: 만들기에 주제어 규칙 · 고치기에 주제어 규칙 · v9 재사용 규칙 유지 · 시험 질문과 6글자 겹침 없음",
          CP.ANCHOR_RULE in v10d and CP.SAME_AS_V9 in v10d and CP.FIX_ANCHOR_RULE in v10f and not _ov10,
          _ov10)
    v11d = CP.texts("v11")[CP.DRAFT_NAME][0]
    _r11 = CP.JUDGE_RULE.replace(" ", "")
    _ov11 = sorted({_r11[k:k + 6] for k in range(len(_r11) - 5) if any(_r11[k:k + 6] in q for q in _qs)})
    check("v11: same_as 앞에 target · timing · direction 규칙 · v10 유지 · 고치기는 v10과 같음 · 6글자 겹침 없음",
          v11d.index(CP.JUDGE_RULE) < v11d.index(CP.SAME_AS_V9) and CP.ANCHOR_RULE in v11d
          and CP.texts("v11")[CP.FIX_NAME] == CP.texts("v10")[CP.FIX_NAME] and not _ov11
          and list(B.CriterionDraft.model_fields).index("direction") < list(B.CriterionDraft.model_fields).index("same_as"), _ov11)
    v12d = CP.texts("v12")[CP.DRAFT_NAME][0]
    _ex = C.existing_with_desc()
    check("v12: 기존 기준을 '이름: 설명'으로 · v11 규칙 유지 · 고치기는 v10과 같음 · 7개 설명이 목록에 있음",
          CP.uses_desc_list() and CP.EXISTING_V12 in v12d and CP.JUDGE_RULE in v12d
          and CP.texts("v12")[CP.FIX_NAME] == CP.texts("v10")[CP.FIX_NAME]
          and any(e.startswith("보습: ") and "건조" in e for e in _ex), _ex[:2])
    v13d = CP.texts("v13")[CP.DRAFT_NAME][0]
    _r13 = CP.LABEL_RULE.replace(" ", "")
    _ov13 = sorted({_r13[k:k + 6] for k in range(len(_r13) - 5) if any(_r13[k:k + 6] in q for q in _qs)})
    check("v13(운영 기본): 이름표 해요체 규칙 · v12 유지 · 고치기는 v10과 같음 · 구조화 출력 설명에도 '…요' · 6글자 겹침 없음",
          CP.DEFAULT_TAG == "v13" and CP.LABEL_RULE in v13d and CP.EXISTING_V12 in v13d
          and CP.texts("v13")[CP.FIX_NAME] == CP.texts("v10")[CP.FIX_NAME] and not _ov13
          and "'…요'로 끝나는" in B.CriterionDraft.model_fields["label_pos"].description, _ov13)

    # 6-g. (11-30) 질문 해석 프롬프트의 예시 표현이 시험 문항과 같지 않음 (따옴표 안 예시 · 공백 무시)
    import re as _re
    from graph.prompts import INTAKE_SYSTEM
    tests = "".join(open(f).read() for f in ("eval/intake_cases.json", "eval/criteria_cases.json", "eval/heldout_cases.json",
                                              "eval/heldout_cases_v2.json", "eval/regression.py")).replace(" ", "")
    block = INTAKE_SYSTEM[INTAKE_SYSTEM.find("그 기준의 반대쪽") if "그 기준의 반대쪽" in INTAKE_SYSTEM else INTAKE_SYSTEM.find("    주의:"):INTAKE_SYSTEM.find("- asked_")]   # v2: 불만 쪽 형식 예부터 (12-01: v3는 asked_items 줄까지)
    ex = [x for x in _re.findall(r'"([^"]+)"', block)]
    ex = [p.strip() for x in ex for p in x.split("·")]
    same = [x for x in ex if x.replace(" ", "") in tests]
    check("질문 해석 경계 예시가 시험 문항 표현과 같지 않음", ex and not same, {"예시": ex, "같은 것": same})

    # 6-i. (11-30 olive_docs 결정 1) 제품 이름 떼기: 코드가 찾은 이름 부분(span)을 지우고 남은 말에서만 물은 항목
    #   시험용 제품 문장은 DB 30개 제품 이름으로 만듦 (특정 시험 문항 단어를 코드에 넣지 않음 — 시험 쪽 고정 값)
    from graph.needs import code_product_names, strip_product_names, compact
    from rag.products import catalog
    cat = list(catalog().values())
    pick = next(c for c in cat if len(c["tokens"]) >= 4)          # 4낱말 이상인 실제 제품 이름 하나
    nm = " ".join(pick["tokens"][:3])
    q1 = f"{nm} 선크림 시험항목 어때?"
    names1 = code_product_names(q1)
    rn2 = {"이름 부분이 질문 글 그대로(span)": bool(names1) and all(compact(n) in compact(q1) for n in names1),
           "AI가 이름째 넘긴 표현 → 이름 뗌": strip_product_names(f"{nm} 시험항목 어때", names1, q1) == "시험항목 어때",
           "이름의 일부(브랜드)만 붙어 와도 뗌": strip_product_names(f"{pick['tokens'][0]} 시험항목", names1, q1) == "시험항목",
           "이름 조각 낱말만 넘기면 빈 표현": strip_product_names(pick["tokens"][1], names1, q1) == "",
           # (이름 바로 뒤에 같은 낱말을 붙여 쓰면 이름 찾기가 그 낱말까지 이름으로 먹음 — 기존 names_in_text 한계, 보고함)
           "이름 밖에서 따로 쓴 낱말은 남김": strip_product_names(pick["tokens"][1], code_product_names(f"{nm} 선크림 {pick['tokens'][1]} 어때?"),
                                                       f"{nm} 선크림 {pick['tokens'][1]} 어때?") == pick["tokens"][1],
           "refine_needs: 이름째 넘긴 기타 → 항목만": refine_needs([], [], [f"{nm} 시험항목 어때"], q1, [])[2] == ["시험항목 어때"]}
    check("제품 이름 떼기: 이름 부분을 지우고 남은 말에서만 물은 항목 (6경우)", all(rn2.values()), {**rn2, "제품": nm, "찾은 이름": names1})

    # 6-j. (11-30 olive_docs 결정 2) 같은 항목 두 번 → 하나 (시험 문장은 가짜 낱말)
    from graph.needs import merge_same_items
    mg = {"AI가 바꿔 쓴 표현 + 사용자 표현 → 사용자 말 그대로 하나":
              merge_same_items(["가나다 잘 되는", "가나다 잘 돼"], "A 가나다 잘 돼?") == ["가나다 잘 돼"],
          "줄기만 겹쳐도 하나 (끝 활용 다름)": merge_same_items(["라마바에 사아자는", "사아자려"], "A 라마바면 사아자려?") == ["라마바면 사아자려"],
          "한쪽이 다른 쪽을 품으면 하나": merge_same_items(["차카타", "차카타 심한"], "A 차카타 심한 편이야?") == ["차카타 심한"],
          "붙어 있어도 겹치지 않으면 따로": merge_same_items(["가나다 빠르고", "라마바 없는"], "A 가나다 빠르고 라마바 없는 거?") == ["가나다 빠르고", "라마바 없는"],
          "refine_needs도 같은 규칙": refine_needs([], [], ["가나다 잘 되는", "가나다 잘 돼"], "A 가나다 잘 돼?", [])[2] == ["가나다 잘 돼"]}  # 11-30 문제 5: 끝 문장부호 뗌
    check("같은 항목 묶기: 같은 낱말 · 줄기 · 품음이면 하나, 대표는 사용자 말 그대로 (5경우)", all(mg.values()), mg)

    # 6-k. (11-30 olive_docs 결정 3) 언급 0건 안내
    from graph.tools import few_mention_notice
    z, z_ai, three = few_mention_notice("가나다", 0), few_mention_notice("가나다", 0, True), few_mention_notice("가나다", 3, True, 5)
    zw = few_mention_notice("가나다", 0, True, 4)
    check("언급 0건: 단어 든 리뷰도 없으면 '찾지 못했어요' · 있으면 그 리뷰만 보인다고 · 1~4건은 전과 같음",
          z == "이 제품 리뷰에서는 '가나다'를 말한 리뷰를 찾지 못했어요." and z_ai == z + " AI가 정한 기준이에요."
          and zw == "이 제품 리뷰에서 '가나다'를 좋다거나 아쉽다고 말한 리뷰는 찾지 못했어요. 그 단어가 든 리뷰만 보여 드려요. AI가 정한 기준이에요."
          and three == "'가나다'는 이 제품 리뷰에서 언급이 3건뿐이라 숫자를 내지 않았어요. 그 단어가 든 리뷰만 보여 드려요. AI가 정한 기준이에요.",
          {"0건": z_ai, "0건·단어 리뷰 있음": zw, "3건": three})

    # 6-l. (11-30 olive_docs 결정 6) 실패 3건 재생 — 그때 AI가 낸 단어(기록 · 보고에 남은 것)를 가짜 LLM으로 그대로 냄
    #   (A) 그때 출력 그대로(주제어 없음) → 저장되지 않아야 함 / (B) 같은 단어 + 주제어(새 구조화 출력 칸) → 주제어로만 찾음
    replay = {
        "T4 용기": dict(raw="용기 쓰기 편해?", name="용기쓰기시험", pos=["편리", "사용편리", "들기쉬움"], neg=["불편", "사용어려움", "잡기어려움"],
                       fixes=[(["편리"], ["불편"]), (["편리"], ["불편"])], anchors=["용기", "펌프", "튜브"]),
        "다크닝 v3": dict(raw="다크닝 있어?", name="다크닝재생시험", pos=[], neg=["다크닝막아", "다크닝지속", "다크닝느껴져"],
                        fixes=[([], ["다크닝있다"]), ([], ["다크닝있다"])], anchors=["다크닝"]),
        "N6 펌핑": dict(raw="펌핑 잘 돼?", name="펌핑시험", pos=["펌핑편리", "펌핑위생", "펌핑양조절"], neg=["펌핑불편", "펌핑어려움"],
                      fixes=[(["펌핑편리", "펌핑위생"], ["펌핑불편", "펌핑어려움"]), (["펌핑편리", "펌핑좋음"], ["펌핑불편", "펌핑어려움"])],
                      anchors=["펌핑"]),
    }
    rp = {}
    for k, v in replay.items():
        for mode in ("A", "B"):
            nm = v["name"] + mode
            B.draft_llm = fake_draft(draft(name=nm, pos_words=v["pos"], neg_words=v["neg"], exclude=["구달"] if "T4" in k else [],
                                           anchors=[] if mode == "A" else v["anchors"]))
            B.fix_llm = fake_fix(v["fixes"])
            r = B.build(v["raw"], "", [])
            d = C.find_saved(nm) if r["status"] == "saved" else None
            rp[f"{k} ({mode})"] = {"status": r["status"], "주제어": d and d["anchors"], "칭찬": d and d["pos_words"],
                                   "불만": d and d["neg_words"], "검색 단어": d and C.spec_of(d)["words"], "안내": B.notice(r)}
    ok6 = all(rp[f"{k} (A)"]["status"] in ("failed", "absent") for k in replay) and \
        all(rp[f"{k} (B)"]["status"] == "saved" and rp[f"{k} (B)"]["검색 단어"] and
            all(any(a in w for a in rp[f"{k} (B)"]["주제어"]) for w in rp[f"{k} (B)"]["검색 단어"]) for k in replay) and \
        "편리" not in (rp["T4 용기 (B)"]["검색 단어"] or []) and "불편" not in (rp["T4 용기 (B)"]["검색 단어"] or [])
    check("실패 3건 재생: 그때 출력(주제어 없음)은 저장 안 됨 · 주제어를 주면 평가어 없이 주제어로만 찾음", ok6, rp)
    # 주제어가 모두 리뷰 0건 → 저장하지 않고 "리뷰에 그 말이 없음"
    B.draft_llm = fake_draft(draft(name="없는말시험", pos_words=["없는말시험없"], neg_words=["없는말시험있"], anchors=["없는말시험"]))
    B.fix_llm = fake_fix([(["없는말시험없"], []), (["없는말시험없"], [])])
    ra = B.build("없는말시험 있어?", "", [])
    check("주제어가 모두 0건 → 저장 안 함 · '리뷰에 그 말이 없음' 안내", ra["status"] == "absent" and not C.find_saved("없는말시험")
          and "찾지 못했어요" in B.notice(ra), B.notice(ra))
    # 판별 설명이 비면 저장하지 않음 (pos · neg 단어가 비는 것은 허용)
    B.draft_llm = fake_draft(draft(name="설명빈시험", pos_words=["펌핑"], neg_words=[], anchors=["펌핑"], desc_neg=""))
    B.fix_llm = fake_fix([(["펌핑"], []), (["펌핑"], [])])
    rd = B.build("설명빈시험", "", [])
    check("판별 설명 desc_neg가 비면 저장 안 함 (고치기에서 채우지 않았을 때)", rd["status"] == "failed", rd["status"])
    # 경계 규칙 · core_words
    from graph.needs import word_in
    wb = {"공백 넘어 낱말 중간에서 시작('사용 기간'의 '용기') 버림": not word_in("사용 기간이 짧아요", "용기"),
          "띄어 쓴 말('피부 결')은 찾음": word_in("피부 결이 좋아요", "피부결"),
          "낱말 안의 말('잡티커버')은 찾음": word_in("잡티커버 좋아요", "커버"),
          "제외 낱말 자리는 버림": not word_in("용기 내어서 샀어요", "용기", ["용기내"]),
          "core_words: 표현 전체에서 후보": C.core_words("쓰기 편한 용기") == ["쓰기", "편한", "용기"],
          "실제 리뷰 문장 고를 말: 꾸미는 말 꼴 뒤로 · 드문 말 먼저": C.review_snippets("쓰기 편한 용기", "")["word"] == "용기"}
    check("경계를 넘어 걸리는 말 제외 · 핵심어 후보 (6경우)", all(wb.values()), wb)

    # 6-m. (11-30 olive_docs 결정 5 (나)) 재사용 기록: 차단 없음 · 결과와 운영 로그에 숫자 · dry_run에서도 판단 칸
    import os as _os
    n_log = sum(1 for _ in open(C.REUSE_LOG)) if _os.path.exists(C.REUSE_LOG) else 0
    B.draft_llm = fake_draft(draft(name="속당김시험", same_as="보습", target="피부 속 수분", timing="바른 뒤 겉모습",
                                   direction="없기를 바람"))
    rr1 = B.build("속당김시험", "", [])
    st = B.subgraph().invoke({"raw": "속당김시험", "question": "", "products": [], "dry_run": True})
    rr2 = st["result"]
    n_log2 = sum(1 for _ in open(C.REUSE_LOG))
    us = rr1.get("reuse") or {}
    check("재사용 기록: 차단 없이 재사용 · n · X 라벨 수 · lift · 상대 lift · 순위 · 1위 열 · 운영 로그 한 줄 · dry_run에도 판단 칸",
          rr1["status"] == "reused" and all(k in us for k in ("n", "x_labels", "lift", "rel_lift", "x_rank", "top"))
          and n_log2 == n_log + 1 and rr2["judge"]["same_as"] == "보습" and rr2["judge"]["timing"] == "바른 뒤 겉모습"
          and "reuse" in rr2 and B.BUILD_LOG[-1]["judge"]["same_as"] == "보습",
          {"reuse": {k: us.get(k) for k in ("word", "n", "x", "x_labels", "lift", "rel_lift", "x_rank", "of", "top", "top_lift")},
           "dry_run judge": rr2.get("judge"), "dry_run status": rr2.get("status")})

    # 6-h. (11-30 olive_docs 결정 2) 겹침 검사를 정의 문장까지: NeedDef 설명 · 동의어 예시, rag/instant 판별 설명, data/relabel_v2 판별 설명
    #   기준: 시험 질문(공백 뺌)과 6글자 이상 같은 조각. 겹침이 나오면 고치지 않고 목록만 보고 (사용자가 정함)
    from graph.needs_lexicon import NEEDS
    from rag.instant import ASPECT_DESC
    from data.relabel_v2 import DESC as RDESC
    qs = [t for c in json.load(open("eval/intake_cases.json")) for t in c["turns"]]
    for f in ("eval/criteria_cases.json", "eval/heldout_cases.json", "eval/heldout_cases_v2.json", "eval/heldout_cases_v3_moisture.json"):
        qs += [c["q"] for c in json.load(open(f))["cases"]]
    qs = [q.replace(" ", "") for q in qs]

    def ov6(text):
        t = text.replace(" ", "")
        return sorted({t[k:k + 6] for k in range(len(t) - 5) if any(t[k:k + 6] in q for q in qs)})
    defs = {**{f"NeedDef {n.key} 설명": n.description for n in NEEDS}, **{f"NeedDef {n.key} 예시": n.examples for n in NEEDS},
            **{f"instant {k}": v for k, v in ASPECT_DESC.items()}, **{f"relabel_v2 {k}": v for k, v in RDESC.items()}}
    hits6 = {k: ov6(v) for k, v in defs.items() if ov6(v)}
    check("보습 설명(바꾼 문장)이 시험 질문과 6글자 이상 겹치지 않음", not ov6(next(n.description for n in NEEDS if n.key == "보습")))
    check("정의 문장 전체가 시험 질문과 6글자 이상 겹치지 않음 (실패면 목록만 보고 · 고치지 않음)", not hits6, hits6)

    # 7. 에이전트: 처음 보는 기준이면 계산 전에 알림 (한 턴에 한 번)
    from graph import agent_tools as A
    cond = {"needs_state": {"other_needs": ["완전처음시험", "향"], "needs_carried": False}}
    check("에이전트: 처음 보는 기준만 골라 알림 대상", A._unknown_criteria(cond) == ["완전처음시험"], A._unknown_criteria(cond))

    # 정리
    sql("DELETE FROM review_aspects_extra WHERE aspect LIKE 'ai:%%시험%%'")
    sql(f"DROP TABLE IF EXISTS {C.TABLE}")
    # 시험이 만든 라벨만 셈 (11-30부터 실제 DB에 진짜 AI 기준 라벨이 있음 — 전에는 ai: 전체를 세서 실패했음)
    left = sql("SELECT count(*) FROM review_aspects_extra WHERE aspect LIKE 'ai:%%시험%%'")[0][0]
    check("정리: 시험 라벨 · 시험 테이블 지움", left == 0, {"시험 라벨 남은 수": left})
    check("임베딩 호출 0", CALLS["embedding"] == 0, CALLS)
    json.dump({"results": RESULTS, "calls": CALLS}, open("eval/stage_logs/criteria_unit_check.json", "w"),
              ensure_ascii=False, indent=1, default=str)
    print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과 · 호출 {CALLS}")


if __name__ == "__main__":
    main()
