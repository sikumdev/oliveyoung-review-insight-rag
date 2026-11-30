"""
eval/question_form_check.py
문제 5 '끝말만 넘김' 고침 확인 (11-30, 돈 0 · DB 쓰기 없음) — 순수 함수만 부름
  1) 사전 ① 나쁜 쪽 줄기 + 묻는 말투: 7개 기준마다 예/아니오 질문 · 설명 문장은 안 잡힘 · 발림성 헷갈림 · 줄기 근거(설명 · 예시)
  2) 물은 표현을 사용자 원문 구간으로 되돌림 · 나뉘어야 할 질문 · 하나로 묶일 질문
  시험 문장은 이 파일에만 있음 (코드에 넣지 않음)
    python eval/question_form_check.py   → stage_logs/question_form_check.json
"""
import json
import sys

sys.path.insert(0, ".")
from graph.needs_lexicon import find_hits, NEEDS  # noqa: E402
from graph.needs import compact  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + json.dumps(detail, ensure_ascii=False)) if detail else "")


def needs_of(t, blank=None):
    return sorted({h.key for h in find_hits(t, blank=blank) if h.kind == "need"})


def keys_of(t, blank=None):
    return [(h.kind, h.key, h.raw) for h in find_hits(t, blank=blank)]


def part1():
    # 줄기 근거: 나쁜 쪽 낱말은 그 기준의 설명 · 예시에 있는 말만
    bad_src = [(n.key, b) for n in NEEDS for b, _ in n.bad if compact(b) not in compact(n.description + n.examples)]
    check("나쁜 쪽 줄기는 모두 그 기준의 설명 · 예시에 있는 낱말", not bad_src and all(n.bad for n in NEEDS), bad_src)
    q = {  # 7개 기준마다 나쁜 쪽 예/아니오 질문 (가짜 제품 이름 A)
        "보습": "A 바르면 얼굴 당겨?", "발림성": "A 펴 바를 때 뻑뻑해요?", "자극없음": "A 쓰면 트러블 나?",
        "산뜻함": "A 끈적여?", "백탁없음": "A 하얗게 떠?", "밀림없음": "A 위에 파운데이션 바르면 들떠?",
        "번들거림없음": "A 바르면 기름져요?",
    }
    got = {k: needs_of(t) for k, t in q.items()}
    check("7개 기준 나쁜 쪽 질문 → 그 기준", all(got[k] == [k] for k in q), got)
    st = {"피부가 번들거려서 고민이에요": [], "건조한 피부인데 괜찮아?": [], "트러블 피부라 걱정돼요": [],
          "끈적임 싫어해요": []}
    got2 = {t: needs_of(t) for t in st}
    check("설명 · 피부 상태 문장은 나쁜 쪽 질문으로 안 잡힘", all(got2[t] == v for t, v in st.items()), got2)
    conf = {"뭉침 없이 잘 펴 발라지는 거 있어?": "밀림없음 아님", "눈 따가워?": "자극없음 아님(눈시림)"}
    g3 = {t: keys_of(t) for t in conf}
    check("헷갈림: '뭉침 없이 펴 발라지는'은 화장 궁합 아님 · '눈 따가워?'는 순함 아님(눈시림)",
          "밀림없음" not in needs_of("뭉침 없이 잘 펴 발라지는 거 있어?")
          and needs_of("눈 따가워?") == [] and any(k == "눈시림" for _, k, _ in keys_of("눈 따가워?")), g3)
    check("제품 이름 속 낱말은 지운 뒤 찾음", needs_of("가짜백탁 크림 써도 돼?", blank=["가짜백탁 크림"]) == [])


def part2():
    from graph.needs import restore_items
    cases = [
        # (사용자 말, 제품 이름, AI가 넘긴 표현, 기대)
        ("셀퓨전씨 레이저 UV 썬스크린 바르고 운동해도 버텨?", ["셀퓨전씨 레이저 UV 썬스크린"], ["운동해도 괜찮은", "버텨"], ["운동해도 버텨"]),
        ("바이오힐 보 콜라겐 톤업 선크림 바른 게 한낮이면 녹아내려?", ["바이오힐 보 콜라겐 톤업 선크림"],
         ["한낮에 녹아내리는", "녹아내려"], ["한낮이면 녹아내려"]),
        ("산뜻하고 향 없고 오래 버텨?", [], ["향 없는", "오래 버티는"], ["향 없고", "오래 버텨"]),
        ("A 위에 쿠션 올리면 들떠?", ["A"], ["들떠"], ["위에 쿠션 올리면 들떠"]),
        ("A 지어낸말 어때?", ["A"], ["전혀 없는 말"], []),
    ]
    out = {}
    for text, names, items, want in cases:
        got = restore_items(items, text, names)
        out[text] = {"넘긴 것": items, "되돌린 것": got, "기대": want, "ok": got == want}
    check("물은 표현을 사용자 원문 구간으로 (조건 + 현상 한 덩어리 · 나뉠 것은 나뉨 · 지어낸 말 버림)",
          all(v["ok"] for v in out.values()), out)
    # 질문 해석 프롬프트의 형식 예(조건 + 현상 한 덩어리)가 코드 되돌리기 결과와 같음 · 시험 문항과 6글자 겹침 없음
    from graph.prompts import INTAKE_SYSTEM
    ex_line = '"A 바르고 등산하면 OO 돼?" → ["등산하면 OO 돼"]'
    # 12-01: v3.1은 같은 예를 객체 꼴로 (term이 같은 덩어리)
    ex_obj = '"A 바르고 등산하면 OO 돼?" → [{"term": "등산하면 OO 돼"'
    files = ("eval/intake_cases.json", "eval/criteria_cases.json", "eval/heldout_cases.json", "eval/heldout_cases_v2.json",
             "eval/heldout_cases_v3_moisture.json", "eval/regression.py")
    tests = "".join(open(f).read() for f in files).replace(" ", "")
    c = ex_line.replace(" ", "")
    ov = [c[k:k + 6] for k in range(len(c) - 5) if c[k:k + 6] in tests]
    check("질문 해석 형식 예: 조건 + 현상 한 덩어리 · 코드 되돌리기와 같은 결과 · 시험 문항과 6글자 겹침 없음",
          (ex_line in INTAKE_SYSTEM or ex_obj in INTAKE_SYSTEM) and restore_items(["OO 돼"], "A 바르고 등산하면 OO 돼?", ["A"]) == ["등산하면 OO 돼"] and not ov,
          {"되돌리기": restore_items(["OO 돼"], "A 바르고 등산하면 OO 돼?", ["A"]), "겹침": ov})
    # 넓힌 구간으로 사전을 다시 찾음: 7개 기준이면 기준 만들기로 가지 않음
    from graph.needs import refine_needs
    r = refine_needs([], [], ["들떠"], "A 위에 쿠션 올리면 들떠?", [])
    check("넓힌 구간에서 7개 기준이 잡히면 그 기준으로 (기준 만들기로 안 감)", r[0] == ["밀림없음"] and r[2] == [], r)


def part3():
    """11-30 사용자 결정: 줄 세우기 질문은 추천 안 함 안내로 (제품 이름 없을 때만)"""
    from graph.nodes import wants_recommend
    want = {"30개 중에 백탁 제일 적은 거 뭐야?": True, "백탁 가장 없는 선크림은?": True, "평균보다 백탁 좋은 제품 알려줘": True,
            "닥터지랑 구달 중 백탁 덜한 건?": False, "아누아 어성초랑 풀리 쌀 세라 중에 제일 촉촉한 건?": False,
            "닥터지 제일 좋은 점이 뭐야?": False}
    got = {t: wants_recommend(t) for t in want}
    check("줄 세우기 말 + 제품 이름 없음 → 추천 요청 · 제품 이름 둘(비교) · 하나(요약)는 아님", got == want, got)


def part4():
    """11-30 시험 문제 2: 에이전트 비교 · 요약 도구 고르기 — 도구 설명 · 시스템 프롬프트 v2 (코드 규칙 없음)"""
    from graph.agent_graph import AGENT_PROMPT_VERSIONS, AGENT_SYSTEM, _V2_EXAMPLES, _V2_COMPARE_LINE
    from graph.agent_tools import compare_products, summarize_product
    sc = compare_products.tool_call_schema.model_json_schema()["properties"]["products"]
    files = ("eval/intake_cases.json", "eval/intake_cases_v2.json", "eval/criteria_cases.json", "eval/heldout_cases.json",
             "eval/heldout_cases_v2.json", "eval/heldout_cases_v3_moisture.json", "eval/heldout_cases_v4.json", "eval/regression.py")
    tests = "".join(open(f).read() for f in files).replace(" ", "")
    old_sent = "기준별 우세 / 약간 우세 / 비슷 판정은 코드가 전체 사용자 리뷰 숫자로 정한다."     # v1부터 있던 문장 (새로 쓴 글만 검사)
    new = (_V2_EXAMPLES + _V2_COMPARE_LINE + compare_products.description.replace(old_sent, "")
           + summarize_product.description).replace(" ", "")
    # 도구 이름(compare_products 등 영어 식별자)은 빼고 한글이 든 조각만
    ov = sorted({new[k:k + 6] for k in range(len(new) - 5) if new[k:k + 6] in tests and any("가" <= ch <= "힣" for ch in new[k:k + 6])})
    ok = {"v3 운영 · v1 보관": AGENT_SYSTEM == AGENT_PROMPT_VERSIONS["v3"] and AGENT_PROMPT_VERSIONS["v1"] != AGENT_SYSTEM,
          "v2에 '각각 → 요약 각각' · '둘 중 → 비교 1번'": "각각 어때" in _V2_EXAMPLES and "compare_products 1번" in _V2_EXAMPLES,
          "v2에서 '닥터지랑 구달 각각' 예 빠짐": "닥터지랑 구달 각각" not in AGENT_SYSTEM,
          "비교 스키마 2~4개": sc.get("minItems") == 2 and sc.get("maxItems") == 4,
          "도구 설명: 요약은 하나만 · 비교는 '비교' 말 없어도": "하나" in summarize_product.description and "'비교'라는 말이 없어도" in compare_products.description,
          "시험 문항과 6글자 겹침 없음": not ov}
    check("에이전트 도구 고르기 v2 (6경우)", all(ok.values()), {**ok, "겹침": ov})


def part5():
    """12-01 캐시 버그 재현: nudge가 붙은 질문 두 개를 이어서 보내도 질문 해석이 섞이지 않음 (가짜 LLM, 돈 0)
    전: nudge id가 늘 'nudge' → 질문 해석 캐시 열쇠가 겹쳐 둘째 질문이 첫 질문 결과를 받음, nudge 글이 LLM에 사용자 말로 들어감"""
    from langchain_core.messages import HumanMessage, AIMessage
    import graph.llm as L
    from graph import agent_tools as A
    from graph.prompts import IntakeResult
    from graph.memory import is_system_note
    seen = []

    class Fake:
        def with_structured_output(self, schema, **kw):
            class I:
                def invoke(self_, msgs):
                    users = [m.content for m in msgs if getattr(m, "type", "") == "human"]
                    seen.append(users)
                    last = users[-1] if users else ""
                    return IntakeResult(query_type="필터해석", needs_skin_type=False, rewritten_question=last,
                                        asked_terms=[last.split()[-1]] if last else [], other_needs=[])
            return I()
    old = L.get_llm
    L.get_llm = lambda *a, **k: Fake()
    A._V1_CACHE.clear(); A._V1_ASKED.clear()
    nudge = "(시스템) 범위 안 질문입니다. 답하거나 되묻기 전에 알맞은 도구를 먼저 부르세요."
    try:
        outs = []
        for i, q in enumerate(["가나 첫질문말", "다라 둘째질문말"]):
            st = {"messages": [HumanMessage(content=q, id=f"u{i}"), AIMessage(content=""), HumanMessage(content=nudge, id="nudge")]}
            A.extract_needs_v1(st)
            outs.append({"asked_기록": A._V1_ASKED.get("u%d" % i), "user_key": A.user_key(st["messages"]),
                         "skin": A.v1_skin(st)})
    finally:
        L.get_llm = old
    ok = {"질문마다 해석이 따로 (캐시 섞임 없음)": outs[0]["asked_기록"] == ["첫질문말"] and outs[1]["asked_기록"] == ["둘째질문말"],
          "LLM은 두 번 불림 (둘째가 첫째 캐시를 받지 않음)": len(seen) == 2,
          "nudge 글은 LLM에 사용자 말로 안 들어감": all(nudge not in u for us in seen for u in us),
          "열쇠 = 실제 사용자 메시지 id": [o["user_key"] for o in outs] == ["u0", "u1"],
          "nudge 판별 (옛 id 'nudge' · 새 'nudge-…' · '(시스템)' 글)": is_system_note(HumanMessage(content="x", id="nudge"))
          and is_system_note(HumanMessage(content="x", id="nudge-ab12")) and is_system_note(HumanMessage(content="(시스템) y", id="z"))
          and not is_system_note(HumanMessage(content="닥터지 어때?", id="u9"))}
    check("캐시 버그 재현: nudge가 붙은 두 질문이 섞이지 않음 (5경우, 가짜 LLM)", all(ok.values()), {**ok, "LLM이 받은 사용자 말": seen})


def part6():
    """12-01 질문 해석 v3 (말투 3단계): 물은 표현마다 기준을 고르는 칸(asked_items) — 가짜 LLM, 돈 0
    지어낸 낱말('누리하게' 등)을 써서 사전 ①로는 안 잡히는 표현이 AI의 고름으로 7개에 들어가는지 확인"""
    from langchain_core.messages import HumanMessage
    import graph.llm as L
    from graph import agent_tools as A
    from graph import prompts as P
    from graph.needs import refine_needs
    from graph.needs_lexicon import find_hits
    seen = {}
    plan = {}

    class Fake:
        def with_structured_output(self, schema, **kw):
            seen["schema"] = schema
            class I:
                def invoke(self_, msgs):
                    seen["system"] = msgs[0].content
                    last = [m.content for m in msgs if getattr(m, "type", "") == "human"][-1]
                    return schema(query_type="필터해석", needs_skin_type=False, rewritten_question=last,
                                  asked_items=[P.AskedItem(term=t, criterion=c) for t, c in plan[last]], other_needs=[])
            return I()
    old = L.get_llm
    L.get_llm = lambda *a, **k: Fake()
    A._V1_CACHE.clear()
    try:
        q1 = "닥터지 누리하게 남아?"
        plan[q1] = [("누리하게 남아", "보습")]
        r1 = A.extract_needs_v1({"messages": [HumanMessage(content=q1, id="v3a")]})
        q2 = "닥터지 부루룩해?"
        plan[q2] = [("부루룩해", "7개 밖")]
        r2 = A.extract_needs_v1({"messages": [HumanMessage(content=q2, id="v3b")]})
        q3 = "닥터지 쿠쿠해?"
        plan[q3] = [("지어낸 말", "보습")]
        r3 = A.extract_needs_v1({"messages": [HumanMessage(content=q3, id="v3c")]})
    finally:
        L.get_llm = old
    # 사전 ②(7개 밖) 표현이 든 말에 AI가 7개를 골라도 끼워 맞추지 않음
    other_word = next(w for w in ["향", "흡수", "지속력"] if any(h.kind == "other" for h in find_hits(w + " 어때")))
    r4 = refine_needs([], [], [], f"닥터지 {other_word} 어때?", [], asked_terms=[other_word], asked_choices=[(other_word, "산뜻함")])
    fields = list(P.IntakeResultV3.model_fields)
    v3 = P.INTAKE_V3_RULES + P._V3_ASKED_HEAD
    x = v3.replace(" ", "")
    ban = ["땅겨", "개기름", "빨개", "얹히", "뭉개", "뒤집어", "때처럼"]
    held = "".join(c["q"] for c in json.load(open("eval/heldout_phrasing_v2.json"))["cases"]).replace(" ", "")
    ov = sorted({x[k:k + 6] for k in range(len(x) - 5) if x[k:k + 6] in held})
    ok = {"운영 v3 계열 · 구조화 칸 = IntakeResultV3": P.INTAKE_PROMPT_TAG in ("v3", "v3.1") and seen.get("schema") is P.IntakeResultV3,
          "asked_items가 other_needs · needs보다 먼저": fields.index("asked_items") < fields.index("other_needs") < fields.index("needs"),
          "보내는 글에 v3 규칙 · asked_items 안내 (asked_terms 안내는 없음)": P.INTAKE_V3_RULES in seen.get("system", "")
          and P._V3_ASKED_HEAD in seen.get("system", "") and P._V2_ASKED_HEAD not in seen.get("system", ""),
          "AI가 7개를 고른 표현 → 그 기준 (사전에 없는 말이어도)": r1[0] == ["보습"] and r1[1] == ["누리하게 남아"] and r1[2] == [],
          "'7개 밖'을 고른 표현 → other_needs": r2[0] == [] and r2[2] == ["부루룩해"],
          "질문에 없는 표현은 버림 (근거 검사 그대로)": r3[0] == [] and r3[2] == [],
          "사전 ② 표현에 7개를 골라도 끼워 맞추지 않음": r4[0] == [] and other_word in "".join(r4[2]),
          "v2 그대로 (asked_terms 칸 · 글)": "asked_terms" in P.IntakeResult.model_fields and P._V2_ASKED_HEAD in P.INTAKE_SYSTEM_V2,
          "v3 새 글: 금지어 없음 · 새 held-out과 6글자 겹침 0": not [w for w in ban if w in x] and not ov}
    check("질문 해석 v3 — 물은 표현마다 기준 고르기 (9경우, 가짜 LLM)", all(ok.values()),
          {**ok, "결과": [r1, r2, r3, r4], "사전 ② 낱말": other_word, "겹침": ov})


def part7():
    """12-01 v3 빈 칸 검토 후 (돈 0): 버전별 스키마 스냅샷 · strict 변환 · 원본 받기 · 형식 예 꼴"""
    from openai.lib._pydantic import to_strict_json_schema
    from langchain_core.messages import AIMessage
    from graph import prompts as P
    old = P.INTAKE_PROMPT_TAG
    snap = {}
    try:
        for tag in ("v2", "v2.1", "v3", "v3.1", "v3.2"):
            P.INTAKE_PROMPT_TAG = tag
            M = P.intake_model()
            sch = M.model_json_schema()
            props = list(sch["properties"])
            ask = "asked_items" if "asked_items" in props else "asked_terms"
            try:
                strict_ok = ask in to_strict_json_schema(M)["required"]
            except Exception as e:
                strict_ok = f"ERR {e}"
            snap[tag] = {"칸": ask, "필수": ask in sch.get("required", []), "needs보다 앞": props.index(ask) < props.index("needs"),
                         "other_needs보다 앞": props.index(ask) < props.index("other_needs"), "strict 변환": strict_ok,
                         "strict로 부름": tag in P.INTAKE_STRICT_TAGS}
    finally:
        P.INTAKE_PROMPT_TAG = old
    v31, v21 = P.INTAKE_PROMPT_VERSIONS["v3.1"], P.INTAKE_PROMPT_VERSIONS["v2.1"]
    i = v31.find(P._V3_ASKED_HEAD)
    under = v31[i:v31.find("- other_needs", i)]
    # 원본 받기: include_raw dict → (파싱, 원본 글)
    m = P.IntakeResult(query_type="기타", needs_skin_type=False, rewritten_question="x", asked_terms=["가"], other_needs=[])
    pr, raw = P.unpack_structured({"raw": AIMessage(content='{"asked_terms": ["가"]}'), "parsed": m, "parsing_error": None})
    try:
        P.unpack_structured({"raw": AIMessage(content="{}"), "parsed": None, "parsing_error": "bad"})
        perr = False
    except ValueError:
        perr = True
    ok = {"모든 버전: 물은 표현 칸이 필수 · other_needs · needs 앞 · strict 변환 됨": all(
              v["필수"] and v["needs보다 앞"] and v["other_needs보다 앞"] and v["strict 변환"] is True for v in snap.values()),
          "v3 · v3.1 = asked_items, v2 · v2.1 = asked_terms": [snap[t]["칸"] for t in ("v2", "v2.1", "v3", "v3.1")]
          == ["asked_terms", "asked_terms", "asked_items", "asked_items"],
          "strict는 v3.1 · v3.2만": [t for t, v in snap.items() if v["strict로 부름"]] == ["v3.1", "v3.2"],
          "v3.2 = v3.1 + 항목 뜻 줄 한 곳": P.INTAKE_PROMPT_VERSIONS["v3.2"] == v31.replace(P._ITEM_LINE, P._ITEM_LINE + P._V32_ITEM_MEANING)
          and snap["v3.2"]["칸"] == "asked_items",
          "v3.1: asked_items 안내 아래 형식 예가 객체 꼴 (글자 목록 꼴 없음)": P._V31_ASKED_EX in under and P._V2_ASKED_EX not in v31,
          "v2.1 = v2 + v3 규칙 글 (asked_terms 안내 그대로)": v21 == P.INTAKE_SYSTEM_V2.replace(P.INTAKE_NEG_RULE, P.INTAKE_NEG_RULE + "\n" + P.INTAKE_V3_RULES)
          and P._V2_ASKED_HEAD in v21 and "asked_items" not in v21,
          "원본 받기: 파싱 결과 · 원본 글 · 파싱 실패는 오류": pr is m and raw == '{"asked_terms": ["가"]}' and perr}
    check("질문 해석 v3.1 · v2.1 스키마 스냅샷 · strict · 원본 기록 (6경우)", all(ok.values()), {**ok, "스냅샷": snap})


def part8():
    """12-01 0단계: AI가 말끝만 바꿔 적은 물은 표현 → 원문 구간으로 맞춤 (A안). 시험 낱말은 held-out과 겹치지 않는 지어낸 말"""
    from graph.needs import align_term, refine_needs
    q = "가나다 바르고 저녁 되면 볼이 잔뜩 말라?"
    ok = {"AI 말끝 2글자 다름 → 원문 구간": align_term("볼이 잔뜩 마르", q) == "볼이 잔뜩 말라",
          "AI 존댓말 말끝 3글자 → 원문 구간": align_term("손등에 묵직하게 끌리나요", "가나다 손등에 묵직하게 끌려?") == "손등에 묵직하게 끌려",
          "AI 말끝 4글자 이상은 버림": align_term("손등에 묵직하게 끌리는건가요", "가나다 손등에 묵직하게 끌려?") == "",
          "원문 말끝 3글자 이상은 버림": align_term("손등에 묵직하게 끌리", "가나다 손등에 묵직하게 끌려버려?") == "",
          "공통 구간이 AI 표현 맨 앞이 아니면 버림 (지어낸 말)": align_term("뭉침이 생기나요", "가나다 위에 쿠션 올리면 때처럼 일어나?") == "",
          "공통 구간 3글자 미만은 버림": align_term("볼이 마르", "가나다 볼이 말라?") == "",
          "말끝이 두 낱말에 걸치면 버림": align_term("볼이 잔뜩 마르 나요", q) == "",
          "refine_needs: 맞춘 원문 구간을 근거로, 고른 기준대로":
              refine_needs([], [], [], q, [], asked_terms=["볼이 잔뜩 마르"], asked_choices=[("볼이 잔뜩 마르", "보습")])[:2]
              == (["보습"], ["볼이 잔뜩 말라"]),
          "refine_needs: 지어낸 말은 여전히 버림":
              refine_needs([], [], [], "가나다 위에 쿠션 올리면 때처럼 일어나?", [], asked_terms=["뭉침이 생기나요"],
                           asked_choices=[("뭉침이 생기나요", "밀림없음")])[0] == []}
    check("0단계 활용형 맞춤 align_term (9경우)", all(ok.values()), ok)


def part9():
    """12-01 질문 해석 v4 (돈 0): 출력 칸 asked_items 하나 — 스키마 스냅샷 · strict 변환 · 가짜 LLM으로 needs · other_needs를 코드가 만듦
    지어낸 낱말을 써서 사전으로는 안 잡히는 표현이 AI의 고름대로 들어가는지 확인"""
    from openai.lib._pydantic import to_strict_json_schema
    from langchain_core.messages import HumanMessage
    import graph.llm as L
    from graph import agent_tools as A
    from graph import prompts as P
    from graph import nodes as Nd
    from graph.needs import intake_inputs, ai_other_terms
    M = P.IntakeResultV4
    sch = M.model_json_schema()
    item = sch["$defs"]["AskedItemV4"]
    try:
        st = to_strict_json_schema(M)
        strict_ok = st["required"] == list(sch["properties"]) and "asked_items" in st["required"]
    except Exception as e:
        strict_ok = f"ERR {e}"
    v4 = P.INTAKE_SYSTEM_V4
    added = "".join(ln for ln in v4.split("\n") if ln not in P.INTAKE_SYSTEM_V31.split("\n")) + P.CRITERION_V4_DESC + \
        M.model_fields["asked_items"].description + P.AskedItemV4.model_fields["term"].description
    x = compact(added)
    held = "".join(compact(c["q"]) for c in json.load(open("eval/heldout_phrasing_v3.json"))["cases"])
    ov5 = sorted({x[k:k + 5] for k in range(len(x) - 4) if x[k:k + 5] in held})
    seen, plan = {}, {}

    class Fake:
        def with_structured_output(self, schema, **kw):
            seen["schema"], seen["kw"] = schema, kw
            class I:
                def invoke(self_, msgs):
                    seen["system"] = msgs[0].content
                    last = [m.content for m in msgs if getattr(m, "type", "") == "human"][-1]
                    return {"parsed": schema(query_type="필터해석", needs_skin_type=False, rewritten_question=last,
                                             asked_items=[P.AskedItemV4(term=t, criterion=c) for t, c in plan[last]]),
                            "raw": None, "parsing_error": None}
            return I()
    old = (L.get_llm, P.INTAKE_PROMPT_TAG, P.INTAKE_SYSTEM)
    L.get_llm = lambda *a, **k: Fake()
    P.INTAKE_PROMPT_TAG, P.INTAKE_SYSTEM = "v4", P.INTAKE_SYSTEM_V4
    A._V1_CACHE.clear()
    try:
        q1 = "가나다 누리하게 남아요?"
        plan[q1] = [("누리하게 남아요", "보습")]
        r1 = A.extract_needs_v1({"messages": [HumanMessage(content=q1, id="v4a")]})
        q2 = "가나다 부루룩해?"
        plan[q2] = [("부루룩해", "7개 밖")]
        r2 = A.extract_needs_v1({"messages": [HumanMessage(content=q2, id="v4b")]})
        q3 = "가나다 쿠쿠해?"
        plan[q3] = [("지어낸 말", "보습")]
        r3 = A.extract_needs_v1({"messages": [HumanMessage(content=q3, id="v4c")]})
        q4 = "가나다 바르면 볼이 잔뜩 말라?"        # 0단계 활용형 맞춤과 함께
        plan[q4] = [("볼이 잔뜩 마르나", "보습")]     # AI 쪽 말끝 3글자 (A안 상한)
        r4 = A.extract_needs_v1({"messages": [HumanMessage(content=q4, id="v4d")]})
        sys_sent = seen.get("system", "")
        sch_used, kw_used = seen.get("schema"), seen.get("kw", {})
    finally:
        L.get_llm, P.INTAKE_PROMPT_TAG, P.INTAKE_SYSTEM = old
        A._V1_CACHE.clear()
    m2 = M(query_type="필터해석", needs_skin_type=False, rewritten_question="x",
           asked_items=[P.AskedItemV4(term="부루룩해", criterion="7개 밖"), P.AskedItemV4(term="누리하게", criterion="보습")])
    ok = {"스냅샷: v4 칸 = 7개 (needs · other_needs · asked_terms 없음)": list(sch["properties"]) == [
              "query_type", "needs_skin_type", "skin_type", "skin_tone", "products_mentioned", "rewritten_question", "asked_items"],
          "스냅샷: asked_items 필수 · 항목 = term · criterion, criterion은 7개 + '7개 밖'": "asked_items" in sch["required"]
          and list(item["properties"]) == ["term", "criterion"]
          and item["properties"]["criterion"]["enum"] == ["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음", "7개 밖"],
          "criterion 설명에 7개 기준 뜻이 하나씩 · 밀림없음 = 위에 올린 화장": all(f"{k} = " in P.CRITERION_V4_DESC for k in
              ["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음"]) and "위에 올린 화장" in P.CRITERION_V4_DESC,
          "strict 변환 됨 · v4는 strict로 부름": strict_ok is True and "v4" in P.INTAKE_STRICT_TAGS,
          "v4 글: requested · quote · other_needs 안내 없음, 'OO 없는' 형식 예 없음": not any(w in v4 for w in ["requested", "quote", "other_needs", '"OO 없는 선크림"']),
          "v4 글: 발림성 / 산뜻함 경계 · term 말끝 그대로 안내": "발림성과 산뜻함:" in v4 and "말끝 · 높임말을 바꾸지 않음" in v4,
          "v4에서 새로 쓴 글: held-out v3와 5글자 겹침 0": not ov5,
          "가짜 LLM: v4 스키마 · v4 글 · strict로 부름": sch_used is M and sys_sent == P.INTAKE_SYSTEM_V4 and kw_used.get("strict") is True,
          "AI가 7개를 고른 표현 → 코드가 needs로": r1[0] == ["보습"] and r1[1] == ["누리하게 남아요"] and r1[2] == [],
          "'7개 밖'을 고른 표현 → 코드가 other_needs로": r2[0] == [] and r2[2] == ["부루룩해"],
          "질문에 없는 표현은 버림": r3[0] == [] and r3[2] == [],
          "활용형만 바뀐 표현 → 원문 구간으로 맞춰 그 기준": r4[0] == ["보습"] and r4[1] == ["볼이 잔뜩 말라"],
          "intake_inputs: v4는 빈 needs · other (고름으로만)": intake_inputs(m2, ["x"]) == ([], [], []),
          "ai_other_terms: v4는 '7개 밖' 고름만": ai_other_terms(m2) == ["부루룩해"],
          "워크플로 범위 판단이 v4 결과로 오류 없이 돎": isinstance(Nd._not_out_of_scope(m2, [], "가나다 부루룩해?"), str)}
    check("질문 해석 v4 — 스키마 스냅샷 · strict · 가짜 LLM (15경우)", all(ok.values()), {**ok, "결과": [r1, r2, r3, r4], "겹침": ov5})


if __name__ == "__main__":
    part9()
    part8()
    part7()
    part6()
    part5()
    part4()
    part3()
    part1()
    try:
        part2()
    except ImportError as e:
        check("2) restore_items 아직 없음", False, str(e))
    json.dump({"results": RESULTS}, open("eval/stage_logs/question_form_check.json", "w"), ensure_ascii=False, indent=1)
    print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과")
