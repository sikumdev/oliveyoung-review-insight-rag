"""
graph/needs.py
원하는 기준(user_needs · other_needs)의 검사 · 보충 · 대화 동안 유지

워크플로(intake)와 에이전트(도구 안 쓰기 전 검사)가 같이 쓴다.

검사 순서
  1. 필드별 판별 결과 검사 (needs_from_breakdown)
     - requested=true + 근거 문구가 사용자 말에 실제로 있음
     - 질문 전체를 통째로 근거로 쓴 것, 같은 문구를 여러 기준에 쓴 것은 버림
  2. 표현 사전으로 보충 · 정리 (refine_needs)
     - 근거 문구가 사전 ②(7개 밖) 표현이면 그 기준을 버리고 other_needs로 ("눈물 안 나는" → 자극없음 같은 끼워 맞춤)
     - 이번 질문에 사전 ① 표현이 있는데 그 기준이 빠졌으면 추가 (근거 = 질문에 있는 그 표현 그대로)
     - 이번 질문에 사전 ② 표현이 있는데 other_needs에 없으면 추가
     - other_needs 중 채택된 기준의 근거 문구와 글자가 많이 겹치거나, 사전 ①로 채택된 기준을 가리키는 것은 버림
  3. 대화 동안 유지 (carry_needs)
     - 새 질문에 기준이 없으면 앞 기준을 이어 씀 (needs_carried=True → 답변에서 밝힘)
     - "상관없어", "기준 없이", "전체적으로" → 비움
     - "그중에서", "~도"처럼 덧붙이면 더함 / 그 밖에는 바꿈
"""

from collections import Counter

from graph.needs_lexicon import NEEDS_BY_KEY, find_hits

# 피부타입 · 피부톤 말 — 이것만으로 된 근거는 "피부타입에서 추론"이라 기준으로 쓰지 않음
SKIN_WORDS = ("지성", "건성", "복합", "민감", "중성", "수부지", "여드름", "트러블성", "쿨톤", "웜톤", "여쿨", "여름쿨",
              "봄웜", "갈웜", "가을웜", "뉴트럴", "노란끼", "파란끼", "피부타입", "피부톤", "모름")


def is_skin_word_only(text: str) -> bool:
    """'민감성', '지성 피부인데'처럼 피부타입 · 피부톤 말만 있고 기준 표현(사전 ①)은 없는지"""
    c = compact(text)
    if not c or not any(w in c for w in SKIN_WORDS):
        return False
    return not any(h.kind == "need" for h in find_hits(text))


def compact(text: str) -> str:
    """근거 문구 대조용: 공백·문장부호 제거 ("화장 안 밀리는" == "화장안밀리는")"""
    return "".join(ch for ch in (text or "") if ch.isalnum())


ALIGN_MIN_STEM = 3        # 공통 구간(어간 쪽) 최소 글자 수
ALIGN_TERM_TAIL = 3       # AI 쪽 말끝 최대 글자 수 (존댓말 '리나요'까지)
ALIGN_TEXT_TAIL = 2       # 원문 쪽 말끝 최대 글자 수


def _hangul(s: str) -> bool:
    return bool(s) and all("가" <= ch <= "힣" for ch in s)


def align_term(term: str, text: str) -> str:
    """AI가 활용형을 바꿔 적은 물은 표현 → 질문 원문 구간 (12-01 0단계, 사용자 결정 A안). 맞지 않으면 ''
      예: '입가가 바싹 마르' ↔ 원문 '입가가 바싹 말라?' → '입가가 바싹 말라' / '빡빡하게 끌리나요' ↔ '빡빡하게 끌려?' → '빡빡하게 끌려'
      받는 조건 (아무 부분 문자열이나 받지 않음)
        - 원문과 가장 긴 공통 구간(공백 · 문장부호 무시)이 AI 표현의 맨 앞부터 시작하고 ALIGN_MIN_STEM글자 이상
        - AI 표현의 나머지(말끝)는 한글 ALIGN_TERM_TAIL글자 이하이고 한 낱말 안
        - 원문 쪽은 공통 구간 바로 뒤(AI 표현이 띄어 썼으면 공백 하나 건너)부터 그 낱말 끝까지 한글 1~ALIGN_TEXT_TAIL글자
      돌려주는 값 = 원문 구간 (근거로 저장)"""
    from difflib import SequenceMatcher
    ct = compact(term)
    comp, pos = "", []
    for i, ch in enumerate(text or ""):
        if ch.isalnum():
            comp += ch
            pos.append(i)
    if not ct or not comp:
        return ""
    m = SequenceMatcher(None, ct, comp, autojunk=False).find_longest_match(0, len(ct), 0, len(comp))
    if m.a != 0 or m.size < ALIGN_MIN_STEM:
        return ""
    tail = ct[m.size:]
    if not tail or len(tail) > ALIGN_TERM_TAIL or not _hangul(tail):
        return ""
    # AI 표현에서 말끝이 시작하는 자리 → 말끝이 한 낱말 안인지 · 앞에 띄어쓰기가 있었는지
    k, cut = 0, None
    for i, ch in enumerate(term):
        if ch.isalnum():
            if k == m.size:
                cut = i
                break
            k += 1
    if cut is None:
        return ""
    rest = term[cut:].strip(" ?？!.,~")
    if any(ch.isspace() for ch in rest):
        return ""
    gap = term[cut - 1].isspace() if cut > 0 else False
    t = text or ""
    j = pos[m.b + m.size - 1] + 1
    if gap:
        if j >= len(t) or not t[j].isspace():
            return ""
        while j < len(t) and t[j].isspace():
            j += 1
    s = j
    while j < len(t) and _hangul(t[j]):
        j += 1
    if not (1 <= j - s <= ALIGN_TEXT_TAIL):
        return ""
    return t[pos[m.b]:j]


def word_in(text: str, w: str, exclude: list[str] | tuple = ()) -> bool:
    """검색 단어가 리뷰에 있는지 (11-30 olive_docs 결정 6-5: 경계를 넘어 걸리는 말 제외 — 일반 규칙)
      공백 · 문장부호를 지운 글에서 찾되(띄어 쓴 '피부 결' → '피부결'), 한 낱말 중간에서 시작해 공백을 넘어
      다음 낱말로 이어지는 자리는 버림 (예: '사용 기간' → '사용기간' 속 '용기'는 '사' 뒤에서 시작해 공백을 넘음)
      exclude: 지울 낱말 (찾을 단어를 품은 다른 뜻 낱말) — 지운 자리에서는 찾지 않음"""
    w = compact(w)
    if not w or not text:
        return False
    idx = [i for i, ch in enumerate(text) if ch.isalnum()]      # compact 글자 → 원문 자리
    c = "".join(text[i] for i in idx)
    if w not in c:
        return False
    blocked = [False] * len(c)
    for x in exclude or ():
        x = compact(x)
        if not x:
            continue
        k = c.find(x)
        while k >= 0:
            for j in range(k, k + len(x)):
                blocked[j] = True
            k = c.find(x, k + 1)
    k = c.find(w)
    while k >= 0:
        if not any(blocked[k:k + len(w)]):
            a, b = idx[k], idx[k + len(w) - 1]
            crosses = (b - a) != len(w) - 1                   # 원문에서 사이에 공백 · 문장부호가 있음
            at_start = a == 0 or not text[a - 1].isalnum()     # 낱말 처음에서 시작
            if not crosses or at_start:
                return True
        k = c.find(w, k + 1)
    return False


def needs_from_breakdown(breakdown, user_texts: list[str]) -> tuple[list[str], list[str]]:
    """
    NeedsBreakdown(기준 7개 필드) 또는 {기준: {requested, quote}} → (user_needs, 채택된 근거 문구)
    채택 조건 (하나라도 어기면 그 기준은 버림):
    - requested=true 이고 근거 문구(quote)가 사용자 말에 실제로 있음 (지어내거나 바꿔 쓰면 버림)
    - quote가 사용자 메시지 한 개 전체가 아님 (질문 통째 인용 = 특정 근거가 아님)
    - 같은 quote를 다른 기준도 쓰지 않음 (한 문구를 여러 기준에 끼워 맞춘 것 → 어느 쪽인지 알 수 없어 모두 버림)
    순서: 근거 문구가 질문에 나온 순서
    """
    data = breakdown.model_dump() if hasattr(breakdown, "model_dump") else dict(breakdown)
    accepted, _ = check_need_claims(
        [(need, ev.get("quote") or "") for need, ev in data.items() if ev.get("requested")],
        user_texts,
    )
    return [n for n, _ in accepted], [q for _, q in accepted]


def intake_inputs(r, user_texts: list[str]) -> tuple[list[str], list[str], list[str]]:
    """질문 해석 결과 → refine_needs에 넣을 (needs, quotes, other_needs)
      v3.1까지: AI가 채운 needs(기준별 requested · quote) · other_needs 칸
      v4 (12-01): 그 칸이 없음 — 기준은 asked_items의 고름(asked_choices)으로만 정함. refine_needs가 근거 검사 · 활용형 맞춤 뒤
        7개 고름은 needs로, '7개 밖' · 나머지는 other_needs로 넣음 (여기서는 빈 목록)"""
    if getattr(r, "needs", None) is None:
        return [], [], []
    needs, quotes = needs_from_breakdown(r.needs, user_texts)
    return needs, quotes, list(getattr(r, "other_needs", None) or [])


def ai_other_terms(r) -> list[str]:
    """AI가 7개 밖이라고 본 표현 (refine 전) — v3.1까지 other_needs 칸, v4는 asked_items 중 criterion '7개 밖'"""
    if getattr(r, "other_needs", None) is not None:
        return list(r.other_needs)
    return [i.term for i in (getattr(r, "asked_items", None) or []) if i.criterion == "7개 밖"]


def _belongs_elsewhere(need: str, raw: str) -> bool:
    """근거 문구에 사전 ① 표현이 있는데 모두 다른 기준이면 끼워 맞춤 (예: '하얗게 안 뜨는'을 산뜻함 근거로 씀 — 그 말은 백탁없음, 11-28 · 12-01 예 바꿈)"""
    hits = [h for h in find_hits(raw) if h.kind == "need"]
    return bool(hits) and all(h.key != need for h in hits)


def check_need_claims(claims: list[tuple[str, str]], user_texts: list[str]) -> tuple[list[tuple[str, str]], list[dict]]:
    """
    (기준, 근거 문구) 목록 검사 → (채택 [(기준, 문구)], 거절 [{기준, 근거, 이유}])
    에이전트 도구의 쓰기 전 검사도 이 함수를 쓴다
    """
    source = compact(" ".join(user_texts))
    whole  = {compact(t) for t in user_texts}
    ok, rejected = [], []
    for need, raw in claims:
        q = compact(raw)
        if need not in NEEDS_BY_KEY:
            rejected.append({"기준": need, "근거": raw, "이유": "7개 기준이 아님"})
        elif not q or q not in source:
            rejected.append({"기준": need, "근거": raw, "이유": "근거 문구가 사용자 말에 없음"})
        elif q in whole:
            rejected.append({"기준": need, "근거": raw, "이유": "질문 전체를 근거로 씀"})
        elif is_skin_word_only(raw):
            rejected.append({"기준": need, "근거": raw, "이유": "피부타입 · 피부톤에서 추론함"})
        elif _belongs_elsewhere(need, raw):
            rejected.append({"기준": need, "근거": raw, "이유": "근거 문구가 사전 ①의 다른 기준 표현"})
        else:
            ok.append((need, q, raw))
    used = Counter(q for _, q, _ in ok)
    picked = []
    for need, q, raw in ok:
        if used[q] > 1:
            rejected.append({"기준": need, "근거": raw, "이유": "같은 문구를 여러 기준에 씀"})
        else:
            picked.append((source.find(q), need, raw))
    picked.sort()
    # 같은 기준이 두 번 오면 첫 번째만
    seen, accepted = set(), []
    for _, need, raw in picked:
        if need not in seen:
            seen.add(need)
            accepted.append((need, raw))
    return accepted, rejected


def _overlap(a: str, b: str) -> float:
    """a의 글자 중 b에도 있는 비율 (글자 수 기준, 순서 무시)"""
    ca, cb = Counter(compact(a)), Counter(compact(b))
    n = sum(ca.values())
    return sum((ca & cb).values()) / n if n else 0.0


OVERLAP_DROP = 0.6   # 기타 항목 글자의 60% 이상이 채택된 근거 문구에 있으면 같은 말로 봄


def refine_needs(
    user_needs: list[str],
    quotes: list[str],
    other_needs: list[str],
    current_text: str,
    products: list[str] | None = None,
    asked_terms: list[str] | None = None,
    asked_choices: list[tuple[str, str]] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    표현 사전으로 보충 · 정리 → (user_needs, quotes, other_needs)
    asked_terms (11-30): 질문에서 평가해 달라는 표현 전부(intake가 글자 그대로). 근거 검사(이번 말에 있음)를 통과한 것은
      7개(사전 ①) · 이미 다룬 기준이면 그대로 두고, 아무 데도 안 들어간 것은 other_needs에 넣음
      → 코드가 7개 / 저장된 기준 / 처음 보는 항목 / 알 수 없음으로 나눔 (graph/criteria.resolve). 물은 항목이 말없이 빠지지 않게
    asked_choices (12-01, 질문 해석 v3): [(물은 표현, AI가 고른 기준 | '7개 밖')] — 근거 검사를 통과하고 사전 ②(7개 밖)
      표현이 없는 표현에 7개 중 하나를 골랐으면 그 기준으로 (말투만 다른 표현이 7개 밖으로 새지 않게)
    current_text: 이번 사용자 메시지 (사전 보충은 이번 말에서만 찾는다)
    products: 언급한 제품 이름 — 찾기 전에 지움 ("달바 핑크 톤업"의 '톤업'은 기준이 아님)
    """
    pairs = list(zip(user_needs, quotes))
    others = [o for o in (other_needs or []) if compact(o.replace("선크림", ""))]
    # 제품 이름은 코드가 찾은 부분만 지움 (11-30): AI의 products_mentioned는 "닥터지 커버"처럼 항목까지 붙여 오거나
    #   비워 올 때가 있어("달바 퍼플 톤업"의 '톤업'이 기준으로 잡힘) — 30개 제품 이름과 맞춘 부분(names_in_text)만 씀
    llm_products = list(products or [])
    products = code_product_names(current_text)
    # AI가 제품 이름에 붙여 온 낱말 중 코드가 찾은 제품 이름 밖의 것 → 물은 항목 후보 (11-30)
    #   예: AI 제품 "A XX" · 코드 제품 "A" → 'XX'. AI 제품이 30개 제품으로 정해지면 건드리지 않음
    asked_terms = list(asked_terms or []) + leftover_from_products(llm_products, products)
    # 11-30: AI가 넘긴 7개 밖 표현 · 물은 표현에서 제품 이름 부분을 뗌 (이름째 들어가 기준 만들기 · 판별에 이름이 섞이던 것)
    others = [x for x in (strip_product_names(o, products, current_text) for o in others) if compact(x.replace("선크림", ""))]
    asked_terms = [x for x in (strip_product_names(t, products, current_text) for t in asked_terms) if compact(x)]

    # ① 사전 ② 표현을 근거로 쓴 기준 → 버리고 그 표현을 기타로
    kept = []
    for need, q in pairs:
        other_hits = [h for h in find_hits(q) if h.kind == "other"]
        if other_hits:
            others.extend(h.raw for h in other_hits)
        else:
            kept.append((need, q))
    pairs = kept

    hits = find_hits(current_text, blank=products)
    # 제품 이름에 '톤업'이 있어도 "톤업 효과 어때?"처럼 톤업 자체를 물으면 기준으로 봄
    import re as _re
    m = _re.search(r"톤업\s*(효과|정도|은\s*어때|이\s*어때|잘\s*되|은\s*잘)", current_text or "")
    if m and not any(h.kind == "other" and h.key == "톤업" for h in hits):
        from graph.needs_lexicon import Hit
        hits.append(Hit("other", "톤업", 0, 0, m.group(0)))
    # ② 사전 ① 표현이 있는데 빠진 기준 → 추가 (근거 = 그 표현 그대로)
    have = {n for n, _ in pairs}
    for h in hits:
        if h.kind == "need" and h.key not in have:
            pairs.append((h.key, h.raw))
            have.add(h.key)
    # ③ 사전 ② 표현이 있는데 기타에 없는 것 → 추가
    for h in hits:
        if h.kind != "other":
            continue
        covered = any(
            compact(h.raw) in compact(o) or compact(o) in compact(h.raw)
            or any(x.kind == "other" and x.key == h.key for x in find_hits(o))
            for o in others
        )
        if not covered:
            others.append(h.raw)

    # ⑤ 물은 표현 전부 다루기 (11-30): 7개 · 기타 어디에도 안 들어간 표현은 기타로 (버리지 않음)
    #   v3 (12-01): AI가 표현마다 고른 기준(asked_choices)이 7개 중 하나면 그 기준으로
    from graph.needs_lexicon import NEEDS as _NEEDS
    NEED_KEYS = {n.key for n in _NEEDS}
    choice_of = {}
    for term, crit in asked_choices or []:
        choice_of[strip_product_names(term, products, current_text)] = crit
    for t in asked_terms or []:
        t0 = t                # AI가 적은 표현 (고른 기준을 찾는 열쇠)
        ct = compact((t or "").replace("선크림", ""))
        if ct and ct not in compact(current_text):
            # 12-01 0단계: AI가 말끝만 바꿔 적은 표현('말라' → '마르')은 원문 구간으로 맞춰 붙임 (align_term 규칙, 아니면 버림)
            al = align_term(t, current_text)
            if al:
                t, ct = al, compact(al.replace("선크림", ""))
        if not ct or ct not in compact(current_text) or is_skin_word_only(t) or _is_product_name(t, products) \
                or REQUEST_ONLY.match(ct):
            continue          # 근거 검사: 이번 말에 글자 그대로 없거나, 피부 · 제품 이름이면 항목이 아님
        t_hits = find_hits(t, blank=products)
        pick = choice_of.get(t0)
        # 사전 ②(7개 밖) 표현이 이 표현 안에 있으면 고름을 따르지 않음 — 질문 전체에서 찾은 것으로 봄 ('향'은 앞뒤 말이 있어야 잡힘)
        other_in = any(h.kind == "other" for h in t_hits) or any(
            h.kind == "other" and (compact(h.raw) in ct or ct in compact(h.raw)) for h in hits)
        if pick in NEED_KEYS and not other_in:
            if pick not in have:
                pairs.append((pick, t)); have.add(pick)
            continue
        if any(h.kind == "need" for h in t_hits):
            for h in t_hits:
                if h.kind == "need" and h.key not in have:
                    pairs.append((h.key, h.raw)); have.add(h.key)
            continue
        if any(ct in compact(o) or compact(o) in ct for o in others):
            continue
        if any(ct in compact(q) or compact(q) in ct for _, q in pairs):
            continue
        others.append(t)

    # 순서: 이번 질문에 나온 순서 (이전 메시지 근거는 맨 앞)
    cur = compact(current_text)
    pairs.sort(key=lambda p: cur.find(compact(p[1])))

    # ④ 기타 정리: 채택된 기준과 같은 말이면 버림
    accepted_needs = {n for n, _ in pairs}
    accepted_quotes = [q for _, q in pairs]
    final_others = []
    for o in others:
        c = compact(o.replace("선크림", ""))
        if not c or is_skin_word_only(o) or c in ("모름", "몰라", "없음", "상관없음") or REQUEST_ONLY.match(c):
            continue
        if any(c in compact(q) or compact(q) in c for q in accepted_quotes):
            continue
        if any(_overlap(o, q) >= OVERLAP_DROP for q in accepted_quotes):
            continue
        hits_o = find_hits(o)
        if hits_o and all(h.kind == "need" and h.key in accepted_needs for h in hits_o):
            continue
        if any(compact(x) == c for x in final_others):
            continue
        final_others.append(o.replace("선크림", "").strip())
    # 11-30 문제 5: 사용자 원문 구간으로 되돌림(지어낸 말은 버림) → 같은 항목 묶기 → 넓힌 구간으로 사전을 다시 찾음
    #   7개 기준이 잡히면 그 기준으로 (기준 만들기로 보내지 않음). 안 잡힐 때만 원문 구간을 기타로
    final_others = merge_same_items(restore_items(final_others, current_text, products), current_text)
    rest_others = []
    for o in final_others:
        nh = [h for h in find_hits(o, blank=products) if h.kind == "need"]
        if nh:
            for h in nh:
                if h.key not in accepted_needs:
                    pairs.append((h.key, h.raw)); accepted_needs.add(h.key)
            continue
        rest_others.append(o)
    pairs.sort(key=lambda p: cur.find(compact(p[1])))
    return [n for n, _ in pairs], [q for _, q in pairs], rest_others


def leftover_from_products(llm_products: list[str], code_names: list[str]) -> list[str]:
    """AI 제품 이름이 안 정해지고 코드 제품 이름을 품으면, 코드 이름의 낱말을 뺀 나머지 낱말"""
    from rag.products import resolve_product
    out = []
    for p in llm_products or []:
        if resolve_product(p)["status"] in ("ok", "ambiguous"):
            continue
        for c in code_names:
            if compact(c) and compact(c) in compact(p):
                rest = [w for w in p.split() if compact(w) and compact(w) not in compact(c)]
                if rest:
                    out.append(" ".join(rest))
    return out


def code_product_names(text: str) -> list[str]:
    """질문에서 코드가 30개 제품 이름과 맞춘 부분 (graph/agent_tools.names_in_text)
    11-30: 질문 글에 있는 그대로의 부분(span)을 돌려줌 — 이름(query)은 조사 · 사이 일반 단어를 빼서 글과 달라
      지우기(find_hits blank)가 안 먹고 이름 속 낱말이 기준으로 잡혔음"""
    from graph.agent_tools import names_in_text
    return [x.get("span") or x["query"] for x in names_in_text(text or "")]


def _word_span(expr: str, words: list[str]) -> set:
    """표현의 낱말이 사용자 말의 몇 번째 낱말인지 (끝 활용 1~2글자를 떼 가며 찾음, 2글자 이상 줄기만)"""
    idx = set()
    for t in (expr or "").split():
        c = compact(t)
        stems = [c[:k] for k in range(len(c), max(len(c) - 2, 2) - 1, -1) if k >= 2]
        if len(c) == 1:      # 한 글자 낱말은 사용자 말의 낱말과 통째로 같을 때만 (조사 뗀 꼴) — '말'이 '지어낸말'에 걸리지 않게 (11-30)
            hit1 = [i for i, w in enumerate(words) if _re_req.sub(r"(이|가|은|는|을|를|도|만|의)$", "", compact(w)) == c]
            idx.update(hit1)
            continue
        for stem in stems:
            found = [i for i, w in enumerate(words) if stem and stem in compact(w)]
            if found:
                idx.update(found)
                break
    return idx


def merge_same_items(items: list[str], text: str) -> list[str]:
    """한 질문 안의 물은 표현 중 같은 항목을 하나로 (11-30 olive_docs 결정 2, 워크플로 · 에이전트 공통 · 일반 규칙)
      같은 항목 = 사용자 말에서 같은 낱말을 가리킴(줄기로 찾은 자리가 겹침) 또는 줄기가 같거나 한쪽이 다른 쪽을 품음
      대표 = 사용자 말 글자 그대로: 겹친 표현들이 가리키는 낱말 자리를 처음부터 끝까지 사용자 말에서 잘라 씀
      (AI가 바꿔 쓴 '○○ 잘 되는' 과 사용자 말 '○○ 잘 돼'가 따로 기준 만들기로 가던 것)
      자리만 붙어 있고 겹치지 않는 표현은 합치지 않음 ('A 좋고 B 없는'의 A · B는 다른 항목)"""
    words = (text or "").split()
    groups: list[dict] = []
    for it in items or []:
        sp, c = _word_span(it, words), compact(it)
        g = next((g for g in groups if (sp and sp & g["span"]) or (c and any(c in compact(x) or compact(x) in c for x in g["items"]))), None)
        if g:
            g["items"].append(it); g["span"] |= sp
        else:
            groups.append({"items": [it], "span": set(sp)})
    out = []
    for g in groups:
        if len(g["items"]) == 1:
            out.append(g["items"][0])
            continue
        if g["span"]:
            lo, hi = min(g["span"]), max(g["span"])
            rep = " ".join(words[lo:hi + 1]).strip(" ?？!.,~")
        else:
            rep = max(g["items"], key=lambda x: (compact(x) in compact(text), len(x)))
        out.append(rep)
    return list(dict.fromkeys(out))


_COND_TAIL = ("면", "도", "서", "니까")                       # 조건 · 양보 끝 ('올리면' · '운동해도' · '발라서')
_CONN_TAIL = ("고", "며", "는데", "인데", "데", "지만", "거나")   # 다른 항목으로 넘어가는 연결 끝 ('산뜻하고' · '지성인데')


def restore_items(items: list[str], text: str, names: list[str] | None = None) -> list[str]:
    """AI가 넘긴 물은 표현 → 사용자 말의 원래 구간 (11-30 olive_docs 결정 · 문제 5, 일반 규칙)
      - 표현의 낱말이 사용자 말에서 가리키는 자리(_word_span, 제품 이름 자리는 뺌)를 찾음. 하나도 없으면 버림(지어낸 말)
      - 왼쪽: 바로 앞 낱말이 조건 끝(면 · 도 · 서 · 니까)이면 그 조건 구절을 붙임 ('쿠션 올리면' + '들떠').
        조건 구절은 제품 이름 · 일반 단어(선크림 등) · 연결 끝(고 · 며 · 는데 · 지만 · 거나) 낱말에서 멈춤
      - 오른쪽: 마지막 낱말이 조건 끝이면 뒤의 서술어까지 ('운동해도' + '버텨')
      - 끝의 '?' 같은 문장부호는 뗌"""
    words = (text or "").split()
    if not words:
        return []
    # 제품 이름 자리
    comp, owner = "", []
    for i, w in enumerate(words):
        c = compact(w)
        comp += c
        owner += [i] * len(c)
    name_idx = set()
    for n in names or []:
        cn = compact(n)
        k = comp.find(cn) if cn else -1
        while k >= 0:
            name_idx.update(owner[k:k + len(cn)])
            k = comp.find(cn, k + 1)

    def stop_word(i: int) -> bool:
        c = compact(words[i])
        # 바르다 · 쓰다(제품을 쓰는 동작)는 이 챗봇 질문에 늘 붙는 일반 말 — 조건 구절로 붙이지 않음
        return i in name_idx or c in _NAME_FILLER or c.startswith(("바르", "바른", "발라", "발랐")) or c in ("쓰면", "써도", "쓰고") or any(c == f or (c.startswith(f) and len(c) <= len(f) + 2) for f in _NAME_FILLER) \
            or c.endswith(_CONN_TAIL)
    def modifier(i: int) -> bool:          # 꾸미는 꼴 ('바른' · '바른 게'의 '게') — 조건 구절은 여기서 멈춤
        return compact(words[i]).endswith(("은", "는", "른", "운", "한", "던", "게"))
    out = []
    for it in items or []:
        sp = {i for i in _word_span(it, words) if i not in name_idx}
        if not sp:
            continue                          # 사용자 말에 없는 말 (지어낸 표현)
        # 활용만 다른 이웃 낱말: 표현의 다음 낱말이 사용자 말의 다음 낱말과 같은 글자로 시작하면 같은 낱말 ('없는' ~ '없고', '버티는' ~ '버텨')
        toks = [compact(t) for t in it.split() if compact(t)]
        for a, b in zip(toks, toks[1:]):
            ia = [i for i in sp if a[:2] in compact(words[i]) or (len(a) >= 2 and a[:-1] and a[:-1] in compact(words[i]))]
            for i in ia:
                if i + 1 < len(words) and i + 1 not in name_idx and b and compact(words[i + 1])[:1] == b[:1]:
                    sp.add(i + 1)
        lo, hi = min(sp), max(sp)
        if lo > 0 and compact(words[lo - 1]).endswith(_COND_TAIL) and not stop_word(lo - 1):
            lo -= 1
            while lo > 0 and not stop_word(lo - 1) and not modifier(lo - 1):
                lo -= 1
        while hi < len(words) - 1 and compact(words[hi]).endswith(_COND_TAIL) and hi + 1 not in name_idx:
            hi += 1
        rep = " ".join(words[lo:hi + 1]).strip(" ?？!.,~")
        if compact(rep):
            out.append(rep)
    return list(dict.fromkeys(out))


_NAME_FILLER = {"선크림", "썬크림", "선세럼", "선", "크림", "세럼", "제품", "선케어", "썬스크린", "선스크린"}


def strip_product_names(term: str, names: list[str], text: str = "") -> str:
    """물은 표현에서 제품 이름 부분을 뗌 (11-30, 워크플로 · 에이전트 공통 · 일반 규칙)
      AI가 넘긴 표현이 "제품이름 + 항목 + 요청말"처럼 이름째일 때가 있음 → 코드가 질문에서 찾은 이름(span)을 지우고,
      맨 앞에 남은 낱말 중 이름 조각 · 일반 단어(선크림 등)를 뗌. 이름이 사용자 말과 조금 달라도
      (사용자가 쓴 이름 꼴이 DB 이름과 다름) 코드가 찾은 부분 기준이라 같이 떨어짐"""
    toks = (term or "").split()
    name_c = [compact(n) for n in names or [] if compact(n)]
    if not toks or not name_c:
        return term
    # 이름 밖에서도 쓴 낱말은 이름 조각이라도 떼지 않음 (예: 이름에 든 낱말을 따로 또 물은 경우)
    rest = compact(text or "")
    for n in sorted(name_c, key=len, reverse=True):
        rest = rest.replace(n, " ")

    def name_only(tok: str) -> bool:
        c = compact(tok)
        return bool(c) and any(c in n for n in name_c) and not (text and c in rest)
    # ① 이름이 표현 속에 붙어 있으면 그 자리 낱말들을 뗌 (공백을 무시하고 낱말 단위로)
    i = 0
    while i < len(toks):
        hit = 0
        for j in range(len(toks), i, -1):
            if compact(" ".join(toks[i:j])) in name_c and not (text and compact(" ".join(toks[i:j])) in rest):
                hit = j - i
                break
        if hit:
            del toks[i:i + hit]
        else:
            i += 1
    # ② 맨 앞의 이름 조각 · 일반 단어 (이름 일부만 붙어 온 경우 · 이름 뒤 '선세럼' 같은 말)
    while toks and (toks[0] in _NAME_FILLER or name_only(toks[0])):
        toks.pop(0)
    return " ".join(toks)


def _is_product_name(t: str, products: list[str] | None) -> bool:
    """코드가 찾은 제품 이름(의 일부)이면 항목이 아님"""
    c = compact(t)
    return any(c and c in compact(p) for p in products or [])


# 요청하는 말만으로 된 표현은 항목이 아님 (11-30: AI가 '어때'를 기타 기준으로 넘긴 경우) — 질문 끝말 규칙, 특정 문항 단어 아님
import re as _re_req
REQUEST_ONLY = _re_req.compile(r"^(어때|어떄|어떤지|어떻게|어떤가|추천|비교|알려|궁금|괜찮아|있어|돼|되나|좋아)(요|줘|해줘|해|나|니)?$")


CLEAR_WORDS = ("상관없", "기준없이", "기준없는", "전체적으로", "아무거나", "조건없이")
ADD_WORDS   = ("그중", "그중에", "거기서", "여기서", "추가로", "더해서")


def carry_needs(
    state: dict,
    current_text: str,
    user_needs: list[str],
    quotes: list[str],
    other_needs: list[str],
    query_type: str = "",
) -> dict:
    """
    원하는 기준을 대화 동안 유지 → state에 쓸 값
    {user_needs, need_quotes, other_needs, needs_carried}
    """
    prev_needs  = list(state.get("user_needs") or [])
    prev_quotes = list(state.get("need_quotes") or [])
    prev_other  = list(state.get("other_needs") or [])
    c = compact(current_text)

    if any(w in c for w in CLEAR_WORDS):
        return {"user_needs": [], "need_quotes": [], "other_needs": [], "needs_carried": False}

    if not user_needs and not other_needs:
        carried = bool(prev_needs or prev_other)
        return {
            "user_needs": prev_needs, "need_quotes": prev_quotes, "other_needs": prev_other,
            "needs_carried": carried,
        }

    additive = (prev_needs or prev_other) and (
        any(w in c for w in ADD_WORDS)
        or (query_type in ("refine", "follow_up") and any("도" in q for q in quotes))
    )
    if additive:
        merged = list(zip(prev_needs, prev_quotes)) + [
            (n, q) for n, q in zip(user_needs, quotes) if n not in prev_needs
        ]
        others = prev_other + [o for o in other_needs if o not in prev_other]
        return {
            "user_needs": [n for n, _ in merged], "need_quotes": [q for _, q in merged],
            "other_needs": others, "needs_carried": False,
        }
    return {"user_needs": user_needs, "need_quotes": quotes, "other_needs": other_needs, "needs_carried": False}
