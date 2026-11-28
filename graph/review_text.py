"""
graph/review_text.py
LLM에 줄 리뷰 문구 · 화면에 붙일 인용 문장을 "물은 기준" 중심으로 다룬다 (11-28)

- 전에는 리뷰 앞 130~160자를 잘라 LLM에 주고, 인용은 리뷰 첫 문장을 썼다
  → "지속력" 추천에 "이거 재구매 입니다..!" 같은 상관없는 인용이 붙었다
- 지금:
    excerpt()      리뷰 전체를 준다. 길면 기준 단어가 나온 부분 앞뒤만 (… 로 이음)
    check_quote()  LLM이 고른 인용 문장이 리뷰 원문에 그대로 있는지 + 기준 단어가 들어 있는지 검사
                   (기준의 근거 문구 검사 check_need_claims와 같은 방식: 공백 · 문장부호를 지우고 대조)
                   실패하면 인용을 붙이지 않는다
"""

from graph.needs import compact
from graph.needs_lexicon import NEEDS_BY_KEY, OTHER_BY_KEY, other_category

# 리뷰에서 기준을 말할 때 흔히 나오는 단어 (공백 없이 대조)
REVIEW_WORDS: dict[str, tuple] = {
    "산뜻함":     ("산뜻", "보송", "가볍", "가벼", "가뿐", "무겁", "무거", "답답"),
    "끈적임없음": ("끈적", "끈끈", "달라붙", "쩍쩍", "붙는", "붙어", "붙지"),
    "보습":       ("촉촉", "수분", "보습", "건조", "당기", "당김", "각질"),
    "자극없음":   ("자극", "순하", "순해", "순한", "따가", "따끔", "트러블", "뒤집", "가려", "화끈", "예민", "민감"),
    "백탁없음":   ("백탁", "하얗", "허옇", "허여", "희끗", "하얀", "뜨는", "뜨지", "떠요", "회색", "잿빛"),
    "밀림없음":   ("밀림", "밀리", "밀려", "때처럼", "때가", "뭉치", "뭉쳐", "화장", "메이크업", "쿠션", "파데", "베이스"),
    # "유지"는 뺌: "촉촉하게 유지돼요"처럼 지속력이 아닌 문장이 인용 검사를 통과해서 (11-28 확인)
    "지속력":     ("지속", "오래", "무너", "지워", "덧바", "다시발"),
    "눈시림없음": ("눈시", "눈이시", "눈따", "눈이따", "눈물", "눈가", "시려", "시림", "시리"),
    "발림성":     ("발림", "펴발", "발리", "펴지"),
}

EXCERPT_LIMIT = 400     # 이보다 짧은 리뷰는 전체를 준다
EXCERPT_CTX = 150       # 긴 리뷰: 기준 단어 앞뒤로 이만큼
QUOTE_MAX = 100         # 인용이 이보다 길면 기준 단어 앞뒤만 보여 줌
QUOTE_MIN = 5           # 이보다 짧은 인용은 쓰지 않음 (글자 수, 공백 제외 — "눈시림도 없음!"은 6자)


def words_for(criteria: list[str]) -> tuple:
    """기준 이름들(8개 기준 키 · 즉석 판별 범주 · 8개 밖 원문) → 리뷰에서 찾을 단어"""
    out: list[str] = []
    for c in criteria or []:
        if c in REVIEW_WORDS:
            out += REVIEW_WORDS[c]
            continue
        cat = c if c in OTHER_BY_KEY else other_category(c)
        if cat and OTHER_BY_KEY[cat].search_words:
            out += OTHER_BY_KEY[cat].search_words
        elif c:
            out.append(c)
    return tuple(dict.fromkeys(compact(w) for w in out if compact(w)))


def _hit_spans(text: str, words: tuple) -> list[tuple[int, int]]:
    """원문 위치 기준으로 기준 단어가 나온 [시작, 끝) 목록 (공백을 건너뛰고 대조)"""
    chars, idx = [], []
    for i, ch in enumerate(text):
        if ch.isalnum():
            chars.append(ch); idx.append(i)
    comp = "".join(chars)
    spans = []
    for w in words:
        s = comp.find(w)
        while s >= 0:
            spans.append((idx[s], idx[s + len(w) - 1] + 1))
            s = comp.find(w, s + 1)
    return sorted(spans)


def excerpt(text: str, words: tuple = (), limit: int = EXCERPT_LIMIT, ctx: int = EXCERPT_CTX) -> str:
    """리뷰 전체 (길면 기준 단어 앞뒤만 · 기준 단어가 없으면 앞부분)"""
    t = " ".join((text or "").split())
    if len(t) <= limit:
        return t
    spans = _hit_spans(t, words) if words else []
    if not spans:
        return t[:limit].rstrip() + "…"
    windows = []
    for s, e in spans:
        a, b = max(0, s - ctx), min(len(t), e + ctx)
        if windows and a <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], b)
        else:
            windows.append([a, b])
    parts, total = [], 0
    for a, b in windows:
        if total >= limit * 2:      # 기준 단어가 아주 많이 나오는 긴 리뷰: 최대 800자
            break
        parts.append(t[a:b].strip()); total += b - a
    out = " … ".join(parts)
    more_after = len(parts) < len(windows) or windows[len(parts) - 1][1] < len(t)
    return ("… " if windows[0][0] > 0 else "") + out + (" …" if more_after else "")


def _starts_at_word(cq: str, source: str) -> bool:
    """원문에 (공백 · 문장부호 무시하고) 있고, 단어 중간에서 시작하지 않음 ("메디힐" 중 "디힐…"은 탈락)"""
    chars, idx = [], []
    for i, ch in enumerate(source or ""):
        if ch.isalnum():
            chars.append(ch); idx.append(i)
    comp = "".join(chars)
    s = comp.find(cq)
    while s >= 0:
        start = idx[s]
        if start == 0 or not source[start - 1].isalnum():
            return True
        s = comp.find(cq, s + 1)
    return False


def check_quote(quote: str, sources: list[str], words: tuple = ()) -> str:
    """
    LLM이 고른 인용 검사 → 통과하면 보여 줄 문장, 아니면 ""
    - 리뷰 원문(sources 중 하나)에 그대로 있어야 함 (공백 · 문장부호 무시)
    - words가 있으면 기준 단어가 하나 이상 들어 있어야 함
    """
    q = " ".join((quote or "").strip().strip("\"'“”‘’").split())
    cq = compact(q)
    if len(cq) < QUOTE_MIN:
        return ""
    if not any(_starts_at_word(cq, s) for s in sources):
        return ""
    if words and not any(w in cq for w in words):
        return ""
    if len(q) <= QUOTE_MAX:
        return q
    # 길면: 기준 단어가 든 문장만 (그래도 길면 아래에서 기준 단어 앞뒤만)
    import re
    sents = [x.strip() for x in re.split(r"(?<=[.!?~])\s+", q) if x.strip()]
    hit = [x for x in sents if not words or mentions(x, words)]
    if hit and len(compact(hit[0])) >= QUOTE_MIN:
        q = hit[0]
        if len(q) <= QUOTE_MAX:
            return q
    spans = _hit_spans(q, words) if words else []
    if not spans:
        return q[:QUOTE_MAX].rstrip() + "…"
    s, e = spans[0]
    half = (QUOTE_MAX - (e - s)) // 2
    a = max(0, s - half)
    b = min(len(q), a + QUOTE_MAX)
    return ("…" if a > 0 else "") + q[a:b].strip() + ("…" if b < len(q) else "")


def mentions(text: str, words: tuple) -> bool:
    """글에 기준 단어가 있는지 (공백 · 문장부호 무시)"""
    c = compact(text)
    return any(w in c for w in words)
