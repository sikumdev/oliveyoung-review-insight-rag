"""
graph/criteria.py
7개 밖 기준 — 하나의 길 (11-30 사용자 결정)

  층 나누기 (resolve, LLM 없음)
    "7개"   : 기준 7개 (사전 ① — intake needs로 이미 빠지지만, 표현이 7개에 해당하면 그걸 씀)
    "저장"  : 저장된 기준 — 확인해 둔 5개(흡수 · 향 · 톤업 · 지속력 · 눈시림, 사전 ②) + AI가 만들어 저장한 것(criteria_defs)
    "안내"  : 리뷰로 알 수 없는 조건 (사전 ②의 판별 불가 범주 — 가격 · 자차 종류 · 워터프루프 · SPF · 배송·구매 · 성분). 도구 안 부름
    "처음"  : 처음 보는 기준 → 기준 만들기 도구(graph/criteria_builder.py)
  "저장"은 모두 같은 길로 셈: 단어 묶음 → 그 제품 리뷰 필터(전부) → AI가 20건씩 칭찬 · 불만 · 말 안 함 → 코드가 셈 → 저장
    (rag/instant.judge — 확인해 둔 5개는 aspect 이름 그대로, AI 기준은 'ai:{열쇠}@v{버전}' — 버전이 바뀌면 이전 판별을 안 씀)
  언급(칭찬 + 불만) 5건 이상이면 숫자, 미만이면 숫자 없이 필터에 걸린 리뷰만 (rag/retriever.MIN_MENTION)

  저장소: criteria_defs (열쇠 = 정규화한 기준 이름). 같은 기준은 다시 만들지 않음(별칭으로 찾음)
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from graph.needs import compact

TABLE = "criteria_defs"          # 단위 시험은 다른 이름으로 바꿔 씀
COVERAGE_MAX = 0.10              # 단어가 30개 제품 전체 리뷰의 10% 넘게 걸리면 문제
NAME_SHARE_MAX = 0.5             # 단어가 걸린 리뷰의 절반 넘게가 제품 · 브랜드 이름 속이면 "이름 조각"
# 30개 제품 밖에서 리뷰에 자주 나오는 브랜드 (이름 조각 검사용 — 예: '피지' → 피지오겔)
OTHER_BRANDS = ("피지오겔", "라로슈포제", "아벤느", "세타필", "유세린", "바이오더마", "이니스프리", "토리든", "비오레",
                "마녀공장", "에스트라", "닥터자르트", "라네즈", "설화수", "헤라", "아이오페", "미샤", "클리오", "에뛰드",
                "스킨푸드", "닥터지", "라운드랩", "달바", "구달", "아누아", "풀리", "메디힐", "넘버즈인", "피지오")


def one_char_exclude() -> dict:
    """한 글자 기준 예외 (11-30): 그 글자를 품은 흔한 다른 낱말 — 자동으로 제외 낱말에 넣음
    확인해 둔 '향' 묶음이 쓰는 목록(rag/instant.EXCLUDE_WORDS)과 같은 것을 씀"""
    from rag.instant import EXCLUDE_WORDS
    return {k: list(v) for k, v in EXCLUDE_WORDS.items() if len(k) == 1}


JOSA_TAIL = ("이랑", "에서", "으로", "이", "가", "은", "는", "을", "를", "도", "만", "랑", "로", "의", "에")


def core_word(raw: str) -> str:
    """사용자 표현의 핵심어 = 첫 낱말에서 조사를 뗀 것 (예: '향이 강한' → '향', '향 없는' → '향')"""
    toks = (raw or "").split()
    if not toks:
        return ""
    w = compact(toks[0])
    for j in JOSA_TAIL:
        if len(w) > len(j) and w.endswith(j):
            return w[: -len(j)]
    return w


def core_words(raw: str) -> list[str]:
    """사용자 표현의 핵심어 후보 = 낱말마다 조사를 뗀 것 전부 (11-30 olive_docs 결정 6-6)
    첫 낱말만 보면 '쓰기 편한 용기'에서 '쓰기'만 잡혔음 → 표현 전체에서 후보를 냄 (요청하는 말 · 빈 말은 뺌)"""
    from graph.needs import REQUEST_ONLY
    out = []
    for t in (raw or "").split():
        w = compact(t)
        for j in JOSA_TAIL:
            if len(w) > len(j) and w.endswith(j):
                w = w[: -len(j)]
                break
        if w and not REQUEST_ONLY.match(w) and w not in out:
            out.append(w)
    return out


def allowed_one_char(w: str, name: str, raw: str = "") -> bool:
    """한 글자 단어 예외: 기준 이름 또는 사용자 표현의 핵심어가 한 글자이고 그 글자가 단어일 때만
    (11-30 문서 세션 결정: v5 실험에서 AI가 이름을 '냄새'로 바꿔 '향'이 막히던 것 → 사용자가 '향'이라고 했으면 허용)"""
    return len(w) == 1 and (w == key_of(name) or (bool(raw) and w in core_words(raw)))


def auto_exclude(words: list[str], name: str, exclude: list[str], raw: str = "") -> list[str]:
    """한 글자 예외 단어가 있으면 그 글자의 흔한 다른 낱말을 제외 낱말에 더함"""
    extra = [x for w in words if allowed_one_char(compact(w), name, raw) for x in one_char_exclude().get(compact(w), [])]
    return list(dict.fromkeys(list(exclude or []) + extra))


def check_labels(pos: str, neg: str) -> tuple[str, str]:
    """AI가 만든 칭찬 줄 · 불만 줄 이름표 검사 (11-30): 한국어 · 12자 이하 · 숫자 · 영어 없음 · '요'로 끝남 · 서로 다름. 하나라도 어기면 ('', '')
    → 화면은 기준 이름에서 만드는 일반 규칙으로"""
    def ok(x: str) -> bool:
        x = (x or "").strip()
        return bool(x) and len(x) <= 12 and not re.search(r"\d", x) and bool(re.search(r"[가-힣]", x)) \
            and not re.search(r"[A-Za-z]", x) and x.endswith("요")      # 11-30 사용자 결정: 해요체('…요'로 끝남)
    pos, neg = (pos or "").strip(), (neg or "").strip()
    return (pos, neg) if ok(pos) and ok(neg) and pos != neg else ("", "")


def key_of(name: str) -> str:
    """정규화한 기준 이름 (공백 · 문장부호를 지운 소문자)"""
    return compact(name or "")


# ── 저장소 ─────────────────────────────────────────────────────────────────────

def _conn():
    from rag.retriever import get_conn
    return get_conn()


def ensure_table():
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                key TEXT PRIMARY KEY, name TEXT NOT NULL, aliases TEXT NOT NULL DEFAULT '[]',
                pos_words TEXT NOT NULL, neg_words TEXT NOT NULL, exclude TEXT NOT NULL DEFAULT '[]',
                desc_pos TEXT NOT NULL, desc_neg TEXT NOT NULL, desc_none TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1, fix_count INTEGER NOT NULL DEFAULT 0,
                dropped TEXT NOT NULL DEFAULT '[]', prompt_ref TEXT, model TEXT,
                created_at TIMESTAMP DEFAULT NOW(), updated_at TIMESTAMP DEFAULT NOW())""")
            # 11-30: 지운 기준 표시 (행은 남겨 버전을 이어감 — 다시 만들면 버전이 올라 이전 판별 라벨을 쓰지 않음)
            cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS retired BOOLEAN NOT NULL DEFAULT FALSE")
            # 11-30 결정 6: 주제어 (검색은 검증된 주제어로만). 이전 기준은 빈 목록 → 예전처럼 단어 묶음으로 찾음
            cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS anchors TEXT NOT NULL DEFAULT '[]'")
            # 11-30 화면 결정 (사용자 허락): 칭찬 줄 · 불만 줄 이름표. 빈 값이면 화면은 일반 규칙
            cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS label_pos TEXT NOT NULL DEFAULT ''")
            cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS label_neg TEXT NOT NULL DEFAULT ''")
        conn.commit()
    finally:
        conn.close()


_COLS = ["key", "name", "aliases", "pos_words", "neg_words", "exclude", "desc_pos", "desc_neg", "desc_none",
         "version", "fix_count", "dropped", "prompt_ref", "model", "created_at", "anchors", "label_pos", "label_neg"]


def _row(r) -> dict:
    d = dict(zip(_COLS, r))
    for k in ("aliases", "pos_words", "neg_words", "exclude", "dropped", "anchors"):
        d[k] = json.loads(d.get(k) or "[]")
    d["created_at"] = str(d["created_at"] or "")
    return d


def load_all() -> list[dict]:
    """쓰는 기준만 (지운 기준 retired는 뺌)"""
    ensure_table()
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {', '.join(_COLS)} FROM {TABLE} WHERE NOT retired ORDER BY created_at")
            return [_row(r) for r in cur.fetchall()]
    finally:
        conn.close()


def find_saved(raw: str) -> dict | None:
    """사용자 표현 → 저장된 AI 기준 (열쇠 · 별칭이 같거나, 서로 포함하면 — 2글자 이상)"""
    c = key_of(raw)
    if not c:
        return None
    for d in load_all():
        names = [d["key"]] + [key_of(a) for a in d["aliases"]]
        if c in names:
            return d
    for d in load_all():
        names = [d["key"]] + [key_of(a) for a in d["aliases"]]
        if any(len(n) >= 2 and (n in c or c in n) for n in names):
            return d
    return None


def retire(name: str) -> dict | None:
    """기준 지우기 (11-30): 행은 남기고 retired로 표시 → 찾기 · 쓰기에서 빠지고, 다시 만들면 버전이 올라감"""
    ensure_table()
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"UPDATE {TABLE} SET retired = TRUE, updated_at = NOW() WHERE key = %s RETURNING key, version",
                        (key_of(name),))
            r = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    return {"key": r[0], "version": r[1]} if r else None


def save(draft: dict, raw: str, fix_count: int, dropped: list[str], prompt_ref: str, model: str) -> dict:
    """
    저장 → 저장된 정의. 같은 열쇠가 있으면:
      단어 · 설명이 같으면 별칭만 더함 (다시 만들지 않음)
      다르면 버전을 올림 → 판별 결과 열쇠('ai:{열쇠}@v{버전}')가 바뀌어 이전 판별을 쓰지 않음
    """
    ensure_table()
    k = key_of(draft["name"])
    body = {"pos_words": draft["pos_words"], "neg_words": draft["neg_words"], "exclude": draft.get("exclude", []),
            "desc_pos": draft["desc_pos"], "desc_neg": draft["desc_neg"], "desc_none": draft["desc_none"],
            "anchors": draft.get("anchors", [])}
    # 이름표는 버전 비교(same)에서 뺌 — 이름표만 바뀌면 버전을 올리지 않고 이름표만 고침 (판별 라벨을 그대로 씀)
    lp, ln = check_labels(draft.get("label_pos", ""), draft.get("label_neg", ""))
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {', '.join(_COLS)}, retired FROM {TABLE} WHERE key = %s", (k,))
            old_row = cur.fetchone()
            old = old_row[:-1] if old_row else None
            was_retired = bool(old_row and old_row[-1])
            if old:
                o = _row(old)
                aliases = list(dict.fromkeys(o["aliases"] + [raw]))
                same = all(o[x] == body[x] for x in body) and not was_retired   # 지운 기준을 다시 만들면 늘 버전을 올림
                if same:
                    cur.execute(f"UPDATE {TABLE} SET aliases=%s WHERE key=%s", (json.dumps(aliases, ensure_ascii=False), k))
                    if lp and (lp, ln) != (o.get("label_pos", ""), o.get("label_neg", "")):
                        cur.execute(f"UPDATE {TABLE} SET label_pos=%s, label_neg=%s WHERE key=%s", (lp, ln, k))
                else:
                    cur.execute(f"""UPDATE {TABLE} SET aliases=%s, pos_words=%s, neg_words=%s, exclude=%s, desc_pos=%s,
                                    desc_neg=%s, desc_none=%s, version=version+1, fix_count=%s, dropped=%s, prompt_ref=%s,
                                    model=%s, anchors=%s, label_pos=%s, label_neg=%s, retired=FALSE, updated_at=NOW() WHERE key=%s""",
                                (json.dumps(aliases, ensure_ascii=False), json.dumps(body["pos_words"], ensure_ascii=False),
                                 json.dumps(body["neg_words"], ensure_ascii=False), json.dumps(body["exclude"], ensure_ascii=False),
                                 body["desc_pos"], body["desc_neg"], body["desc_none"], fix_count,
                                 json.dumps(dropped, ensure_ascii=False), prompt_ref, model,
                                 json.dumps(body["anchors"], ensure_ascii=False), lp, ln, k))
            else:
                cur.execute(f"""INSERT INTO {TABLE} (key, name, aliases, pos_words, neg_words, exclude, desc_pos, desc_neg,
                                desc_none, fix_count, dropped, prompt_ref, model, anchors, label_pos, label_neg)
                                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                            (k, draft["name"], json.dumps([raw], ensure_ascii=False),
                             json.dumps(body["pos_words"], ensure_ascii=False), json.dumps(body["neg_words"], ensure_ascii=False),
                             json.dumps(body["exclude"], ensure_ascii=False), body["desc_pos"], body["desc_neg"],
                             body["desc_none"], fix_count, json.dumps(dropped, ensure_ascii=False), prompt_ref, model,
                             json.dumps(body["anchors"], ensure_ascii=False), lp, ln))
            cur.execute(f"SELECT {', '.join(_COLS)} FROM {TABLE} WHERE key = %s", (k,))
            out = _row(cur.fetchone())
        conn.commit()
    finally:
        conn.close()
    return out


def aspect_key(d: dict) -> str:
    """판별 결과(review_aspects_extra.aspect) 열쇠 — 버전이 바뀌면 다른 열쇠"""
    return f"ai:{d['key']}@v{d['version']}"


def spec_of(d: dict) -> dict:
    """rag/instant.judge에 넘길 판별 정의 (공통 규칙은 instant가 뒤에 붙임)"""
    words = list(dict.fromkeys(d["pos_words"] + d["neg_words"]))
    if d.get("anchors"):     # 11-30 결정 6: 검증된 주제어로 찾음 (주제어를 품은 말만 같이 — 결과는 주제어로 찾은 것과 같음)
        words = list(dict.fromkeys(list(d["anchors"]) + [w for w in words if any(compact(a) in compact(w) for a in d["anchors"])]))
    return {"name": d["name"], "words": words, "anchors": list(d.get("anchors") or []),
            "label_pos": d.get("label_pos", ""), "label_neg": d.get("label_neg", ""),
            # 저장된 한 글자 단어는 만들 때 예외 검사를 통과한 것 (이름 · 사용자 표현) → 그 글자를 허용 · 자동 제외
            "allow_one": [compact(w) for w in d["pos_words"] + d["neg_words"] if len(compact(w)) == 1],
            "exclude": list(dict.fromkeys(list(d["exclude"]) + [x for w in d["pos_words"] + d["neg_words"]
                                                                if len(compact(w)) == 1
                                                                for x in one_char_exclude().get(compact(w), [])])),
            "desc": f"positive = {d['desc_pos']} / negative = {d['desc_neg']} / none = {d['desc_none']}"}


# ── 층 나누기 ──────────────────────────────────────────────────────────────────

def resolve(raw: str) -> dict:
    """
    사용자 표현 하나 → {"layer": "7개"|"저장"|"안내"|"처음", "raw", "label", "aspect", "spec", "source"}
      source: "확인"(확인해 둔 5개) | "AI"(AI가 만든 기준) | ""
    """
    from graph.needs_lexicon import other_category, OTHER_BY_KEY, find_hits, NEEDS_BY_KEY
    cat = other_category(raw)
    if cat:
        if not OTHER_BY_KEY[cat].judgeable:
            return {"layer": "안내", "raw": raw, "label": cat, "aspect": "", "spec": None, "source": ""}
        return {"layer": "저장", "raw": raw, "label": cat, "aspect": cat, "spec": None, "source": "확인"}
    hits = [h for h in find_hits(raw) if h.kind == "need"]
    if hits:
        return {"layer": "7개", "raw": raw, "label": NEEDS_BY_KEY[hits[0].key].label, "need": hits[0].key,
                "aspect": "", "spec": None, "source": ""}
    d = find_saved(raw)
    if d:
        return {"layer": "저장", "raw": raw, "label": d["name"], "aspect": aspect_key(d), "spec": spec_of(d),
                "source": "AI", "def": d}
    return {"layer": "처음", "raw": raw, "label": raw, "aspect": "", "spec": None, "source": ""}


def existing_names() -> list[str]:
    """비슷한 말 처리용: 기존 7개 + 확인해 둔 5개 + 저장된 AI 기준 이름"""
    from graph.needs_lexicon import NEEDS, OTHER
    return [n.label for n in NEEDS] + [o.key for o in OTHER if o.judgeable] + [d["name"] for d in load_all()]


def existing_with_desc(skip: str = "") -> list[str]:
    """기준 만들기 프롬프트용 기존 기준 목록 '이름: 설명' (11-30 문제 5: 이름만 있어 재사용 판단에 근거가 없었음)
    skip: 실험에서 '처음 보는 기준'으로 다루는 기준 (이름에서 뺌)"""
    from graph.needs_lexicon import NEEDS, OTHER
    from rag.instant import ASPECT_DESC
    out = [(n.label, n.description) for n in NEEDS]
    out += [(o.key, ASPECT_DESC.get(o.key, "")) for o in OTHER if o.judgeable]
    out += [(d["name"], f"칭찬 = {d['desc_pos']} / 불만 = {d['desc_neg']}") for d in load_all()]
    return [f"{n}: {dsc}" if dsc else n for n, dsc in out if not skip or key_of(n) != key_of(skip)]


def resolve_name(name: str) -> dict | None:
    """기준 만들기 AI가 '같은 뜻'이라고 고른 기존 이름 → resolve 결과 (없으면 None)"""
    from graph.needs_lexicon import NEEDS, OTHER
    for n in NEEDS:
        if key_of(name) in (key_of(n.label), key_of(n.key)):
            return {"layer": "7개", "raw": name, "label": n.label, "need": n.key, "aspect": "", "spec": None, "source": ""}
    for o in OTHER:
        if o.judgeable and key_of(name) == key_of(o.key):
            return {"layer": "저장", "raw": name, "label": o.key, "aspect": o.key, "spec": None, "source": "확인"}
    for d in load_all():
        if key_of(name) in [d["key"]] + [key_of(a) for a in d["aliases"]]:
            return {"layer": "저장", "raw": name, "label": d["name"], "aspect": aspect_key(d), "spec": spec_of(d),
                    "source": "AI", "def": d}
    return None


# ── 코드 검사 (기준 만들기 ②) ──────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _corpus() -> tuple:
    """30개 제품 전체 리뷰 (원문, compact)"""
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT content FROM reviews")
            rows = [r[0] or "" for r in cur.fetchall()]
    finally:
        conn.close()
    return tuple((t, compact(t)) for t in rows)


@lru_cache(maxsize=1)
def _name_tokens() -> tuple:
    """제품 · 브랜드 이름 낱말 (대괄호 속 홍보 문구는 뺌) + 30개 밖 브랜드"""
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT goods_name FROM products")
            names = [r[0] or "" for r in cur.fetchall()]
    finally:
        conn.close()
    toks = set(OTHER_BRANDS)
    for n in names:
        n = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", n)
        for t in n.split():
            c = compact(t)
            if len(c) >= 2 and not re.fullmatch(r"[\d a-z+]+", c):
                toks.add(c)
    return tuple(sorted(toks))


@lru_cache(maxsize=1)
def _seven_search_words() -> dict:
    """기준 7개의 실제 검색 단어 (DB aspect_search_words의 'v2:{기준}' 행 — 리뷰를 모은 단어)"""
    from graph.needs_lexicon import NEEDS
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT aspect, words FROM aspect_search_words WHERE aspect = ANY(%s)",
                        ([f"v2:{n.key}" for n in NEEDS],))
            return {a[3:]: json.loads(w) for a, w in cur.fetchall()}
    finally:
        conn.close()


def _seven_words(skip: str = "") -> set:
    """기존 7개 기준 단어 (skip: 실험에서 '처음 보는 기준'으로 다루는 기준은 뺌)
    11-30 고침: 전에는 graph/review_text.REVIEW_WORDS(인용 검사용 목록)를 써서 실제 검색 단어와 달랐음
      (화장 궁합의 '잘먹' · '화잘먹'이 인용용 목록에 없어, 흡수 묶음의 '잘먹'이 겹침 검사를 통과함)
      → 실제 리뷰를 모은 검색 단어(v2:{기준})와 비교"""
    return {compact(w) for k, ws in _seven_search_words().items() if k != skip for w in ws if compact(w)}


def _sentences(text: str, w: str) -> list[str]:
    """단어가 든 문장 하나 (보여 주기용, 120자까지)"""
    for sent in re.split(r"(?<=[.!?~…])\s+|\n+", text or ""):
        if w in compact(sent):
            return [" ".join(sent.split())[:120]]
    return []


def review_snippets(raw: str, name: str = "", n: int = 6, anchors: list[str] | None = None) -> dict:
    """고치기 단계에 같이 줄 실제 리뷰 문장 (11-30 문서 세션 요청 · 모든 기준에 같은 규칙)
    held-out H1에서 AI가 0건 단어를 고칠 때 실제 리뷰 말을 보지 못해 또 0건 단어를 냄 → 리뷰에 실제로 쓰인 줄기를 보게 함
      핵심어 후보 = 사용자 표현의 낱말 전부(조사 뗌) + 기준 이름, 각각 끝 글자 하나 뗀 꼴까지 (2글자 이상)
      → 3건 이상 · 10% 이하 중 가장 드문 말 (11-30 결정 6-6)
      (예: '○○한' → '○○'). 걸린 리뷰 중 고르게 n개의 문장
    → {"word": 찾은 말, "hits": 걸린 리뷰 수, "sentences": [문장]}  (못 찾으면 word ""), LLM 없음"""
    corpus = _corpus()
    cands = []
    # 11-30 결정 6-6: 첫 낱말만이 아니라 표현의 낱말 전부 + 기준 이름 ('쓰기 편한 용기' → 쓰기 · 편한 · 용기)
    #   순서: AI가 낸 주제어 → 꾸미는 말 꼴이 아닌 낱말(끝이 '-한 · -운 · -해' 같은 용언 꼴이면 뒤로) → 기준 이름
    words_ = core_words(raw)
    # 꾸미는 말 꼴은 조사를 떼기 전 원래 낱말 끝으로 봄 ('가려지는'의 '는'을 조사로 떼면 '가려지'가 되어 못 가림)
    pred = {w for t in (raw or "").split() for w in core_words(t) if compact(t).endswith(PREDICATE_TAIL)}
    groups = [[compact(a) for a in anchors or [] if compact(a)],               # 0: AI가 낸 주제어
              [w for w in words_ if w not in pred],                            # 1: 꾸미는 말 꼴이 아닌 낱말
              [w for w in words_ if w in pred],                                # 2: 꾸미는 말 꼴
              [compact(name or "")]]                                           # 3: 기준 이름
    for gi, grp in enumerate(groups):
        for base in grp:
            # 끝 글자 하나까지만 뗌 (활용 어미 '○○한' → '○○'). 더 떼면 '없는'처럼 아무 리뷰에나 걸리는 조각이 됨 (단위 시험에서 발견)
            for k in (len(base), len(base) - 1):
                if k >= 2 and base[:k] not in [c for _, c in cands]:
                    cands.append((gi, base[:k]))
    total = len(corpus) or 1
    found = [(gi, w, [t for t, c in corpus if w in c]) for gi, w in cands]
    # 고르는 순서: 무리 순서 → 같은 무리 안에서는 드문 말(더 구체적인 말). 3건 이상 · 10% 이하 먼저, 없으면 1건 이상
    ok = [(w, h) for gi, w, h in sorted(found, key=lambda f: (f[0], len(f[2])))
          if ANCHOR_MIN_HITS <= len(h) <= COVERAGE_MAX * total]
    rest = [(w, h) for gi, w, h in sorted(found, key=lambda f: (f[0], len(f[2]))) if h]
    for w, hit in (ok or rest)[:1]:
        if hit:
            step = max(1, len(hit) // n)
            sents = []
            for t in hit[::step]:
                for x in _sentences(t, w):
                    if x not in sents:
                        sents.append(x)
                if len(sents) >= n:
                    break
            return {"word": w, "hits": len(hit), "sentences": sents}
    return {"word": "", "hits": 0, "sentences": []}


def snippets_text(sn: dict) -> str:
    if not sn.get("word"):
        return ""
    lines = "\n".join(f"- “{x}”" for x in sn["sentences"])
    return (f"\n\n참고 — 사용자 표현의 핵심어 '{sn['word']}'가 든 실제 리뷰 문장 (30개 제품 리뷰 중 {sn['hits']}건에서 고름):\n"
            f"{lines}\n이 문장들에 실제로 쓰인 말에서 줄기를 고르면 0건 단어를 피할 수 있습니다 (문장 그대로 베끼지 말고 짧은 줄기로).")


# 꾸미는 말 · 서술어 꼴 끝 글자 (한국어 활용 어미의 일반 꼴 — 주제어 후보에서 뒤로 미룸, 빼지는 않음)
PREDICATE_TAIL = ("한", "운", "된", "던", "해", "돼", "져", "게", "고", "워", "진", "린", "른", "쁜", "픈", "는", "은",
                  "여", "어", "아", "요", "까", "니")      # 묻는 꼴 끝 ('보여' · '나아' · '돼요' …) — 11-30 '매끈해 보여'에서 '보여'를 잡던 것
# 재사용(same_as) 기록 (11-30 olive_docs 결정 5 (나), 차단 없음): 핵심어 든 리뷰에서 기존 기준 X가 얼마나 같이 나오나
#   10개 라벨 열 = reviews 열 (산뜻함 · 보습 · 자극없음 · 백탁없음 · 밀림없음 · 발림성 · 번들거림없음 = 지금 7개,
#   non_sticky · longevity · no_eye_irritation = v1 라벨 그대로 남은 열)
REUSE_COLS = ["fresh", "non_sticky", "moisture", "mild", "no_whitecast", "no_pilling", "longevity", "no_eye_irritation",
              "spreadability", "non_oily"]


def reuse_stats(raw: str, resolved: dict, anchors: list[str] | None = None) -> dict:
    """same_as로 고른 기존 기준 X → {핵심어, n, X 라벨 수, lift, 상대 lift, X 순위, lift 1위 열} (DB만, LLM 없음)
    매칭은 공백 제거(compact) 부분 문자열 하나로 통일. 핵심어는 review_snippets와 같은 고르기"""
    from graph.needs_lexicon import NEEDS_BY_KEY
    corpus_ids = _corpus_ids()
    w = review_snippets(raw, "", n=1, anchors=anchors)["word"]      # AI가 낸 주제어가 있으면 먼저
    hit = {i for i, c in corpus_ids if w and w in c}
    total = len(corpus_ids) or 1
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id::text, " + ", ".join(REUSE_COLS) + " FROM reviews")
            rows = cur.fetchall()
            col_lab = {col: {r[0] for r in rows if r[k + 1] in ("positive", "negative")} for k, col in enumerate(REUSE_COLS)}
            x_col, x_ids = None, None
            if resolved.get("layer") == "7개":
                x_col = NEEDS_BY_KEY[resolved["need"]].stat
                x_ids = col_lab.get(x_col, set())
            elif resolved.get("aspect"):
                cur.execute("SELECT review_id FROM review_aspects_extra WHERE aspect = %s AND sentiment IN ('positive','negative')",
                            (resolved["aspect"],))
                x_ids = {r[0] for r in cur.fetchall()}
    finally:
        conn.close()

    def lift(ids):
        base = len(ids) / total
        return (len(hit & ids) / len(hit)) / base if hit and base else 0.0
    lifts = {col: round(lift(ids), 2) for col, ids in col_lab.items()}
    x_name = x_col or resolved.get("aspect") or resolved.get("label", "")
    x_lift = round(lift(x_ids or set()), 2)
    allv = dict(lifts)
    allv[x_name] = x_lift
    mean10 = sum(lifts.values()) / len(lifts) if lifts else 0
    order = sorted(allv, key=lambda k: -allv[k])
    return {"word": w, "n": len(hit), "x": resolved.get("label"), "x_key": x_name, "x_labels": len(hit & (x_ids or set())),
            "lift": x_lift, "rel_lift": round(x_lift / mean10, 2) if mean10 else None, "x_rank": order.index(x_name) + 1,
            "of": len(order), "top": order[0] if order else "", "top_lift": allv[order[0]] if order else None,
            "lifts10": lifts}


@lru_cache(maxsize=1)
def _corpus_ids() -> tuple:
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id::text, content FROM reviews")
            return tuple((r[0], compact(r[1] or "")) for r in cur.fetchall())
    finally:
        conn.close()


REUSE_LOG = "logs/criteria_reuse.jsonl"     # 단위 시험은 다른 파일로 바꿔 씀 (운영 기록과 섞이지 않게)


def log_reuse(rec: dict) -> None:
    """운영 로그: REUSE_LOG (기본 logs/criteria_reuse.jsonl, logs/는 .gitignore)"""
    import os
    import time
    os.makedirs(os.path.dirname(REUSE_LOG) or ".", exist_ok=True)
    with open(REUSE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}, ensure_ascii=False) + "\n")


ANCHOR_MIN_HITS = 3              # 주제어는 30개 제품 리뷰에서 3건 이상 (11-30 olive_docs 결정 6-2)


def anchor_counts(cands: list[str], exclude: list[str] | None = None) -> list[dict]:
    """주제어 후보마다 30개 제품 리뷰 수 (경계 규칙 word_in) · 비율 · 문장 2개 — 고치기 단계에 넘김 (코드 계산)"""
    from graph.needs import word_in
    corpus = _corpus()
    total = len(corpus) or 1
    out = []
    for w in dict.fromkeys(compact(x) for x in cands if compact(x)):
        hit = [t for t, c in corpus if w in c and word_in(t, w, exclude or ())]
        ex = []
        for t in hit[:: max(1, len(hit) // 2)][:2]:
            ex += _sentences(t, w)
        out.append({"word": w, "hits": len(hit), "share": round(len(hit) / total, 4), "examples": ex[:2]})
    return out


def check_words(pos_words: list[str], neg_words: list[str], exclude: list[str] | None = None,
                skip_seven: str = "", name: str = "", raw: str = "",
                anchors: list[str] | None = None, desc: dict | None = None) -> dict:
    """
    단어마다: 걸린 리뷰 수 · 비율 · 문장 2~3개 · 문제 목록
      한 글자 / 전체 리뷰의 10% 넘게 걸림 / 제품 · 브랜드 이름 조각 / 기존 7개 기준 단어와 겹침
    → {"words": {단어: {...}}, "flagged": [문제 있는 단어], "total": 전체 리뷰 수}
    """
    corpus = _corpus()
    total = len(corpus) or 1
    exclude = auto_exclude(list(pos_words) + list(neg_words), name, exclude or [], raw)   # 한 글자 예외의 자동 제외 낱말
    # 제외 낱말 검사 (11-30 실험 (a) v2에서 발견): 제외 낱말은 '찾을 단어를 품은 더 긴 다른 낱말'이어야 함 (예: '향' → '영향').
    #   찾을 단어와 같거나 찾을 단어 속에 들어 있는 제외 낱말은 그 단어를 지워 버림 → 검사를 피해 가는 길이 됨
    #   (보습: 걸린 '촉촉' · '건조'를 제외 낱말에 넣어 통과 → '촉촉함' · '건조함'까지 0건) → 문제로 보고 뺌
    all_words = [compact(w) for w in list(pos_words) + list(neg_words) if compact(w)]
    bad_exclude = [x for x in (exclude or []) if compact(x) and
                   not any(len(compact(x)) > len(w) and w in compact(x) for w in all_words)]
    exclude = [x for x in (exclude or []) if x not in bad_exclude]
    names = _name_tokens()
    seven = _seven_words(skip_seven)
    excl = [compact(x) for x in (exclude or []) if compact(x)]
    out, flagged = {}, []
    from graph.needs import word_in
    # 주제어 (11-30 결정 6): 사용자 표현 속 말이거나 같은 뜻 말 · 리뷰 3건 이상 · 전체의 10% 이하 · 한 글자 · 이름 조각 · 7개 겹침 검사
    anchors_ok = []
    for a in (anchors or []):
        w = compact(a)
        info = {"side": "anchor", "hits": 0, "share": 0.0, "examples": [], "problems": []}
        if len(w) < 2 and not allowed_one_char(w, name, raw):
            info["problems"].append("한 글자")
        else:
            hit = [t for t, c in corpus if w in c and word_in(t, w, exclude or ())]
            info["hits"], info["share"] = len(hit), round(len(hit) / total, 4)
            for t in hit[:3]:
                info["examples"] += _sentences(t, w)
            if len(hit) < ANCHOR_MIN_HITS:
                info["problems"].append(f"주제어가 30개 제품 리뷰에서 {len(hit)}건 — {ANCHOR_MIN_HITS}건 이상이어야")
            if len(hit) / total > COVERAGE_MAX:
                info["problems"].append(f"주제어가 전체 리뷰의 {round(100 * len(hit) / total)}%에 걸림 (10% 넘음)")
            holders = [nm for nm in names if w in nm and w != nm]
            in_name = 0
            for t in hit:                       # 이 리뷰에서 이름 속에만 나오면 이름 조각 (단어 검사와 같은 방식)
                rest = compact(t)
                for nm in holders:
                    rest = rest.replace(nm, " ")
                if holders and w not in rest:
                    in_name += 1
            if hit and in_name / len(hit) > NAME_SHARE_MAX:
                info["problems"].append(f"제품 · 브랜드 이름 조각 (걸린 리뷰 {in_name}/{len(hit)}건이 이름 속)")
            same = sorted(x for x in seven if x == w or w in x)
            if same:
                info["problems"].append(f"기존 7개 기준 단어와 겹침 ({', '.join(same[:3])})")
        key = f"(주제어) {a}"
        out[key] = info
        if info["problems"]:
            flagged.append(key)
        else:
            anchors_ok.append(w)
    if desc is not None:
        for k in ("desc_pos", "desc_neg"):
            if not (desc.get(k) or "").strip():
                out[f"(설명) {k}"] = {"side": "desc", "hits": 0, "share": 0.0, "examples": [],
                                     "problems": [f"판별 설명 {k}가 비어 있음 — 채워야 함"]}
                flagged.append(f"(설명) {k}")
    for side, ws in (("pos", pos_words), ("neg", neg_words)):
        for word in ws:          # (사용자 표현 인자 raw와 이름이 겹치지 않게 — 11-30)
            w = compact(word)
            info = {"side": side, "hits": 0, "share": 0.0, "examples": [], "problems": []}
            if len(w) < 2 and not allowed_one_char(w, name, raw):
                info["problems"].append("한 글자")
            else:
                hits, in_name = 0, 0
                for text, c in corpus:
                    cc = c
                    for e in excl:
                        cc = cc.replace(e, " ")
                    if w in cc and word_in(text, w, excl):      # 11-30 결정 6-5: 경계를 넘어 걸리는 자리는 셈하지 않음
                        hits += 1
                        holders = [t for t in names if w in t and w != t]
                        rest = cc
                        for t in holders:
                            rest = rest.replace(t, " ")
                        if holders and w not in rest:     # 이 리뷰에서는 이름 속에만 나옴
                            in_name += 1
                        if len(info["examples"]) < 3:
                            info["examples"] += _sentences(text, w)
                info["hits"], info["share"] = hits, round(hits / total, 4)
                if hits == 0:
                    # 11-30: 30개 제품 리뷰에서 한 건도 안 걸리는 단어는 쓸모없음 (v7로 만든 '다크닝없다'처럼 '…다' 기본형을 쓴 경우)
                    info["problems"].append("30개 제품 리뷰에서 0건 — 리뷰에 쓰이는 줄기(어간)로")
                if hits / total > COVERAGE_MAX:
                    info["problems"].append(f"전체 리뷰의 {round(100 * hits / total)}%에 걸림 (10% 넘음)")
                if hits and in_name / hits > NAME_SHARE_MAX:
                    info["problems"].append(f"제품 · 브랜드 이름 조각 (걸린 리뷰 {in_name}/{hits}건이 이름 속)")
                # 겹침 규칙 (11-30 문서 세션 결정): AI 단어가 7개 단어와 같거나 7개 단어 속에 들어가면(더 넓은 말) 막음.
                #   AI 단어가 7개 단어를 품은 더 긴 말(뜻을 좁힌 말, 예: '눈따갑' ⊃ '따갑')이면 허용. '잘먹'(= 잘먹 ⊂ 화잘먹)은 막힘
                same = sorted(s for s in seven if s == w or w in s)
                if same:
                    info["problems"].append(f"기존 7개 기준 단어와 겹침 ({', '.join(same[:3])})")
                # 11-30 결정 6-3: 평가어('편리' · '불편' 등)는 단독 검색 단어 불가 — 검증된 주제어를 품은 말만
                if anchors is not None and not any(a in w for a in anchors_ok):
                    info["problems"].append("주제어를 품지 않은 말 — 단독 검색 단어로 쓸 수 없음 (주제어를 품은 말로)")
            out[word] = info
            if info["problems"]:
                flagged.append(word)
    for x in bad_exclude:
        out[f"(제외) {x}"] = {"side": "exclude", "hits": 0, "share": 0.0, "examples": [],
                             "problems": ["제외 낱말이 찾을 단어를 품은 더 긴 낱말이 아님 (찾을 단어를 지워 버림)"]}
        flagged.append(f"(제외) {x}")
    return {"words": out, "flagged": flagged, "total": total, "bad_exclude": bad_exclude, "exclude": exclude,
            "anchors_ok": anchors_ok, "anchors_given": [compact(a) for a in anchors or [] if compact(a)]}
