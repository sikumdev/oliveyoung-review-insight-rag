"""
rag/instant.py
7개 밖 기준 즉석 판별 (10단계 · 11-28부터 기준 7개 · 11-30부터 AI가 만든 기준도 같은 길)

대상: other_needs 중 리뷰로 판별할 수 있는 기준 (표현 사전 ②의 judgeable: 흡수 · 피지/유분 · 향 · 톤업)
      가격 · 자차 종류처럼 제품 정보인 조건은 판별하지 않음 ("지원하지 않는 조건")

1. 리뷰 고르기: 기준 검색 단어(사전 ② + LLM이 보충한 긍정 · 부정 표현)가 들어간 리뷰를 대상 제품에서 **전부**
   (질문 문장으로 벡터 검색해 상위 N개를 뽑지 않음 — 긍정 문장 검색은 긍정률을 부풀림)
2. 판별: LLM이 리뷰마다 positive / negative / none (20개씩 묶어 병렬). 코드가 세고, 보정 긍정률은 공용 함수로
3. 저장: review_aspects_extra(review_id, goods_no, aspect, sentiment, source='즉석', created_at)
         aspect_search_words(aspect, words) — 이미 판별한 (리뷰, 기준)은 다시 판별하지 않음
4. 단어가 든 리뷰가 제품당 5건 미만이면 "리뷰에서 거의 언급되지 않는 기준" → 판정하지 않음
5. 톤업은 피부톤 3묶음(쿨 · 웜 · 뉴트럴)별 숫자도 셈 — 검증용으로만 남김. 답변에는 쓰지 않음
   (11-27: 톤업 제품만의 반쪽 검증에서 묶음 고유 차이 상관 0.02 → 피부톤은 보여 줄 리뷰를 고르는 데만 씀)
"""

from graph.fmt import pct
import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

from rag.retriever import get_conn, load_product_stats, SMOOTHING_K, MIN_MENTION

BATCH = 20
WORKERS = 8
MIN_WORD_REVIEWS = 5     # (11-30부터 판정 문턱으로 쓰지 않음 — 문턱은 언급 수 MIN_MENTION 하나. 이름만 남김)
TONE_MIN = 20            # 내 피부톤 묶음 리뷰가 이보다 적으면 묶음 숫자를 붙이지 않음
TONE_GROUPS = {"쿨": ("B01", "B05"), "웜": ("B02", "B04", "B06"), "뉴트럴": ("B03",)}
TONE_TO_GROUP = {"쿨톤": "쿨", "여름쿨": "쿨", "웜톤": "웜", "봄웜": "웜", "가을웜": "웜", "뉴트럴": "뉴트럴"}

# 11-30 화면 결정: 확인 기준의 칭찬 줄 · 불만 줄 이름표 (판별 설명의 positive / negative에서 옴, olive_docs 확인 대기)
ASPECT_LABELS = {
    "흡수": ("빨리 스며들어요", "겉돌아요"),
    "향": ("향이 거슬리지 않아요", "향이 강해요"),
    "톤업": ("자연스럽게 화사해져요", "톤업이 아쉬워요"),
    "지속력": ("오래 가요", "금방 지워져요"),
    "눈시림": ("눈이 안 시려요", "눈이 시려요"),
    "피지·유분": ("유분을 잡아 줘요", "유분이 많아요"),
}

ASPECT_DESC = {
    "흡수": "바른 뒤 피부에 빨리 스며드는지 (positive = 흡수 잘 됨 · 빨리 스며듦, negative = 겉돎 · 흡수 안 됨)",
    "피지·유분": "피지 · 유분 · 번들거림을 잡아 주는지 (positive = 번들거리지 않음 · 피지 조절, negative = 번들거림 · 유분 많음)",
    "향": "향이 거슬리지 않는지 (positive = 무향 · 향이 약하거나 좋음, negative = 향이 강함 · 냄새가 거슬림)",
    "톤업": "이 제품을 발랐을 때 톤업(얼굴을 화사하게 밝혀 주는 효과)이 잘 되는지 (positive = 자연스럽게 화사해짐, "
            "negative = 톤업이 약함 · 부자연스럽게 하얗거나 회색빛). "
            "톤업이 없어서 좋다, 톤업 제품이 아니라서 좋다, 톤업 싫어하는데 괜찮다처럼 톤업 효과가 없다는 말은 none",
    # 11-28 기준 7개로 바꾸면서 미리 집계에서 내려온 기준 (판별 설명은 data/relabel_v2.py DESC와 같음)
    "지속력": "바른 선크림 · 그 위 화장이 시간이 지나도 지워지거나 무너지지 않는지 (땀 · 물에 안 지워짐 포함). "
              "positive = 오래 간다 · 안 무너진다 · 안 지워진다, negative = 금방 지워진다 · 무너진다. "
              "용량을 오래 쓴다, 오래 써 왔다, 유통기한, 촉촉함 · 보습 · 산뜻함 · 시원함이 오래 간다, 제품 광고 문구는 none",
    "눈시림": "눈가에 발라도 눈이 시리거나 따갑지 않은지 (positive = 눈시림 없다 · 눈 안 따갑다, "
              "negative = 눈이 시리다 · 따갑다 · 눈물이 난다). 눈이 아닌 피부 자극은 none",
    # 확인용: 이미 라벨이 있는 기준을 새 기준처럼 판별해 비교 (10단계 확인)
    "백탁 없음(검증)": "바른 뒤 하얗게 뜨지 않는지 (positive = 백탁 없음, negative = 백탁 있음 · 하얗게 뜸)",
    "보습(검증)": "촉촉하고 건조하지 않은지 (positive = 촉촉함 · 보습 좋음, negative = 건조함 · 당김)",
}
# 단어는 들어 있지만 그 기준이 아닌 낱말 (예: '영향'의 '향')
EXCLUDE_WORDS = {
    "향": ["영향", "방향", "향상", "지향", "성향", "경향", "취향", "향후", "향해"],
}
# 공백을 지운 글에서 단어를 찾는 기준 (data/relabel_v2.py와 같은 방식 — 그때 만든 라벨을 그대로 이어 쓰려고)
#   지속력 · 눈시림: 11-28 미리 집계에서 내려오며 review_aspects_v2 라벨을 저장분(source='v2이관')으로 옮김
COMPACT_MATCH = {"지속력": r"(너무)+너?", "눈시림": None}

BASE_WORDS = {
    "흡수": ["흡수", "스며", "겉돌"],
    "피지·유분": ["피지", "유분", "번들", "개기름", "기름"],
    "향": ["향", "냄새", "무향"],
    "톤업": ["톤업", "톤 업", "화사", "톤보정", "밝아", "환해"],
    "백탁 없음(검증)": ["백탁", "하얗", "허옇"],
    "보습(검증)": ["보습", "촉촉", "건조", "당김", "당겨"],
}


# ── 저장소 ───────────────────────────────────────────────────────────────────

def ensure_tables():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS review_aspects_extra (
                    review_id  TEXT NOT NULL,
                    goods_no   VARCHAR(20) NOT NULL,
                    aspect     VARCHAR(40) NOT NULL,
                    sentiment  VARCHAR(10) NOT NULL,
                    source     VARCHAR(10) NOT NULL DEFAULT '즉석',
                    created_at TIMESTAMP DEFAULT NOW(),
                    PRIMARY KEY (review_id, aspect)
                )""")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS aspect_search_words (
                    aspect     VARCHAR(40) PRIMARY KEY,
                    words      TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                )""")
        conn.commit()
    finally:
        conn.close()


class MoreWords(BaseModel):
    words: list[str] = Field(description="리뷰에서 이 기준을 말할 때 흔히 쓰는 짧은 단어 · 어간 (긍정 · 부정 모두, 최대 8개)")


def search_words(aspect: str) -> list[str]:
    """기준 검색 단어 = 사전 ② + LLM이 보충한 긍정 · 부정 표현 (처음 한 번 만들고 저장)"""
    ensure_tables()
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT words FROM aspect_search_words WHERE aspect = %s", (aspect,))
            row = cur.fetchone()
        if row:
            return json.loads(row[0])
        words = list(BASE_WORDS.get(aspect, [aspect]))
        try:
            from graph.llm import get_llm
            r: MoreWords = get_llm().with_structured_output(MoreWords).invoke([
                {"role": "system", "content": "선크림 리뷰에서 아래 기준을 말할 때 쓰는 단어를 보충하세요. "
                                              "검색용이라 2~4글자 어간으로 (예: '스며', '겉돌'). 너무 흔한 단어('좋', '선크림')는 빼세요."},
                {"role": "human", "content": f"기준: {aspect} — {ASPECT_DESC.get(aspect, '')}\n이미 있는 단어: {words}"},
            ])
            base = list(words)
            for w in r.words:
                w = w.strip()
                # 보충 단어는 기본 단어를 품은 표현만 (예: '흡수력', '향긋') — '촉촉' · '산뜻'처럼 다른 기준 단어가
                # 섞이면 리뷰가 넓게 잡혀 다른 기준을 판별하게 됨 (11-27 확인: 피지 2,715건 · 향 1,303건)
                if 2 <= len(w) <= 6 and w not in words and any(b.replace(" ", "") in w for b in base):
                    words.append(w)
        except Exception:
            pass
        with conn.cursor() as cur:
            cur.execute("INSERT INTO aspect_search_words (aspect, words) VALUES (%s, %s) ON CONFLICT (aspect) DO NOTHING",
                        (aspect, json.dumps(words, ensure_ascii=False)))
        conn.commit()
        return words
    finally:
        conn.close()


def _reviews_with_words(goods_nos: list[str], words: list[str]) -> list[dict]:
    """대상 제품에서 단어가 든 리뷰 전부"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id::text, goods_no, content, skin_type, skin_tone FROM reviews "
                "WHERE goods_no = ANY(%s) AND content ILIKE ANY(%s)",
                (goods_nos, [f"%{w}%" for w in words]),
            )
            rows = [dict(zip(["id", "goods_no", "content", "skin_type", "skin_tone"], r)) for r in cur.fetchall()]
    finally:
        conn.close()
    return rows


def _all_reviews(goods_nos: list[str]) -> list[dict]:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id::text, goods_no, content, skin_type, skin_tone FROM reviews WHERE goods_no = ANY(%s)",
                        (goods_nos,))
            return [dict(zip(["id", "goods_no", "content", "skin_type", "skin_tone"], r)) for r in cur.fetchall()]
    finally:
        conn.close()


def _has_word(text: str, words: list[str], exclude: list[str]) -> bool:
    for ex in exclude:
        text = text.replace(ex, " ")
    return any(w in text for w in words)


def _judged(aspect: str, ids: list[str]) -> dict[str, str]:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT review_id, sentiment FROM review_aspects_extra WHERE aspect = %s AND review_id = ANY(%s)",
                        (aspect, ids))
            return dict(cur.fetchall())
    finally:
        conn.close()


class OneJudgment(BaseModel):
    i: int = Field(description="리뷰 번호")
    s: Literal["positive", "negative", "none"]


class BatchJudgment(BaseModel):
    items: list[OneJudgment]


def _judge_batch(aspect: str, batch: list[dict], spec: dict | None = None) -> list[tuple[str, str]]:
    """spec(AI가 만든 기준, graph/criteria.spec_of)이 있으면 그 이름 · 설명으로. 공통 규칙은 코드가 뒤에 붙임"""
    from graph.llm import get_judge_llm
    from data.relabel_v2 import COMMON_RULE
    name, desc = (spec["name"], spec["desc"]) if spec else (aspect, ASPECT_DESC.get(aspect, aspect))
    text = "\n".join(f"[{i}] {' '.join(r['content'].split())[:300]}" for i, r in enumerate(batch))
    res: BatchJudgment = get_judge_llm().with_structured_output(BatchJudgment).invoke([
        {"role": "system", "content":
            f"선크림 리뷰마다 기준 '{name}'에 대해 판별하세요: {desc}\n"
            "그 기준에 대해 좋다는 말이면 positive, 나쁘다는 말이면 negative, 그 기준 얘기가 아니거나 판단할 수 없으면 none. "
            "모든 리뷰 번호에 하나씩.\n" + COMMON_RULE},
        {"role": "human", "content": text},
    ])
    got = {j.i: j.s for j in res.items}
    return [(batch[i]["id"], got.get(i, "none")) for i in range(len(batch))]


def matching_reviews(aspect: str, goods_nos: list[str], words: list[str] | None = None,
                     spec: dict | None = None) -> list[dict]:
    """대상 제품에서 그 기준 단어가 든 리뷰 전부 = 필터 (judge와 요약 근거 리뷰가 같이 씀 — 11-30에 judge에서 떼어 냄)
    spec(AI가 만든 기준)이면: 공백을 지운 글에서 제외 낱말을 지우고 단어를 찾음"""
    if spec:
        from graph.needs import compact
        ws = [compact(w) for w in spec["words"] if len(compact(w)) >= 2 or compact(w) == compact(spec.get("name", ""))
              or compact(w) in spec.get("allow_one", [])]
        ex = sorted((compact(x) for x in spec.get("exclude", []) if compact(x)), key=len, reverse=True)
        out = []
        from graph.needs import word_in
        for r in _all_reviews(goods_nos):
            c = compact(r["content"])
            for e in ex:
                c = c.replace(e, " ")
            if any(w in c for w in ws):
                # 11-30 결정 6-5: 주제어로 만든 기준은 경계를 넘어 걸린 자리를 버림 ('사용 기간'의 '용기').
                #   주제어 없는 이전 기준은 판별해 둔 숫자가 바뀌지 않게 그대로
                if spec.get("anchors") and not any(word_in(r["content"], w, ex) for w in ws):
                    continue
                out.append(r)
        return out
    words = words if words is not None else search_words(aspect)
    if aspect in COMPACT_MATCH:
        import re as _re
        from graph.needs import compact
        ign = COMPACT_MATCH[aspect]
        return [r for r in _all_reviews(goods_nos)
                if any(w in (_re.sub(ign, " ", compact(r["content"])) if ign else compact(r["content"])) for w in words)]
    return [r for r in _reviews_with_words(goods_nos, words)
            if _has_word(r["content"], words, EXCLUDE_WORDS.get(aspect, []))]


def judge(aspect: str, goods_nos: list[str], on_progress=None, spec: dict | None = None) -> dict:
    """
    즉석 판별 → {"aspect", "per_goods": {goods_no: {pos, mention, word_reviews, tones: {묶음: {pos, mention}}}},
                 "judged_now": 이번에 LLM으로 판별한 리뷰 수, "reviews": 단어가 든 리뷰 수, "seconds"}
    이미 판별한 (리뷰, 기준)은 저장된 값을 씀
    """
    t0 = time.time()
    ensure_tables()
    words = spec["words"] if spec else search_words(aspect)
    reviews = matching_reviews(aspect, goods_nos, words, spec=spec)
    done = _judged(aspect, [r["id"] for r in reviews])
    todo = [r for r in reviews if r["id"] not in done]
    if on_progress:
        on_progress(len(reviews), len(todo))
    if todo:
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            results = list(ex.map(lambda b: _safe_batch(aspect, b, spec), batches))
        rows = [(rid, s) for res in results for rid, s in res]   # 실패한 묶음은 [] → 저장 안 함, 다음 호출에서 다시 판별
        gmap = {r["id"]: r["goods_no"] for r in todo}
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                from psycopg2.extras import execute_values
                execute_values(cur, """INSERT INTO review_aspects_extra (review_id, goods_no, aspect, sentiment, source)
                                       VALUES %s ON CONFLICT (review_id, aspect) DO NOTHING""",
                               [(rid, gmap[rid], aspect, s, "AI기준" if spec else "즉석") for rid, s in rows])
            conn.commit()
        finally:
            conn.close()
        done.update(dict(rows))
    per = {g: {"pos": 0, "mention": 0, "word_reviews": 0, "tones": {k: {"pos": 0, "mention": 0} for k in TONE_GROUPS}}
           for g in goods_nos}
    for r in reviews:
        p = per[r["goods_no"]]
        p["word_reviews"] += 1
        s = done.get(r["id"], "none")
        if s in ("positive", "negative"):
            p["mention"] += 1
            p["pos"] += s == "positive"
            grp = next((k for k, codes in TONE_GROUPS.items() if r["skin_tone"] in codes), None)
            if grp:
                p["tones"][grp]["mention"] += 1
                p["tones"][grp]["pos"] += s == "positive"
    failed = len(todo) - len(rows) if todo else 0
    return {"aspect": aspect, "per_goods": per, "judged_now": len(todo) - failed, "failed": failed, "reviews": len(reviews),
            "seconds": round(time.time() - t0, 1), "words": words}


def _safe_batch(aspect, batch, spec=None):
    """3번 실패하면 [] (11-30 고침: 전에는 묶음 20건을 전부 'none'으로 돌려주고 그게 저장돼 계속 재사용됐음.
    data/relabel_v2.py처럼 실패한 묶음은 저장하지 않고, 다음 호출에서 그 리뷰만 다시 판별)"""
    for attempt in range(3):
        try:
            return _judge_batch(aspect, batch, spec)
        except Exception:
            time.sleep(1 + attempt)
    return []


def smoothed(per_goods: dict) -> dict[str, dict]:
    """보정 긍정률 (공용 함수 smoothed_rates와 같은 식) — 단어가 든 리뷰 5건 미만 제품은 제외"""
    from rag.retriever import smoothed_rates
    rows = []
    for g, v in per_goods.items():
        m = v["mention"]
        rows.append({"goods_no": g, "x_pos": (v["pos"] / m) if m >= MIN_MENTION else None, "x_mention": m})
    rates = smoothed_rates("x", rows)
    return {g: r for g, r in rates.items() if per_goods[g]["mention"] >= MIN_MENTION}


def z_scores(per_goods: dict) -> dict[str, float]:
    """추천 점수에 더할 기준별 z (기준 7개와 같은 방식, 추천은 11-28에 뺌). 판정하지 않는 제품은 0 (평균)"""
    import statistics
    rates = smoothed(per_goods)
    if len(rates) < 2:
        return {}
    vals = {g: r["p"] for g, r in rates.items()}
    mu, sd = statistics.mean(vals.values()), statistics.pstdev(vals.values()) or 1.0
    return {g: (v - mu) / sd for g, v in vals.items()}


def metric_of(per_goods: dict, goods_no: str, label: str, spec: dict | None = None) -> dict:
    v = per_goods.get(goods_no, {"pos": 0, "mention": 0, "word_reviews": 0})
    m = v["mention"]
    ok = m >= MIN_MENTION
    return {"need": label, "label": label, "pos": (v["pos"] / m) if ok else None,
            "pct": pct(v["pos"] / m) if ok else None, "mention": m,
            "pos_n": v["pos"], "neg_n": m - v["pos"], "neg_pct": (100 - pct(v["pos"] / m)) if ok else None,   # 11-30 칭찬 · 불만
            # 이름표: AI가 만든 기준(spec)이면 저장된 이름표, 확인 기준이면 ASPECT_LABELS, 없으면 '' (화면이 일반 규칙)
            "label_pos": (spec or {}).get("label_pos") or ASPECT_LABELS.get(label, ("", ""))[0],
            "label_neg": (spec or {}).get("label_neg") or ASPECT_LABELS.get(label, ("", ""))[1],
            "few": m < 10, "instant": True, "rare": m < MIN_MENTION, "basis": "지금 판별한 숫자"}


def tone_metric(per_goods: dict, goods_no: str, skin_tone: str) -> dict | None:
    """톤업: 내 피부톤 묶음 숫자 (20건 미만이면 붙이지 않고 그 사실을 돌려줌)"""
    grp = TONE_TO_GROUP.get(skin_tone)
    if not grp:
        return None
    t = per_goods.get(goods_no, {}).get("tones", {}).get(grp, {"pos": 0, "mention": 0})
    return {"group": grp, "pos": (t["pos"] / t["mention"]) if t["mention"] else None, "mention": t["mention"],
            "enough": t["mention"] >= TONE_MIN}


def fetch_judged(goods_no: str, aspect: str, sentiment: str, skin_type_code: str = "", tone_codes: tuple = (),
                 k: int = 3, exclude_ids: tuple = ()) -> list:
    """즉석 판별 결과가 positive/negative인 리뷰 (근거 · 예시 리뷰용)"""
    from rag.retriever import rows_to_docs
    where, params = ["x.aspect = %s", "x.sentiment = %s", "r.goods_no = %s"], [aspect, sentiment, goods_no]
    if skin_type_code:
        where.append("r.skin_type = %s"); params.append(skin_type_code)
    if tone_codes:
        where.append("r.skin_tone = ANY(%s)"); params.append(list(tone_codes))
    if exclude_ids:
        where.append("NOT (r.id::text = ANY(%s))"); params.append([str(i) for i in exclude_ids])
    params.append(k)
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"""SELECT r.id, r.goods_no, p.goods_name, r.content, r.score, r.is_repurchase,
                                   r.skin_type, r.skin_tone, r.created_at, x.sentiment AS aspect_label
                            FROM review_aspects_extra x JOIN reviews r ON r.id::text = x.review_id
                            JOIN products p ON p.goods_no = r.goods_no
                            WHERE {' AND '.join(where)} ORDER BY r.created_at DESC LIMIT %s""", params)
            cols = [d[0] for d in cur.description]
            return rows_to_docs(cur.fetchall(), cols)
    finally:
        conn.close()


def aspect_prior(aspect: str) -> dict:
    """
    즉석 판별 기준의 보정 평균 (11-30 고침) = 저장된 판별 결과가 있는 제품 전부의 긍정 합 ÷ 언급 합 (언급 수 가중)
    전에는 judge_pair가 smoothed_rates("x", 비교하는 두 제품)를 불러 '두 제품 평균'으로 당겼음
    (retriever.smoothed_rates 주석의 "30개 제품 평균"과 다름). 몇 개 제품으로 낸 평균인지 같이 돌려줌
    → {"prior": 평균(없으면 None), "products": 언급이 있는 제품 수, "mention": 언급 합}
    """
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""SELECT goods_no, count(*) FILTER (WHERE sentiment='positive'),
                                  count(*) FILTER (WHERE sentiment IN ('positive','negative'))
                           FROM review_aspects_extra WHERE aspect = %s GROUP BY goods_no""", (aspect,))
            rows = [r for r in cur.fetchall() if r[2]]
    finally:
        conn.close()
    pos, men = sum(r[1] for r in rows), sum(r[2] for r in rows)
    return {"prior": (pos / men) if men else None, "products": len(rows), "mention": men}


def judge_pair(per_goods: dict, goods_nos: list[str], aspect: str = "", min_mention: int = MIN_MENTION) -> dict:
    """
    비교용 판정 (4단계와 같은 3단계 · 같은 z 식)
    - 문턱 하나 (11-30): 한 제품이라도 언급(칭찬 + 불만)이 min_mention(기본 5) 미만이면 판정하지 않음
    - 보정 평균 (11-30): aspect_prior — 판별해 둔 제품 전부의 평균 (몇 개 제품인지 prior_products에 기록)
      aspect를 안 주면(옛 호출) 비교하는 제품들의 평균
    """
    import math
    cells = {}
    for g in goods_nos:
        v = per_goods[g]
        # 11-30 화면 결정: '칭찬 N% (M건 중)', 숫자 없는 칸은 '언급 M건뿐'
        cells[g] = f"칭찬 {pct(v['pos'] / v['mention'])}% ({v['mention']}건 중)" if v["mention"] >= MIN_MENTION else f"언급 {v['mention']}건뿐"
    counts = {g: {"pos_n": per_goods[g]["pos"], "mention": per_goods[g]["mention"]} for g in goods_nos}   # 화면용 칭찬 · 언급 수
    pr = aspect_prior(aspect) if aspect else {"prior": None, "products": 0, "mention": 0}
    if pr["prior"] is None:
        men = sum(per_goods[g]["mention"] for g in goods_nos)
        pr = {"prior": (sum(per_goods[g]["pos"] for g in goods_nos) / men) if men else 0.5,
              "products": len(goods_nos), "mention": men, "fallback": "비교하는 제품 평균"}
    rare = [g for g in goods_nos if per_goods[g]["mention"] < min_mention]
    if rare or len(goods_nos) < 2:
        why = (f"언급이 {min_mention}건 미만인 제품이 있어 판정하지 않았어요" if min_mention != MIN_MENTION
               else "리뷰에서 거의 언급되지 않는 기준이라 판정하지 않았어요")
        return {"basis": "즉석 판별", "verdict": "판정하지 않음", "winner": None, "z": 0.0, "cells": cells, "values": {},
                "reason": why, "rare": True, "prior": pr, "counts": counts}
    rates = {g: {"p": (per_goods[g]["pos"] + pr["prior"] * SMOOTHING_K) / (per_goods[g]["mention"] + SMOOTHING_K),
                 "mention": per_goods[g]["mention"]} for g in goods_nos}
    order = sorted(goods_nos, key=lambda g: -rates[g]["p"])
    a, b = rates[order[0]], rates[order[1]]
    var = a["p"] * (1 - a["p"]) / (a["mention"] + SMOOTHING_K) + b["p"] * (1 - b["p"]) / (b["mention"] + SMOOTHING_K)
    z = (a["p"] - b["p"]) / math.sqrt(var) if var > 0 else 0.0
    from graph.tools import verdict_from_z
    v = verdict_from_z(z)
    return {"basis": "즉석 판별", "verdict": v, "winner": None if v == "비슷" else order[0], "z": round(z, 2), "prior": pr,
            "cells": cells, "counts": counts, "values": {g: {"pos": per_goods[g]["pos"], "mention": per_goods[g]["mention"]} for g in goods_nos},
            "rank_by": {g: rates[g]["p"] for g in goods_nos}}       # 12-01: 판정과 같은 순서 — 셋 이상 화면 순위
