"""
rag/retriever.py
pgvector 기반 검색 함수
"""

import os
from dotenv import load_dotenv
import psycopg2
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

load_dotenv()

RETRIEVE_K = 30
PRODUCT_K  = 5
SAMPLE_K   = 5

EMBED_MODEL  = "jhgan/ko-sroberta-multitask"
# 집계 · 피부타입 가중치 · 올리브영 공식 통계는 모두 DB에서 읽음
# (data/*.json은 분석 스크립트 산출물이자 DB 적재용 원본)

SKIN_TYPE_MAP = {
    "지성":    "A01",
    "건성":    "A02",
    "복합성":  "A03",
    "복합":    "A03",
    "민감성":  "A04",
    "민감":    "A04",
    "중성":    "A05",
    "복합건성": "A06",
    "복합지성": "A07",
}

SKIN_TYPE_NORMALIZE = {"복합": "복합성", "민감": "민감성"}

def normalize_skin_type(skin_type: str) -> str:
    return SKIN_TYPE_NORMALIZE.get(skin_type, skin_type)

SKIN_TONE_MAP = {
    "쿨톤":    "B01",
    "웜톤":    "B02",
    "뉴트럴톤": "B03",
    "뉴트럴":  "B03",
    "봄웜":    "B04",
    "여름쿨":  "B05",
    "여쿨":    "B05",
    "가을웜":  "B06",
    "갈웜":    "B06",
}

NEEDS_TO_STAT = {   # 기준 7개 (11-28) — graph/needs_lexicon.py NEEDS의 key → product_stats 컬럼
    "보습":        "moisture_pos",
    "발림성":      "spreadability_pos",
    "자극없음":    "mild_pos",
    "산뜻함":      "fresh_pos",
    "백탁없음":    "no_whitecast_pos",
    "밀림없음":    "no_pilling_pos",
    "번들거림없음": "non_oily_pos",
}

AXES_TO_ASPECT: dict[str, str | None] = {   # 기준 7개 (11-28). 발림성은 리뷰 판별 컬럼이 생김 (공식 점수 판정은 뺌)
    "보습력":  "moisture",
    "보습":    "moisture",
    "촉촉함":  "moisture",
    "발림성":  "spreadability",
    "끈적임":  "fresh",
    "산뜻함":  "fresh",
    "흡수력":  None,
    "자극":    "mild",
    "자극없음": "mild",
    "백탁":    "no_whitecast",
    "백탁없음": "no_whitecast",
    "밀림":    "no_pilling",
    "밀림없음": "no_pilling",
    "화장 궁합": "no_pilling",
    "번들거림": "non_oily",
    "번들거림없음": "non_oily",
    "향":      None,
}


_VALID_ASPECTS    = frozenset(["moisture","spreadability","mild","fresh","no_whitecast","no_pilling","non_oily"])
_VALID_SENTIMENTS = frozenset(["positive","negative","both"])

DB_CONFIG = {
    "host":     os.getenv("PG_HOST", "localhost"),
    "port":     int(os.getenv("PG_PORT", 5432)),
    "dbname":   os.getenv("PG_DBNAME", "oliveyoung"),
    "user":     os.getenv("PG_USER", "postgres"),
    "password": os.getenv("PG_PASSWORD", ""),
}

def get_conn():
    return psycopg2.connect(**DB_CONFIG)

_embeddings: HuggingFaceEmbeddings | None = None

def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings

def get_query_embedding(query: str) -> list[float]:
    return get_embeddings().embed_query(query)

_SKIN_WEIGHTS_CACHE: dict | None = None
_REVIEW_SUMMARY_CACHE: dict | None = None
_PRODUCT_STATS_CACHE:  dict | None = None


def _fetch_dicts(sql: str) -> list[dict]:
    """SELECT 결과를 [{컬럼: 값}] 으로"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def load_product_stats() -> dict:
    """
    DB product_stats 테이블 로드 후 캐싱 (추천 점수와 같은 출처)
    반환: {goods_no: {goods_no, total_reviews, {기준}_pos, {기준}_mention, ...}}
    """
    global _PRODUCT_STATS_CACHE
    if _PRODUCT_STATS_CACHE is None:
        rows = _fetch_dicts("SELECT * FROM product_stats")
        _PRODUCT_STATS_CACHE = {
            r["goods_no"]: {k: v for k, v in r.items() if k != "updated_at"}
            for r in rows
        }
    return _PRODUCT_STATS_CACHE

_SKIN_WEIGHTS_DEFAULT = {
    "지성":    {"non_sticky_pos": 0.35, "fresh_pos": 0.30, "mild_pos": 0.20, "moisture_pos": 0.15},
    "건성":    {"moisture_pos": 0.40, "mild_pos": 0.25, "fresh_pos": 0.20, "non_sticky_pos": 0.15},
    "복합성":  {"mild_pos": 0.30, "fresh_pos": 0.25, "moisture_pos": 0.25, "non_sticky_pos": 0.20},
    "민감성":  {"mild_pos": 0.45, "no_whitecast_pos": 0.25, "moisture_pos": 0.20, "fresh_pos": 0.10},
    "중성":    {"mild_pos": 0.30, "fresh_pos": 0.25, "moisture_pos": 0.25, "non_sticky_pos": 0.20},
    "복합건성": {"moisture_pos": 0.35, "mild_pos": 0.30, "fresh_pos": 0.20, "non_sticky_pos": 0.15},
    "복합지성": {"non_sticky_pos": 0.35, "fresh_pos": 0.30, "mild_pos": 0.20, "moisture_pos": 0.15},
    "전체":    {"mild_pos": 0.30, "fresh_pos": 0.25, "moisture_pos": 0.25, "non_sticky_pos": 0.20},
}

def load_skin_type_weights() -> dict:
    """
    DB skin_type_weights 테이블 로드 후 캐싱 (한 행 = 피부타입 1개, 예전 기준 8개 컬럼 — 추천을 뺀 11-28 뒤로 쓰지 않음)
    반환: {피부타입: {"{기준}_pos": 가중치}}
    수집한 5개 피부타입 + "전체"(리뷰 전체, 피부타입 없을 때 내부 대체값)
    복합건성·복합지성은 calculate_weights가 복합성으로 대체
    테이블이 비어 있으면 코드 안 기본값(_SKIN_WEIGHTS_DEFAULT) 사용
    """
    global _SKIN_WEIGHTS_CACHE
    if _SKIN_WEIGHTS_CACHE is None:
        rows = _fetch_dicts("SELECT * FROM skin_type_weights")
        weights = {
            r["skin_type"]: {k: v for k, v in r.items() if k.endswith("_pos")}
            for r in rows
        }
        _SKIN_WEIGHTS_CACHE = weights or _SKIN_WEIGHTS_DEFAULT
    return _SKIN_WEIGHTS_CACHE


# products 테이블의 올리브영 공식 통계 컬럼 (review_summary.json의 metadata와 같은 이름)
_OFFICIAL_STAT_COLS = [
    "stat_rating", "stat_review_count", "stat_skin_type_top",
    "stat_skin_oily_pct", "stat_skin_dry_pct", "stat_skin_complex_pct",
    "spreadability_score", "mildness_score",
]


def load_review_summary() -> dict:
    """
    DB products 테이블(올리브영 공식 통계) 로드 후 캐싱
    반환: {goods_no: {"goods_name": str, "metadata": {...}}}
    → goods_name 포함해서 _format_insights에서 제품명 표시 가능
    """
    global _REVIEW_SUMMARY_CACHE
    if _REVIEW_SUMMARY_CACHE is None:
        rows = _fetch_dicts(
            f"SELECT goods_no, goods_name, {', '.join(_OFFICIAL_STAT_COLS)} FROM products"
        )
        _REVIEW_SUMMARY_CACHE = {
            r["goods_no"]: {
                "goods_name": r.get("goods_name") or "",
                "metadata":   {c: r[c] for c in _OFFICIAL_STAT_COLS if r.get(c) is not None},
            }
            for r in rows
        }
    return _REVIEW_SUMMARY_CACHE

RECENT_MONTHS_LIMIT = 6   # 수집 리뷰가 걸친 달 수가 이보다 적으면 "최근 N개월 리뷰만 있어요" 표시
_REVIEW_MONTHS_CACHE: dict | None = None


def load_review_months() -> dict[str, int]:
    """제품별 수집 리뷰가 걸친 달 수 (created_at 'YYYY.MM.DD'의 서로 다른 연-월 개수)"""
    global _REVIEW_MONTHS_CACHE
    if _REVIEW_MONTHS_CACHE is None:
        rows = _fetch_dicts(
            "SELECT goods_no, COUNT(DISTINCT SUBSTR(created_at, 1, 7)) AS months FROM reviews GROUP BY goods_no"
        )
        _REVIEW_MONTHS_CACHE = {r["goods_no"]: int(r["months"]) for r in rows}
    return _REVIEW_MONTHS_CACHE


def recent_review_note(goods_no: str) -> str:
    """
    출시 초기 리뷰 위주인 제품 표시 (모든 제품에 같은 규칙: 걸친 달 수 < 6)
    순위에서 빼지는 않고, 답변에서 제품 옆에 코드가 붙인다
    """
    months = load_review_months().get(goods_no)
    if months is not None and months < RECENT_MONTHS_LIMIT:
        return f"최근 {months}개월 리뷰만 있어요"
    return ""


ALL_USERS_KEY = "전체"  # 피부타입이 없을 때 쓰는 내부 대체값 (사용자 피부타입으로는 절대 쓰지 않음)


def calculate_weights(user_needs: list[str], skin_type: str, defaults: dict) -> dict:
    """
    피부타입 기본 가중치 + 사용자 니즈
    - 피부타입 없음("") → 전체 사용자 가중치 (리뷰 전체로 계산한 "전체" 행)
    - 복합건성·복합지성 등 가중치 행이 없는 피부타입 → 복합성으로 대체 (수집 표본이 적음)
    - "전체"는 SKIN_TYPE_MAP에 없어서 사용자 값으로 들어와도 복합성으로 처리됨 (내부 전용)
    """
    if not skin_type:
        skin_defaults = defaults.get(ALL_USERS_KEY) or defaults.get("복합성", {})
    elif skin_type in SKIN_TYPE_MAP:
        skin_defaults = defaults.get(normalize_skin_type(skin_type)) or defaults.get("복합성", {})
    else:
        skin_defaults = defaults.get("복합성", {})
    if not user_needs:
        return skin_defaults
    # 사용자가 직접 말한 니즈 0.85 : 피부타입 기본 가중치 0.15
    # (0.4:0.6일 때는 8개 속성에 고르게 분산된 기본 가중치 때문에
    #  모든 속성에서 상위권인 '올라운더' 제품이 니즈와 무관하게 1위를 독식)
    base     = {k: v * 0.15 for k, v in skin_defaults.items()}
    explicit = 0.85 / len(user_needs)
    for need in user_needs:
        col = NEEDS_TO_STAT.get(need)
        if col:
            base[col] = base.get(col, 0) + explicit
    total = sum(base.values())
    return {k: round(v / total, 4) for k, v in base.items()}

def rows_to_docs(rows: list[tuple], columns: list[str]) -> list[Document]:
    docs = []
    for row in rows:
        data    = dict(zip(columns, row))
        content = data.pop("content", "")
        docs.append(Document(page_content=content, metadata=data))
    return docs

def resolve_goods_no(product_name: str) -> str:
    results = resolve_goods_nos(product_name, limit=1)
    return results[0] if results else ""

def resolve_goods_nos(product_name: str, limit: int = 3) -> list[str]:
    """
    제품명 → goods_no 목록 반환 (최대 limit개)

    매칭 전략 (순서대로 시도):
    1. goods_no 형식(A + 14자리) → 그대로 반환
    2. 전체 문자열 ILIKE 매칭
    3. 핵심 키워드 분리 AND 매칭
       예) "풀리 선크림" → ILIKE '%풀리%' → "풀리 쌀 세라 수분 선크림" 매칭
    4. 첫 번째 키워드만으로 fallback
    """
    if product_name.startswith("A") and len(product_name) == 15:
        return [product_name]
    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                # 1차: 전체 문자열 매칭
                cur.execute(
                    "SELECT goods_no FROM products WHERE goods_name ILIKE %s LIMIT %s",
                    (f"%{product_name}%", limit)
                )
                rows = cur.fetchall()
                if rows:
                    return [row[0] for row in rows]

                # 2차: 핵심 키워드 분리 AND 매칭
                # 불용어 제거 후 브랜드명·특징어만 남겨서 매칭
                stopwords = {"선크림", "선세럼", "선크", "선", "수분", "크림", "세럼", "스틱", "해줘", "추천"}
                keywords = [
                    w for w in product_name.split()
                    if w not in stopwords and len(w) >= 2
                ]
                if not keywords:
                    return []

                # 각 키워드를 AND 조건으로 연결
                where_parts = " AND ".join(
                    "goods_name ILIKE %s" for _ in keywords
                )
                params = [f"%{kw}%" for kw in keywords] + [limit]
                cur.execute(
                    f"SELECT goods_no FROM products WHERE {where_parts} LIMIT %s",
                    params
                )
                rows = cur.fetchall()
                if rows:
                    return [row[0] for row in rows]

                # 3차: 첫 번째 키워드만으로 fallback
                cur.execute(
                    "SELECT goods_no FROM products WHERE goods_name ILIKE %s LIMIT %s",
                    (f"%{keywords[0]}%", limit)
                )
                return [row[0] for row in cur.fetchall()]
        finally:
            conn.close()
    except Exception:
        return []

ASPECT_POS_COLS = [
    "moisture_pos", "spreadability_pos", "mild_pos", "fresh_pos",
    "no_whitecast_pos", "no_pilling_pos", "non_oily_pos",
]
# 베이지안 평활화 강도: 언급 수가 이 값보다 적으면 긍정률이 평균 쪽으로 크게 당겨짐
SMOOTHING_K = 20
# 숫자(긍정률)를 보이고 판정할지의 문턱 하나 (11-30): 언급(칭찬 + 불만)이 이보다 적으면 숫자 · 판정 없음
#   전에는 "5건"이 세 뜻으로 섞여 있었음: 단어가 든 리뷰 ≥ 5 (즉석 판정) · 언급 ≥ 3 (비율) · 언급 ≥ 5 (비교 칸)
#   product_stats의 *_pos는 예전 규칙(언급 3건 이상)으로 저장돼 있음 — 화면 · 판정에서 이 문턱으로 다시 거름
MIN_MENTION = 5


def smoothed_rates(aspect: str, rows: list[dict] | None = None) -> dict[str, dict]:
    """
    보정 긍정률 (추천 점수와 비교 판정이 같이 쓰는 공용 함수)
      p = (긍정 + SMOOTHING_K × 전체 평균) ÷ (언급 + SMOOTHING_K)
      전체 평균 = 30개 제품의 긍정 합 ÷ 언급 합 (언급 수 가중)
    반환: {goods_no: {"p": 보정 긍정률, "raw": 원래 긍정률(없으면 None), "mention": 언급 수, "pos": 긍정 수}}
    """
    rows = rows if rows is not None else list(load_product_stats().values())
    col, mcol = f"{aspect}_pos", f"{aspect}_mention"
    vals = [(r[col], r.get(mcol) or 0) for r in rows if r.get(col) is not None]
    if not vals:
        return {}
    prior = sum(p * m for p, m in vals) / max(sum(m for _, m in vals), 1)
    out = {}
    for r in rows:
        p, m = r.get(col), r.get(mcol) or 0
        pos = round(p * m) if p is not None else 0
        sp = prior if p is None else (pos + prior * SMOOTHING_K) / (m + SMOOTHING_K)
        out[r["goods_no"]] = {"p": sp, "raw": p, "mention": m, "pos": pos, "prior": prior}
    return out


def _aspect_scores(rows: list[dict], weights: dict) -> dict[str, float]:
    """
    제품별 aspect 점수 = Σ weight × z(평활화된 긍정률)

    이전 방식(긍정률 × 언급수/리뷰수 × 가중치)의 문제:
      리뷰 하나에 속성을 많이 언급하는 제품(풀리: 리뷰당 4.75개, 중앙값 2.53개)이
      모든 속성 점수가 부풀려져 어떤 질문이든 1위가 됨
    현재 방식:
      - 언급 수는 '신뢰도'로만 사용 (베이지안 평활화) → 수다스러운 리뷰가 점수를 키우지 못함
      - 속성별 z-score → 모든 제품이 긍정률 ~1.0인 속성(산뜻함)이 순위를 지배하지 못함
    """
    import statistics
    smoothed: dict[str, dict[str, float]] = {}
    for col in ASPECT_POS_COLS:
        if weights.get(col, 0) <= 0:
            continue
        per = {g: v["p"] for g, v in smoothed_rates(col.replace("_pos", ""), rows).items()}
        if not per:
            continue
        mu = statistics.mean(per.values())
        sd = statistics.pstdev(per.values()) or 1.0
        smoothed[col] = {g: (v - mu) / sd for g, v in per.items()}

    return {
        r["goods_no"]: sum(weights[col] * z[r["goods_no"]] for col, z in smoothed.items())
        for r in rows
    }


TIE_GAP = 0.01   # 기준 점수 차이가 이보다 작을 때만 평점·리뷰 수로 순서를 정함


def trust_scores() -> dict[str, float]:
    """평점(정규화) 0.5 + log 리뷰 수(정규화) 0.5 — 질문과 무관한 고정값이라 동점 처리에만 씀"""
    import math
    metas = {g: v.get("metadata", {}) for g, v in load_review_summary().items()}
    ratings = [m["stat_rating"] for m in metas.values() if "stat_rating" in m]
    counts  = [m["stat_review_count"] for m in metas.values() if "stat_review_count" in m]
    if not ratings or not counts:
        return {}
    r_min, r_max = min(ratings), max(ratings)
    r_range = (r_max - r_min) or 1.0
    log_max = math.log(max(counts) + 1)
    return {
        g: ((m.get("stat_rating", r_min) - r_min) / r_range) * 0.5
           + (math.log(m.get("stat_review_count", 0) + 1) / log_max) * 0.5
        for g, m in metas.items()
    }


def rank_products(
    user_needs: list[str],
    extra_z: dict[str, dict[str, float]] | None = None,
) -> list[tuple[str, float]]:
    """
    30개 제품 전체 순위 [(goods_no, 기준 점수)] — 추천의 유일한 순위 경로 (2단계)

    - 가중치: 원하는 기준 0.85 + 기본 가중치 0.15 (calculate_weights)
      기본 가중치는 "전체" 사용자 행을 쓴다 → 순위는 피부타입과 무관 (고정 규칙: 순위는 전체 사용자 기준)
      원하는 기준이 없으면 "전체" 기본 가중치만 = 기준 전체 점수 (추천 — 11-28에 뺌, 기준은 7개)
    - 값: 보정 긍정률의 기준별 z (_aspect_scores)
    - extra_z: 7개 밖 기준을 즉석 판별한 z ({기준: {goods_no: z}}, 10단계). 원하는 기준과 같은 비중으로 더함
    - 정렬: 기준 점수 내림차순. 차이가 TIE_GAP 미만일 때만 평점·리뷰 수(trust)로
    빼는 것 (근거 없는 보정): 주 사용 피부타입 +0.05, 피부톤 리뷰 수 0.4 블렌딩, 이미 추천한 제품 ×0.5
    """
    import functools
    rows = list(load_product_stats().values())
    if not rows:
        return []
    extra_z = extra_z or {}
    n_explicit = len(user_needs) + len(extra_z)
    if n_explicit:
        # 원하는 기준(7개 안 + 7개 밖)을 같은 비중으로 0.85, 전체 기본 가중치 0.15
        base = calculate_weights([], "", load_skin_type_weights())
        weights = {k: v * 0.15 for k, v in base.items()}
        each = 0.85 / n_explicit
        for need in user_needs:
            col = NEEDS_TO_STAT.get(need)
            if col:
                weights[col] = weights.get(col, 0) + each
        total = sum(weights.values()) + each * len(extra_z)
        weights = {k: v / total for k, v in weights.items()}
        extra_w = each / total
    else:
        weights = calculate_weights([], "", load_skin_type_weights())
        extra_w = 0.0
    score = _aspect_scores(rows, weights)
    for z in extra_z.values():
        for g in score:
            score[g] += extra_w * z.get(g, 0.0)
    trust = trust_scores()

    def cmp(a, b):
        if abs(score[a] - score[b]) >= TIE_GAP:
            return -1 if score[a] > score[b] else 1
        ta, tb = trust.get(a, 0), trust.get(b, 0)
        return -1 if ta > tb else (1 if ta < tb else 0)

    order = sorted(score, key=functools.cmp_to_key(cmp))
    return [(g, round(score[g], 4)) for g in order]


def search_by_product_stats(
    user_needs: list[str],
    skin_type: str = "",
    skin_tone_code: str = "",
    top_k: int = PRODUCT_K,
    already_recommended: list[str] | None = None,
) -> list[str]:
    """
    상위 제품 goods_no (eval 호환용 얇은 층 — 순위는 rank_products 하나로)
    skin_type · skin_tone_code는 순위에 쓰지 않음 (근거 리뷰 고르기에만 씀)
    already_recommended: 주어지면 그 제품을 빼고 다음 top_k개 ("다른 거 추천해줘")
    """
    exclude = set(already_recommended or [])
    return [g for g, _ in rank_products(user_needs) if g not in exclude][:top_k]


REVIEW_COLS = """r.id, r.goods_no, p.goods_name, r.content, r.score,
                 r.is_repurchase, r.skin_type, r.skin_tone, r.created_at"""


def fetch_reviews(
    goods_no: str,
    skin_type_code: str = "",
    skin_tone_code: str = "",
    aspect: str | None = None,
    sentiment: str | None = None,
    query_vec: str | None = None,
    k: int = 3,
    exclude_ids: tuple = (),
    max_score: int | None = None,
) -> list[Document]:
    """
    한 제품의 리뷰 k개 (조건이 맞는 것만, 넓히기는 호출하는 쪽에서)
    - skin_type_code / skin_tone_code: 그 사용자 리뷰만
    - aspect + sentiment: 그 기준을 positive/negative로 언급한 리뷰만
    - query_vec: 있으면 질문과 비슷한 순, 없으면 최신순
    - max_score: 평점 이하만 (예: 3 → 아쉬운 리뷰)
    """
    where, params = ["r.goods_no = %s"], [goods_no]
    if skin_type_code:
        where.append("r.skin_type = %s"); params.append(skin_type_code)
    if skin_tone_code:
        where.append("r.skin_tone = %s"); params.append(skin_tone_code)
    if aspect:
        if aspect not in _VALID_ASPECTS:
            raise ValueError(f"허용되지 않는 aspect 컬럼: {aspect!r}")
        if sentiment not in ("positive", "negative"):
            raise ValueError(f"허용되지 않는 sentiment: {sentiment!r}")
        where.append(f"r.{aspect} = %s"); params.append(sentiment)
    if exclude_ids:
        where.append("NOT (r.id = ANY(%s))"); params.append(list(exclude_ids))
    if max_score is not None:
        where.append("r.score <= %s"); params.append(max_score)
    order = "r.embedding <-> %s::vector" if query_vec else "r.created_at DESC"
    if query_vec:
        params.append(query_vec)
    params.append(k)
    sql = f"""SELECT {REVIEW_COLS}{(', r.' + aspect + ' AS aspect_label') if aspect else ''}
              FROM reviews r JOIN products p ON r.goods_no = p.goods_no
              WHERE {' AND '.join(where)} ORDER BY {order} LIMIT %s"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return rows_to_docs(cur.fetchall(), cols)
    finally:
        conn.close()


def count_reviews(goods_no: str, skin_type_code: str = "", skin_tone_code: str = "",
                  aspect: str | None = None) -> dict:
    """한 제품의 리뷰 수 (조건별). aspect가 있으면 {"total", "positive", "negative"}"""
    where, params = ["goods_no = %s"], [goods_no]
    if skin_type_code:
        where.append("skin_type = %s"); params.append(skin_type_code)
    if skin_tone_code:
        where.append("skin_tone = %s"); params.append(skin_tone_code)
    sel = "COUNT(*)"
    if aspect:
        if aspect not in _VALID_ASPECTS:
            raise ValueError(f"허용되지 않는 aspect 컬럼: {aspect!r}")
        sel += f", SUM(CASE WHEN {aspect}='positive' THEN 1 ELSE 0 END), SUM(CASE WHEN {aspect}='negative' THEN 1 ELSE 0 END)"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {sel} FROM reviews WHERE {' AND '.join(where)}", params)
            row = cur.fetchone()
    finally:
        conn.close()
    out = {"total": int(row[0] or 0)}
    if aspect:
        out.update(positive=int(row[1] or 0), negative=int(row[2] or 0))
    return out


_TENDENCY_CACHE: dict | None = None


def skin_type_tendency() -> dict[str, list[dict]]:
    """
    피부타입마다 "다른 피부타입보다 특히 더 자주 말하는 기준" (데이터에서 계산, 손으로 적지 않음)
      그 피부타입 리뷰의 긍정 언급 중 기준별 비중 p1 vs 나머지 피부타입의 비중 p2
      z = (p1 − p2) ÷ sqrt(p(1−p)(1/n1 + 1/n2))  (p = 합친 비중, n = 긍정 언급 수)
    반환: {피부타입: [{aspect, share, share_others, z}] (z 큰 순)}
    순위는 바꾸지 않고 안내 줄 · 버튼 순서에만 쓴다 (차이가 작아 '맞춤 추천'이라고 하지 않음)
    """
    import math
    global _TENDENCY_CACHE
    if _TENDENCY_CACHE is None:
        aspects = list(_VALID_ASPECTS)
        sql = "SELECT skin_type, " + ", ".join(
            f"SUM(CASE WHEN {a}='positive' THEN 1 ELSE 0 END) AS {a}" for a in aspects
        ) + " FROM reviews WHERE skin_type = ANY(%s) GROUP BY skin_type"
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (list(SKIN_TYPE_NAME_5),))
                rows = {r[0]: dict(zip(aspects, map(int, r[1:]))) for r in cur.fetchall()}
        finally:
            conn.close()
        out = {}
        for code, counts in rows.items():
            n1 = sum(counts.values())
            others = {a: sum(rows[c][a] for c in rows if c != code) for a in aspects}
            n2 = sum(others.values())
            items = []
            for a in aspects:
                p1, p2 = counts[a] / n1, others[a] / n2
                p = (counts[a] + others[a]) / (n1 + n2)
                se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) or 1
                items.append({"aspect": a, "share": round(p1, 4), "share_others": round(p2, 4), "z": round((p1 - p2) / se, 2)})
            items.sort(key=lambda x: -x["z"])
            out[SKIN_TYPE_NAME_5[code]] = items
        _TENDENCY_CACHE = out
    return _TENDENCY_CACHE


SKIN_TYPE_NAME_5 = {"A01": "지성", "A02": "건성", "A03": "복합성", "A04": "민감성", "A05": "중성"}


def vec_str(query: str) -> str:
    return "[" + ",".join(map(str, get_query_embedding(query))) + "]"


SKIN_TYPE_NAME = {"A01": "지성", "A02": "건성", "A03": "복합성", "A04": "민감성", "A05": "중성", "A06": "복합건성", "A07": "복합지성"}
SKIN_TONE_NAME = {"B01": "쿨톤", "B02": "웜톤", "B03": "뉴트럴", "B04": "봄웜", "B05": "여름쿨", "B06": "가을웜"}


def search_balanced_by_products(
    query: str,
    goods_nos: list[str],
    skin_type_code: str = "",
    skin_tone_code: str = "",
    sample_k: int = SAMPLE_K,
) -> list[Document]:
    """
    2단계: 선정된 제품별 균등 샘플링
    skin_type + skin_tone 필터 + 유사도 정렬로 sample_k개씩 추출
    결과 없으면 skin_tone 제거 → skin_type만 → 전체 순으로 fallback
    """
    if not goods_nos:
        return []
    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"

    def _fetch(cur, gno, st, tone):
        if st and tone:
            cur.execute("""
                SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                       r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                WHERE r.goods_no = %s AND r.skin_type = %s AND r.skin_tone = %s
                ORDER BY r.embedding <-> %s::vector LIMIT %s
            """, (gno, st, tone, query_vec_str, sample_k))
        elif tone:
            cur.execute("""
                SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                       r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                WHERE r.goods_no = %s AND r.skin_tone = %s
                ORDER BY r.embedding <-> %s::vector LIMIT %s
            """, (gno, tone, query_vec_str, sample_k))
        elif st:
            cur.execute("""
                SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                       r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                WHERE r.goods_no = %s AND r.skin_type = %s
                ORDER BY r.embedding <-> %s::vector LIMIT %s
            """, (gno, st, query_vec_str, sample_k))
        else:
            cur.execute("""
                SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                       r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                WHERE r.goods_no = %s
                ORDER BY r.embedding <-> %s::vector LIMIT %s
            """, (gno, query_vec_str, sample_k))
        return cur.fetchall()

    all_docs = []
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            for goods_no in goods_nos:
                rows = _fetch(cur, goods_no, skin_type_code, skin_tone_code)
                cols = [d[0] for d in cur.description]
                # fallback 1: skin_tone 제거
                if not rows and skin_tone_code:
                    rows = _fetch(cur, goods_no, skin_type_code, "")
                    cols = [d[0] for d in cur.description]
                # fallback 2: 전체 필터 제거
                if not rows and (skin_type_code or skin_tone_code):
                    rows = _fetch(cur, goods_no, "", "")
                    cols = [d[0] for d in cur.description]
                all_docs.extend(rows_to_docs(rows, cols))
    finally:
        conn.close()
    return all_docs

def search_by_goods_no(query: str, goods_no: str, skin_type_code: str = "", k: int = RETRIEVE_K) -> list[Document]:
    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if skin_type_code:
                cur.execute("""
                    SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.goods_no = %s AND r.skin_type = %s
                    ORDER BY r.embedding <-> %s::vector LIMIT %s
                """, (goods_no, skin_type_code, query_vec_str, k))
            else:
                cur.execute("""
                    SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.goods_no = %s
                    ORDER BY r.embedding <-> %s::vector LIMIT %s
                """, (goods_no, query_vec_str, k))
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            if not rows and skin_type_code:
                cur.execute("""
                    SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.goods_no = %s
                    ORDER BY r.embedding <-> %s::vector LIMIT %s
                """, (goods_no, query_vec_str, k))
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            return rows_to_docs(rows, cols)
    finally:
        conn.close()

def search_by_skin_type(query: str, skin_type_code: str, k: int = RETRIEVE_K) -> list[Document]:
    if not skin_type_code:
        return []
    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                       r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                WHERE r.skin_type = %s
                ORDER BY r.embedding <-> %s::vector LIMIT %s
            """, (skin_type_code, query_vec_str, k))
            cols = [d[0] for d in cur.description]
            return rows_to_docs(cur.fetchall(), cols)
    finally:
        conn.close()

def search_by_negative(query: str, goods_no: str = "", k: int = RETRIEVE_K) -> list[Document]:
    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if goods_no:
                cur.execute("""
                    SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.goods_no = %s AND r.score <= 3 AND r.is_repurchase = FALSE
                    ORDER BY r.embedding <-> %s::vector LIMIT %s
                """, (goods_no, query_vec_str, k))
            else:
                cur.execute("""
                    SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.score <= 3 AND r.is_repurchase = FALSE
                    ORDER BY r.embedding <-> %s::vector LIMIT %s
                """, (query_vec_str, k))
            cols = [d[0] for d in cur.description]
            return rows_to_docs(cur.fetchall(), cols)
    finally:
        conn.close()

def search_by_skin_tone(
    query: str,
    skin_tone_code: str,
    skin_type_code: str = "",
    k: int = RETRIEVE_K,
    per_product: int = SAMPLE_K,
) -> list[Document]:
    """
    피부톤 기반 제품별 균등 샘플링

    피부타입 없고 피부톤만 있는 경우 전용:
    - 해당 피부톤 유저 리뷰를 제품별로 per_product개씩 수집
    - 결과를 제품별로 묶어서 균등하게 반환 (특정 제품 편중 방지)
    - skin_type_code 있으면 추가 필터 적용
    - 결과 없으면 피부톤 필터만 → 전체 fallback
    """
    if not skin_tone_code:
        return []

    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"

    # 피부톤 유저가 리뷰한 제품 목록 먼저 추출
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            # 해당 피부톤 리뷰가 있는 제품들 추출 (리뷰 많은 순)
            if skin_type_code:
                cur.execute("""
                    SELECT goods_no, COUNT(*) as cnt
                    FROM reviews
                    WHERE skin_tone = %s AND skin_type = %s
                    GROUP BY goods_no
                    ORDER BY cnt DESC
                    LIMIT %s
                """, (skin_tone_code, skin_type_code, PRODUCT_K * 2))
            else:
                cur.execute("""
                    SELECT goods_no, COUNT(*) as cnt
                    FROM reviews
                    WHERE skin_tone = %s
                    GROUP BY goods_no
                    ORDER BY cnt DESC
                    LIMIT %s
                """, (skin_tone_code, PRODUCT_K * 2))
            tone_goods = [row[0] for row in cur.fetchall()]

        # 해당 피부톤 리뷰가 없으면 전체 fallback
        if not tone_goods:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    ORDER BY r.embedding <-> %s::vector LIMIT %s
                """, (query_vec_str, k))
                cols = [d[0] for d in cur.description]
                return rows_to_docs(cur.fetchall(), cols)

        # 제품별 균등 샘플링
        all_docs = []
        with conn.cursor() as cur:
            for goods_no in tone_goods:
                if skin_type_code:
                    cur.execute("""
                        SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                               r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                        FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                        WHERE r.goods_no = %s AND r.skin_tone = %s AND r.skin_type = %s
                        ORDER BY r.embedding <-> %s::vector LIMIT %s
                    """, (goods_no, skin_tone_code, skin_type_code, query_vec_str, per_product))
                else:
                    cur.execute("""
                        SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                               r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                        FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                        WHERE r.goods_no = %s AND r.skin_tone = %s
                        ORDER BY r.embedding <-> %s::vector LIMIT %s
                    """, (goods_no, skin_tone_code, query_vec_str, per_product))
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                # 해당 제품에 피부톤 리뷰 없으면 전체 리뷰로 fallback
                if not rows:
                    cur.execute("""
                        SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                               r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                        FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                        WHERE r.goods_no = %s
                        ORDER BY r.embedding <-> %s::vector LIMIT %s
                    """, (goods_no, query_vec_str, per_product))
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                all_docs.extend(rows_to_docs(rows, cols))

        return all_docs
    finally:
        conn.close()

def general_search(query: str, k: int = RETRIEVE_K) -> list[Document]:
    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                       r.is_repurchase, r.skin_type, r.skin_tone, r.created_at
                FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                ORDER BY r.embedding <-> %s::vector LIMIT %s
            """, (query_vec_str, k))
            cols = [d[0] for d in cur.description]
            return rows_to_docs(cur.fetchall(), cols)
    finally:
        conn.close()

def search_by_aspect(
    query: str,
    goods_no: str,
    aspect: str,
    skin_type_code: str = "",
    sentiment: str = "positive",
    k: int = 5,
) -> list[Document]:
    if aspect not in _VALID_ASPECTS:
        raise ValueError(f"허용되지 않는 aspect 컬럼: {aspect!r}")
    if sentiment not in _VALID_SENTIMENTS:
        raise ValueError(f"허용되지 않는 sentiment: {sentiment!r}")

    query_vec     = get_query_embedding(query)
    query_vec_str = "[" + ",".join(map(str, query_vec)) + "]"

    def _execute(cur, with_skin: bool) -> list:
        skin_clause = "AND r.skin_type = %s" if with_skin else ""
        if sentiment == "both":
            cur.execute(
                f"""SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at,
                           r.{aspect} AS aspect_label
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.goods_no = %s {skin_clause}
                      AND r.{aspect} = ANY(%s)
                    ORDER BY r.embedding <-> %s::vector LIMIT %s""",
                ([goods_no, skin_type_code, ["positive","negative"], query_vec_str, k]
                 if with_skin else
                 [goods_no, ["positive","negative"], query_vec_str, k])
            )
        else:
            cur.execute(
                f"""SELECT r.id, r.goods_no, p.goods_name, r.content, r.score,
                           r.is_repurchase, r.skin_type, r.skin_tone, r.created_at,
                           r.{aspect} AS aspect_label
                    FROM reviews r JOIN products p ON r.goods_no = p.goods_no
                    WHERE r.goods_no = %s {skin_clause}
                      AND r.{aspect} = %s
                    ORDER BY r.embedding <-> %s::vector LIMIT %s""",
                ([goods_no, skin_type_code, sentiment, query_vec_str, k]
                 if with_skin else
                 [goods_no, sentiment, query_vec_str, k])
            )
        return cur.fetchall()

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            rows = _execute(cur, with_skin=bool(skin_type_code))
            if not rows and skin_type_code:
                rows = _execute(cur, with_skin=False)
            cols = [d[0] for d in cur.description]
            return rows_to_docs(rows, cols)
    finally:
        conn.close()