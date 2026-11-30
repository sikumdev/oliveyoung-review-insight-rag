"""
graph/tier3.py
3층: 검색 요약 (11-30 사용자 결정) — 미리 적어 둔 기준(1층 미리 집계 7개 · 2층 즉석 판별 5개)이 아닌 것도
근거 리뷰를 보여 주며 요약한다. 숫자(비율 · 건수 판정)는 내지 않는다. 숫자는 셀 수 있는 1 · 2층만.

  층 나누기 (layer_of)
    1층: 기준 7개 (intake needs)            2층: 사전 ②의 판별 가능 범주 (흡수 · 향 · 톤업 · 지속력 · 눈시림)
    안내: 사전 ②의 판별 불가 범주 (가격 · 자외선 차단 성분 · 워터프루프 · 차단 지수 · 배송·구매 · 성분)
    3층: 그 밖 전부 → LLM 한 번(plan)이 "써 보고 느끼는 것"인지 다시 판단 (근거 단어를 남김)
         배송 · 가격 · 이벤트 · 성분표 · SPF · 자차 종류면 안내로
  리뷰 찾기 (find_candidates)
    plan이 정한 단어(주제 · 좋다는 쪽 · 아쉽다는 쪽)로 그 제품 리뷰를 단어 검색 + 뜻 검색(임베딩, 좋다/아쉽다 쪽 따로)
    우연 일치: 제품 이름 낱말 · plan.exclude 낱말을 지운 뒤 단어를 찾음 (rag/instant EXCLUDE_WORDS와 같은 방식)
  거르기 (filter_relevant): LLM 한 번이 리뷰마다 칭찬 · 불만 · 중립 · 무관 → 무관은 버림. 칭찬 · 불만 수는 화면에 세어 보이지 않음
  관련 리뷰 MIN_RELATED(3)건 미만: 요약하지 않음 — "리뷰에서 거의 이야기되지 않아요" + 그 리뷰만
  화면: evidence row(kind "search") — 칭찬 · 불만 1~2개씩 보이고 나머지 더 보기. AI 요약 입력 = 이 리뷰 (4db605f 원칙)
  기록 (log_request): 들어온 기준 · 정한 단어 · 관련 리뷰 수를 logs/tier3_requests.jsonl에 한 줄씩. 2층으로 올리는 건 사람이 함

  LLM · 임베딩을 부르는 곳은 plan · filter_relevant · _semantic 세 함수뿐 (단위 시험에서 바꿔 끼움)
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

MIN_RELATED = 3      # 관련 리뷰가 이보다 적으면 요약하지 않음
WORD_K = 40          # 단어 검색 후보 최대 (최신순)
SEM_K = 10           # 뜻 검색 후보 (좋다 쪽 · 아쉽다 쪽 각각)
MAX_FILTER = 60      # 거르기에 넣는 후보 최대
VISIBLE_PER_SIDE = 2
SHOW_MAX = 12        # 화면 · AI 입력 합 (보이는 것 + 더 보기) — 기준 물음 요약의 12개와 같음
LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "tier3_requests.jsonl")


class Tier3Plan(BaseModel):
    usable: bool = Field(description="써 보고 느끼는 것(바르는 느낌 · 효과 · 피부 반응 · 냄새 · 용기 쓰기)이면 true. "
                                     "배송 · 가격 · 이벤트 · 성분표 · SPF · 자외선 차단 성분(자차 종류)처럼 제품 정보 · 구매 정보면 false")
    basis: str = Field(description="판단 근거가 된 사용자 말의 단어 그대로 (예: '커버', '배송')")
    topic: str = Field(description="주제 이름 짧게 (예: '커버력', '다크닝', '각질 부각', '용기 사용감')")
    words: list[str] = Field(default_factory=list, description="리뷰에서 그 주제를 찾을 단어: 2~4글자 어간 3~8개 (예: '커버', '가려', '잡티')")
    pos_words: list[str] = Field(default_factory=list, description="좋다는 쪽 표현 어간 (예: '잘가려', '커버력좋')")
    neg_words: list[str] = Field(default_factory=list, description="아쉽다는 쪽 표현 어간 (예: '안가려', '커버안')")
    exclude: list[str] = Field(default_factory=list, description="찾을 단어를 품지만 다른 뜻인 낱말 (예: 주제 '향'에 대한 '영향')")
    pos_query: str = Field(default="", description="뜻 검색용 좋다는 쪽 리뷰 문장 하나 (예: '잡티가 잘 가려져요')")
    neg_query: str = Field(default="", description="뜻 검색용 아쉽다는 쪽 리뷰 문장 하나 (예: '커버는 거의 안 돼요')")


class _Rel(BaseModel):
    i: int
    s: Literal["칭찬", "불만", "중립", "무관"]


class Relevance(BaseModel):
    items: list[_Rel]


PLAN_SYSTEM = """선크림 리뷰 챗봇입니다. 사용자가 한 제품에 대해 아래 기준을 물었습니다. 리뷰로 답할 수 있는지 판단하고, 리뷰를 찾을 단어를 정하세요.
- 리뷰로 답할 수 있는 것: 써 보고 느끼는 것 (바르는 느낌 · 효과 · 피부 반응 · 냄새 · 용기 쓰기)
- 리뷰로 답하지 않는 것 (usable=false): 배송 · 가격 · 이벤트 · 성분표 · SPF · 자외선 차단 성분(무기자차 · 유기자차)
- basis는 사용자 말에 있는 단어 그대로
- 단어는 검색용 어간 (2~4글자). 너무 흔한 단어('좋', '선크림', '피부')는 빼세요"""

FILTER_SYSTEM = """선크림 리뷰마다 주제 '{topic}'에 대해 이 제품을 써 본 사람이 실제로 말했는지 판단하세요.
- 칭찬: 그 주제에서 이 제품이 좋다고 함 / 불만: 그 주제에서 이 제품이 아쉽다고 함 / 중립: 그 주제를 말했지만 좋다 · 아쉽다가 없음
- 무관: 그 주제 얘기가 아님 · 단어만 우연히 겹침 · 다른 제품 이야기 · 쓰기 전 피부 소개
모든 리뷰 번호에 하나씩."""


# ── 층 나누기 (LLM 없음) ──────────────────────────────────────────────────────

def layer_of(raw: str) -> tuple[str, str]:
    """기타 기준 표현 하나 → (층, 범주). 층: "2층" | "안내" | "3층". (1층은 intake needs로 이미 빠져 있음)"""
    from graph.needs_lexicon import other_category, OTHER_BY_KEY
    cat = other_category(raw)
    if cat:
        return ("2층" if OTHER_BY_KEY[cat].judgeable else "안내"), cat
    return "3층", ""


# ── LLM · 임베딩 (단위 시험에서 바꿔 끼우는 세 함수) ─────────────────────────────

def plan(raw: str, question: str, product: str) -> Tier3Plan:
    from graph.llm import get_llm
    return get_llm().with_structured_output(Tier3Plan).invoke([
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "human", "content": f"제품: {product}\n질문: {question}\n기준(사용자 표현): {raw}"}])


def filter_relevant(topic: str, texts: list[str]) -> list[str]:
    """리뷰마다 '칭찬' | '불만' | '중립' | '무관'"""
    from graph.llm import get_judge_llm
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
    r: Relevance = get_judge_llm().with_structured_output(Relevance).invoke([
        {"role": "system", "content": FILTER_SYSTEM.format(topic=topic)},
        {"role": "human", "content": body}])
    got = {x.i: x.s for x in r.items}
    return [got.get(i, "무관") for i in range(len(texts))]


def _semantic(goods_no: str, query: str, k: int, exclude: tuple) -> list[dict]:
    from rag.retriever import fetch_reviews, vec_str
    if not query:
        return []
    return [{"id": str(d.metadata["id"]), "content": d.page_content, "score": d.metadata.get("score"),
             "skin_type": d.metadata.get("skin_type"), "skin_tone": d.metadata.get("skin_tone"),
             "created_at": d.metadata.get("created_at")}
            for d in fetch_reviews(goods_no, query_vec=vec_str(query), k=k, exclude_ids=exclude)]


# ── 리뷰 찾기 (DB) ─────────────────────────────────────────────────────────────

def _clean_words(ws) -> list[str]:
    from graph.needs import compact
    out = []
    for w in ws or []:
        c = compact(w)
        if len(c) >= 2 and c not in out:     # 한 글자 단어는 우연 일치가 너무 많아 뺌
            out.append(c)
    return out


def _word_rows(goods_no: str, words: list[str]) -> list[dict]:
    from graph.evidence import _q
    if not words:
        return []
    return _q("SELECT r.id::text AS id, r.content, r.score, r.skin_type, r.skin_tone, r.created_at FROM reviews r "
              "WHERE r.goods_no = %s AND regexp_replace(r.content, '[[:space:][:punct:]]', '', 'g') ILIKE ANY(%s) "
              f"ORDER BY r.created_at DESC LIMIT {WORD_K * 3}", (goods_no, [f"%{w}%" for w in words]))


def masked(text: str, drop: list[str]) -> str:
    """우연 일치 낱말(제품 이름 낱말 · plan.exclude)을 지운 compact 글"""
    from graph.needs import compact
    c = compact(text)
    for d in sorted(drop, key=len, reverse=True):
        if d:
            c = c.replace(d, " ")
    return c


def find_candidates(goods_no: str, product_name: str, p: Tier3Plan) -> dict:
    """→ {"rows": [리뷰 dict + via], "words": [...], "drop": [...]} (단어 검색 + 뜻 검색, 좋다 · 아쉽다 쪽 따로)"""
    from graph.needs import compact
    words = _clean_words(list(p.words) + list(p.pos_words) + list(p.neg_words))
    drop = _clean_words(p.exclude) + [w for w in (compact(x) for x in re.split(r"\s+", product_name or "")) if len(w) >= 2]
    rows, seen = [], set()
    for r in _word_rows(goods_no, words):
        if any(w in masked(r["content"], drop) for w in words) and r["id"] not in seen:
            seen.add(r["id"]); rows.append({**r, "via": "단어"})
        if len(rows) >= WORD_K:
            break
    for side, q in (("좋다", p.pos_query), ("아쉽다", p.neg_query)):
        for r in _semantic(goods_no, q, SEM_K, tuple(seen)):
            if r["id"] not in seen:
                seen.add(r["id"]); rows.append({**r, "via": f"뜻({side})"})
    return {"rows": rows[:MAX_FILTER], "words": words, "drop": drop}


# ── 한 기준 처리 ───────────────────────────────────────────────────────────────

def run(raw: str, question: str, goods_no: str, product_name: str) -> dict:
    """
    3층 기준 하나 → {"raw", "layer": "3층"|"안내", "plan", "related": [리뷰 dict + label], "rare", "candidates", "via"}
    layer "안내"면 리뷰를 찾지 않음 (plan이 usable=false)
    """
    p = plan(raw, question, product_name)
    out = {"raw": raw, "plan": p.model_dump(), "layer": "3층" if p.usable else "안내",
           "related": [], "rare": True, "candidates": 0}
    if not p.usable:
        log_request(out, goods_no)
        return out
    from graph.evidence import best_quote
    cand = find_candidates(goods_no, product_name, p)
    out["candidates"] = len(cand["rows"])
    labels = filter_relevant(p.topic or raw, [r["content"] for r in cand["rows"]]) if cand["rows"] else []
    rel = []
    for r, s in zip(cand["rows"], labels):
        if s == "무관":
            continue
        rel.append({**r, "label": s, "quote": best_quote(r["content"], tuple(cand["words"]))})
    out["related"] = rel
    out["rare"] = len(rel) < MIN_RELATED
    out["words"] = cand["words"]
    log_request(out, goods_no)
    return out


def evidence_row(res: dict) -> dict:
    """graph/evidence 모양의 row (kind "search"). 칭찬 · 불만 1~2개씩 보이고 나머지 더 보기 (합 SHOW_MAX)
    관련 리뷰가 MIN_RELATED 미만이면 그 리뷰 전부 보임 (rare)"""
    from graph.evidence import _ev, _rank
    sent = {"칭찬": "positive", "불만": "negative", "중립": None}
    rel = _rank(list(res["related"]))
    evs = [(_ev(r, res["raw"], sent[r["label"]], r["quote"], r.get("via", "")), r["label"]) for r in rel]
    row = {"key": res["raw"], "label": res["plan"].get("topic") or res["raw"], "kind": "search", "rare": res["rare"],
           "visible": [], "more": []}
    if res["rare"]:
        row["visible"] = [e for e, _ in evs]
        return row
    evs = evs[:SHOW_MAX]
    for side in ("칭찬", "불만"):
        row["visible"] += [e for e, lab in evs if lab == side][:VISIBLE_PER_SIDE]
    ids = {e["id"] for e in row["visible"]}
    row["more"] = [e for e, _ in evs if e["id"] not in ids]
    return row


def notice(res: dict) -> str:
    """답 맨 위 안내 (숫자 없음 — 관련 리뷰 수만)"""
    topic = res["plan"].get("topic") or res["raw"]
    if res["layer"] == "안내":
        return f"'{res['raw']}'{_eun(res['raw'])} 제품 정보라 리뷰로는 판단할 수 없어요."
    if res["rare"]:
        return f"{topic}{_eun(topic)} 리뷰에서 거의 이야기되지 않아요. 관련 리뷰 {len(res['related'])}건만 보여 드려요."
    n, shown = len(res["related"]), min(len(res["related"]), SHOW_MAX)
    if n > shown:   # 화면 · AI 입력은 SHOW_MAX건 (4db605f 원칙: AI 입력 = 화면 리뷰)
        return f"{topic}{_eun(topic)} 집계하지 않은 기준이라, 관련 리뷰 {n}건 중 {shown}건으로 요약했어요."
    return f"{topic}{_eun(topic)} 집계하지 않은 기준이라, 관련 리뷰 {n}건으로 요약했어요."


def _eun(w: str) -> str:
    from graph.josa import josa
    return josa(w, "은/는")[len(w):]


def log_request(res: dict, goods_no: str):
    """3층으로 들어온 기준 한 줄 (사람이 보고 2층으로 올릴지 정함 — 자동 승격 없음)"""
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "goods_no": goods_no, "raw": res["raw"],
                                "layer": res["layer"], "basis": res["plan"].get("basis"), "topic": res["plan"].get("topic"),
                                "words": res.get("words") or res["plan"].get("words"),
                                "candidates": res.get("candidates", 0), "related": len(res.get("related", []))},
                               ensure_ascii=False) + "\n")
    except OSError:
        pass
