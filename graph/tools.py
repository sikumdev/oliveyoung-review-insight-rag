"""
graph/tools.py
추천 · 비교 · 제품 평가 요약 — GraphState에 의존하지 않는 "도구" 함수

워크플로(그래프 노드)와 에이전트(7단계)가 같은 함수를 부른다.
모두 같은 모양을 돌려준다:
    {
      "status":   "ok" | "insufficient" | ...,
      "data":     구조화된 결과 (순위 · 판정 · 숫자 — 화면 카드와 검사에 씀),
      "markdown": 코드가 조립한 답변 블록 (Studio · eval용),
      "notices":  [답변 맨 위에 붙일 안내 문구],
    }

1단계: 구조만 분리 (동작은 그대로). 내용은 2~4단계에서 고친다.
"""

from langchain_core.messages import HumanMessage


def _pseudo_state(question: str, **kw) -> dict:
    """기존 내부 함수(state dict를 받는)를 그대로 쓰기 위한 임시 state"""
    st = {"messages": [HumanMessage(content=question)], "rewritten_question": question}
    st.update({k: v for k, v in kw.items() if v is not None})
    return st


def _finish(st: dict, docs_key: str = "retrieved_docs") -> dict:
    from graph.nodes import compose_answer, review_insight_node, _answer_notices
    if st.get("query_type") != "비교":
        st.update(review_insight_node(st))
    body, recommended = compose_answer(st)
    return {
        "status": "ok",
        "data": {
            "docs": st.get(docs_key, []),
            "recommended_names": recommended,
            "compare": st.get("structured_compare_result", {}),
            "product_summaries": st.get("product_summaries", []),
            "compare_axes": st.get("compare_axes", []),
        },
        "markdown": body,
        "notices": _answer_notices(st),
    }


# ── 공용 표시 헬퍼 ───────────────────────────────────────────────────────────

import re as _re

MEDALS = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"]
FEW_MENTIONS = 10   # 원하는 기준 언급이 이보다 적으면 "언급 적음"


def display_name(name: str) -> str:
    """'[기획] 풀리 쌀 세라 수분 선크림 50ml 더블기획' → '풀리 쌀 세라 수분 선크림'"""
    n = _re.sub(r"\[.*?\]|\(.*?\)", " ", name or "")
    n = _re.split(r"\s\d+(\+\d+)?\s*(ml|mL|g|G)(?![가-힣a-zA-Z])", n)[0]
    n = _re.split(r"\s(SPF|spf)\d", n)[0]
    n = _re.sub(r"\d+(\+\d+)?\s*(ml|mL|g)\S*", " ", n)
    n = _re.sub(r"(\s(듀오|더블|단품))?\s*기획$", "", " ".join(n.split()))
    return " ".join(n.split())


def product_meta(goods_no: str) -> dict:
    from rag.retriever import load_review_summary, recent_review_note
    item = load_review_summary().get(goods_no, {})
    meta = item.get("metadata", {})
    return {
        "goods_no": goods_no,
        "name": display_name(item.get("goods_name", goods_no)),
        "full_name": item.get("goods_name", goods_no),
        "rating": meta.get("stat_rating"),
        "review_count": meta.get("stat_review_count"),
        "recent_note": recent_review_note(goods_no),
    }


def metric(goods_no: str, need: str) -> dict:
    """제품 × 기준의 원래 숫자 (전체 사용자 기준): 긍정률 · 언급 수"""
    from rag.retriever import load_product_stats
    from graph.needs_lexicon import NEEDS_BY_KEY
    n = NEEDS_BY_KEY[need]
    s = load_product_stats().get(goods_no, {})
    mention = s.get(f"{n.stat}_mention", 0) or 0
    pos = s.get(f"{n.stat}_pos")
    return {"need": need, "label": n.label, "pos": pos, "mention": mention, "few": mention < FEW_MENTIONS}


def top_metrics(goods_no: str, k: int = 3) -> list[dict]:
    """원하는 기준이 없을 때: 언급이 많은 기준 k개"""
    from graph.needs_lexicon import NEEDS
    ms = [metric(goods_no, n.key) for n in NEEDS]
    ms = [m for m in ms if m["pos"] is not None]
    ms.sort(key=lambda m: -m["mention"])
    return ms[:k]


def metric_text(m: dict) -> str:
    if m["pos"] is None:
        return f"**{m['label']}** 언급 부족 ({m['mention']}건)"
    t = f"**{m['label']}** {int(m['pos'] * 100)}% · {m['mention']}건"
    return t + (" · 언급 적음" if m["few"] else "")


def skin_label(skin_type: str, skin_tone: str) -> str:
    parts = [p for p in (skin_type, skin_tone) if p]
    return " · ".join(parts) + " 사용자" if parts else "전체 사용자"


def review_ladder(skin_type: str, skin_tone: str) -> list[tuple[str, str, str]]:
    """근거 리뷰 조건 사다리 [(피부타입 코드, 피부톤 코드, 설명)]: 피부타입+피부톤 → 피부타입 → 전체"""
    from rag.retriever import SKIN_TYPE_MAP, SKIN_TONE_MAP
    st, tn = SKIN_TYPE_MAP.get(skin_type, ""), SKIN_TONE_MAP.get(skin_tone, "")
    ladder = []
    if st and tn:
        ladder.append((st, tn, skin_label(skin_type, skin_tone)))
    if st:
        ladder.append((st, "", skin_label(skin_type, "")))
    if tn and not st:
        ladder.append(("", tn, skin_label("", skin_tone)))
    ladder.append(("", "", "전체 사용자"))
    return ladder


def _first_sentence(text: str, limit: int = 70) -> str:
    t = " ".join((text or "").split())
    cut = _re.split(r"(?<=[.!?~])\s|(?<=요)\s|(?<=다)\s", t)
    t = cut[0] if cut and len(cut[0]) >= 12 else t
    return t if len(t) <= limit else t[:limit].rstrip() + "…"


def other_need_notices(other_needs: list[str], judged: dict | None = None) -> list[str]:
    """8개 밖 기준 안내 (10단계 전: 판별하지 못했다고 밝힘 / 가격 · 자차 종류: 데이터 없음)"""
    from graph.needs_lexicon import other_category, OTHER_BY_KEY
    judged = judged or {}
    out = []
    for o in other_needs or []:
        if o in judged:
            continue
        cat = other_category(o)
        if cat and not OTHER_BY_KEY[cat].judgeable:
            out.append(f"'{o}'({cat})은 제품 정보라 제가 가진 리뷰 데이터로는 알 수 없어서 빼고 봤어요.")
        else:
            out.append(f"'{o}'은 미리 집계한 기준이 아니라서 숫자로 반영하지 못했어요.")
    return out


# ── 추천 ─────────────────────────────────────────────────────────────────────

def recommend(
    skin_type: str = "",
    skin_tone: str = "",
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    exclude: list[str] | None = None,
    question: str = "",
    skin_type_note: str = "",
    needs_carried: bool = False,
    extra_z: dict | None = None,
    extra_notices: list[str] | None = None,
    top_k: int = 5,
) -> dict:
    """
    추천 5개
    - 순위: rank_products (원하는 기준 점수, 전체 사용자 기준). 피부타입 · 피부톤은 순위에 안 씀
    - exclude: 빼고 다음 5개 ("다른 거 추천해줘")
    - 근거 리뷰: 제품마다 내 피부타입(+피부톤) 리뷰 → 피부톤 빼고 → 전체
        원하는 기준 있음: 기준마다 긍정 2 + 부정 1 / 없음: 질문과 비슷한 리뷰 3개
    - LLM: 제품별 {한 줄, 장점, 주의, 추천 대상} + 마무리 문장 (구조화 출력 1번)
    """
    from rag.retriever import rank_products, fetch_reviews, vec_str
    from graph.needs_lexicon import NEEDS_BY_KEY
    from graph.prompts import RecommendWriteResult, RECOMMEND_WRITE_SYSTEM, RECOMMEND_WRITE_HUMAN
    from graph.llm import get_llm

    needs = [n for n in (needs or []) if n in NEEDS_BY_KEY]
    other_needs = list(other_needs or [])
    excl = set(exclude or [])
    ranked = [(g, sc) for g, sc in rank_products(needs, extra_z=extra_z) if g not in excl]
    top = ranked[:top_k]
    if not top:
        return {"status": "insufficient", "data": {}, "markdown": "", "notices": ["추천할 제품이 더 없어요."]}

    ladder = review_ladder(skin_type, skin_tone)
    qv = vec_str(question or " ".join(needs) or "선크림")
    items = []
    all_docs = []
    for rank, (g, sc) in enumerate(top, 1):
        meta = product_meta(g)
        metrics = [metric(g, n) for n in needs] if needs else top_metrics(g)
        docs, used_label = [], ladder[-1][2]
        for st, tn, label in ladder:
            got = []
            if needs:
                seen = set()
                for n in needs:
                    for sent, k in (("positive", 2), ("negative", 1)):
                        for d in fetch_reviews(g, st, tn, aspect=NEEDS_BY_KEY[n].stat, sentiment=sent,
                                               query_vec=qv, k=k, exclude_ids=tuple(seen)):
                            d.metadata["need"] = n
                            seen.add(d.metadata["id"]); got.append(d)
            else:
                got = fetch_reviews(g, st, tn, query_vec=qv, k=3)
            if got:
                docs, used_label = got, label
                break
        all_docs.extend(docs)
        quote_doc = next((d for d in docs if d.metadata.get("aspect_label") != "negative"), docs[0] if docs else None)
        items.append({
            "rank": rank, **meta, "score": sc, "metrics": metrics,
            "review_label": used_label,
            "quote": _first_sentence(quote_doc.page_content) if quote_doc else "",
            "docs": docs,
        })

    # LLM: 제품별 설명 문장 (구조화 출력 1번)
    blocks = []
    for it in items:
        rv = "\n".join(
            f"  - [{d.metadata.get('aspect_label', '') or '리뷰'}] {' '.join(d.page_content.split())[:140]}"
            for d in it["docs"][:6]
        )
        blocks.append(f"[{it['goods_no']}] {it['name']}\n{rv or '  - (리뷰 없음)'}")
    texts = {}
    closing = ""
    try:
        res: RecommendWriteResult = get_llm().with_structured_output(RecommendWriteResult).invoke([
            {"role": "system", "content": RECOMMEND_WRITE_SYSTEM},
            {"role": "human", "content": RECOMMEND_WRITE_HUMAN.format(
                question=question,
                needs=", ".join(NEEDS_BY_KEY[n].label for n in needs) or "없음 (전체 평가 순)",
                skin_type=skin_type or "모름", skin_tone=skin_tone or "모름",
                products="\n\n".join(blocks),
            )},
        ])
        texts = {t.goods_no: t for t in res.items}
        closing = res.closing
    except Exception:
        pass
    for it in items:
        t = texts.get(it["goods_no"])
        it["one_line"] = t.one_line if t else "리뷰 요약을 만들지 못했어요"
        it["pros"] = t.pros if t else "리뷰에서 자주 나온 장점을 정리하지 못했어요."
        it["caution"] = t.caution if t else "리뷰에서 눈에 띄는 단점은 적어요."
        it["best_for"] = t.best_for if t else "원하는 기준이 맞는 분께 맞아요."

    # 안내 문구 (코드)
    notices = []
    if skin_type_note:
        notices.append(skin_type_note)
    if not skin_type:
        notices.append("피부타입을 몰라서 전체 사용자 리뷰 기준으로 골랐어요.")
    if needs_carried and needs:
        notices.append("앞에서 말씀하신 " + ", ".join(f"'{NEEDS_BY_KEY[n].label}'" for n in needs) + " 기준으로 봤어요.")
    notices += other_need_notices(other_needs, extra_z)
    if not needs and not extra_z:
        notices.append("따로 말씀하신 기준이 없어서 전체 평가가 좋은 순으로 골랐어요.")
    if excl:
        notices.append(f"앞에서 추천한 {len(excl)}개는 빼고 골랐어요.")
    notices += extra_notices or []

    labels = {it["review_label"] for it in items}
    review_who = items[0]["review_label"] if len(labels) == 1 else f"{ladder[0][2]} 리뷰 우선(없으면 넓힘)"
    title_need = ", ".join(NEEDS_BY_KEY[n].label for n in needs) + (" · " + ", ".join(extra_z) if extra_z else "")
    title = f"{title_need} 기준 선크림 {len(items)}개" if title_need else f"전체 평가가 좋은 선크림 {len(items)}개"
    subtitle = f"순위는 전체 사용자 리뷰 긍정률 기준이에요. 아래 리뷰는 {review_who} 리뷰예요."

    lines = [f"## 🌞 {title}", f"> {subtitle}", ""]
    for it in items:
        head = f"### {MEDALS[it['rank'] - 1]} {it['name']}"
        meta = []
        if it["rating"]:
            meta.append(f"⭐ {it['rating']}")
        if it["review_count"]:
            meta.append(f"리뷰 {it['review_count']:,}개")
        if it["recent_note"]:
            meta.append(f"⚠️ {it['recent_note']}")
        lines.append(head + ("  " + " · ".join(meta) if meta else ""))
        lines.append("> " + " · ".join(metric_text(m) for m in it["metrics"]))
        lines.append("")
        lines.append(f"- 👍 {it['pros']}")
        lines.append(f"- ⚠️ {it['caution']}")
        lines.append(f"- 🎯 {it['best_for']}")
        if it["quote"]:
            lines.append(f"- 💬 “{it['quote']}” — {it['review_label']} 리뷰")
        lines.append("")
    if closing:
        lines += ["---", f"> 💡 {closing}"]

    suggest = []
    if len(items) >= 2:
        suggest += [f"1위 {items[0]['name']}와 2위 {items[1]['name']} 비교해줘", f"{items[0]['name']} 리뷰 요약해줘"]
    data_items = [{k: v for k, v in it.items() if k != "docs"} for it in items]
    return {
        "status": "ok",
        "data": {
            "tool": "recommend", "title": title, "subtitle": subtitle, "items": data_items,
            "needs": needs, "other_needs": other_needs, "skin_type": skin_type, "skin_tone": skin_tone,
            "goods_nos": [it["goods_no"] for it in items], "closing": closing, "suggest": suggest,
            "docs": all_docs,
        },
        "markdown": "\n".join(lines).strip(),
        "notices": notices,
    }


def compare(
    products: list[str],
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    skin_type: str = "",
    skin_tone: str = "",
    question: str = "",
    skin_type_note: str = "",
) -> dict:
    from graph.subgraphs.compare import run_compare_subgraph
    st = _pseudo_state(
        question, products_mentioned=products, user_needs=needs or [], other_needs=other_needs or [],
        skin_type=skin_type, skin_tone=skin_tone, query_type="비교", skin_type_note=skin_type_note,
    )
    st.update(run_compare_subgraph(st))
    if not st.get("product_summaries"):
        return {"status": "insufficient", "data": {}, "markdown": "", "notices": []}
    return _finish(st)


SUMMARY_MIN_REVIEWS = 10   # 조건 사다리: 이보다 적으면 한 칸 넓힘
SUMMARY_SIMILAR_K   = 20
SUMMARY_LOW_K       = 5    # 평점 3점 이하 리뷰 최대 (긍정만 모이지 않게)
SUMMARY_LABELED_K   = 12   # 물은 기준: 그 기준을 언급한 리뷰를 실제 긍정:부정 비율대로
SUMMARY_LABELED_SIM = 8


def summarize(
    goods_no: str,
    skin_type: str = "",
    skin_tone: str = "",
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    question: str = "",
    asked_now: bool = True,
    skin_type_note: str = "",
    extra_notices: list[str] | None = None,
) -> dict:
    """
    제품 평가 요약 — 그 제품 리뷰만
    - 조건 사다리: 피부타입+피부톤 → 피부타입 → 전체 (리뷰 10건 미만이면 한 칸 넓힘), 어느 조건인지 밝힘
    - 숫자: 기준별 언급 수 · 긍정률 (전체 사용자 기준). 원하는 기준 먼저
    - asked_now=True (이번 질문에서 기준을 물음): 그 기준 숫자를 맨 위에 크게, 리뷰는 라벨로
        (그 기준을 언급한 리뷰에서 긍정·부정을 실제 비율대로 최대 12개 + 질문과 비슷한 리뷰 8개)
    - asked_now=False (앞에서 이어 쓴 기준 / 기준 없음): 숫자 순서만. 리뷰는 질문과 비슷한 20개 + 평점 3점 이하 5개
    - 8개 밖 기준만 물음("향 어때?"): 유사도로 고르고 "집계 데이터 없음 · 리뷰 요약 기준"을 밝힘
    """
    from rag.retriever import fetch_reviews, count_reviews, vec_str
    from graph.needs_lexicon import NEEDS_BY_KEY, NEEDS
    from graph.prompts import SummaryWriteResult, SUMMARY_WRITE_SYSTEM, SUMMARY_WRITE_HUMAN
    from graph.llm import get_llm

    needs = [n for n in (needs or []) if n in NEEDS_BY_KEY]
    other_needs = list(other_needs or [])
    meta = product_meta(goods_no)
    qv = vec_str(question or meta["name"])

    # 조건 사다리
    ladder = review_ladder(skin_type, skin_tone)
    level = ladder[-1]
    counts = []
    for st, tn, label in ladder:
        n = count_reviews(goods_no, st, tn)["total"]
        counts.append((label, n))
        if n >= SUMMARY_MIN_REVIEWS or (st, tn) == ("", ""):
            level = (st, tn, label)
            break
    st, tn, cond_label = level
    n_level = dict(counts)[cond_label]
    condition = f"{cond_label} 리뷰 {n_level}건으로 요약했어요"
    widened = [lab for lab, n in counts if lab != cond_label]
    if widened:
        condition = (f"{widened[0]} 리뷰가 {dict(counts)[widened[0]]}건뿐이라 "
                     f"{cond_label} 리뷰 {n_level}건으로 넓혀서 요약했어요")

    # 리뷰 고르기
    focus_needs = needs if asked_now else []
    docs, seen = [], set()

    def add(ds):
        for d in ds:
            if d.metadata["id"] not in seen:
                seen.add(d.metadata["id"]); docs.append(d)

    if focus_needs:
        per_need = max(SUMMARY_LABELED_K // len(focus_needs), 4)
        for need in focus_needs:
            col = NEEDS_BY_KEY[need].stat
            c = count_reviews(goods_no, st, tn, aspect=col)
            tot = c["positive"] + c["negative"]
            if tot:
                n_pos = round(per_need * c["positive"] / tot)
                n_pos = min(n_pos, c["positive"]); n_neg = min(per_need - n_pos, c["negative"])
                add(fetch_reviews(goods_no, st, tn, aspect=col, sentiment="positive", query_vec=qv, k=n_pos))
                add(fetch_reviews(goods_no, st, tn, aspect=col, sentiment="negative", query_vec=qv, k=n_neg))
        add(fetch_reviews(goods_no, st, tn, query_vec=qv, k=SUMMARY_LABELED_SIM, exclude_ids=tuple(seen)))
    else:
        add(fetch_reviews(goods_no, st, tn, query_vec=qv, k=SUMMARY_SIMILAR_K))
        add(fetch_reviews(goods_no, st, tn, query_vec=qv, k=SUMMARY_LOW_K, max_score=3, exclude_ids=tuple(seen)))

    # 숫자 (전체 사용자 기준): 원하는 기준 먼저, 나머지는 언급 많은 순
    rest = [m for m in (metric(goods_no, x.key) for x in NEEDS) if x_not_in(m, needs) and m["pos"] is not None]
    rest.sort(key=lambda m: -m["mention"])
    focus_metrics = [metric(goods_no, n) for n in needs]
    stats = focus_metrics + rest

    # LLM 요약 1번
    reviews_txt = "\n".join(
        f"- [{d.metadata.get('aspect_label') or ('평점 ' + str(d.metadata.get('score')))}] {' '.join(d.page_content.split())[:160]}"
        for d in docs
    )
    focus_txt = ", ".join(NEEDS_BY_KEY[n].label for n in focus_needs) or ", ".join(other_needs if asked_now else []) or "없음"
    try:
        w: SummaryWriteResult = get_llm().with_structured_output(SummaryWriteResult).invoke([
            {"role": "system", "content": SUMMARY_WRITE_SYSTEM},
            {"role": "human", "content": SUMMARY_WRITE_HUMAN.format(
                name=meta["name"], question=question, focus=focus_txt, condition=condition,
                reviews=reviews_txt or "(리뷰 없음)")},
        ])
        focus_line, pros, cons, others, overall = w.focus, w.pros, w.cons, w.others, w.overall
    except Exception:
        focus_line, pros, cons, others, overall = "", [], [], "", "요약을 만들지 못했어요."

    notices = []
    if skin_type_note:
        notices.append(skin_type_note)
    if needs and not asked_now:
        notices.append("앞에서 말씀하신 " + ", ".join(f"'{NEEDS_BY_KEY[n].label}'" for n in needs)
                       + " 기준 숫자를 먼저 보여 드려요. 리뷰는 그 기준으로 거르지 않았어요.")
    if other_needs and asked_now and not focus_needs:
        notices.append(f"'{', '.join(other_needs)}'은 집계 데이터 없음 · 리뷰 요약 기준이에요.")
    elif other_needs:
        notices += other_need_notices(other_needs)
    if len(docs) < 3:
        notices.append(f"이 조건의 리뷰가 {len(docs)}건뿐이에요.")
    notices += extra_notices or []

    # 마크다운 (코드)
    head_meta = []
    if meta["rating"]:
        head_meta.append(f"⭐ {meta['rating']}")
    if meta["review_count"]:
        head_meta.append(f"리뷰 {meta['review_count']:,}개")
    if meta["recent_note"]:
        head_meta.append(f"⚠️ {meta['recent_note']}")
    lines = [f"## 📊 {meta['name']} 리뷰 요약", f"> {' · '.join(head_meta)}  \n> {condition}", ""]
    if focus_metrics and asked_now:
        for m in focus_metrics:
            lines.append(f"### {metric_text(m)}")
        if rest:
            lines.append("> 다른 기준: " + " · ".join(metric_text(m) for m in rest[:4]))
    else:
        lines.append("> " + " · ".join(metric_text(m) for m in stats[:4]))
    lines.append("> 숫자 = 그 기준을 언급한 리뷰 중 긍정 비율 · 언급 수 (전체 사용자 기준)")
    lines.append("")
    if focus_line and focus_txt != "없음":
        lines.append(f"**{focus_txt}**: {focus_line}")
        lines.append("")
    lines.append("### 👍 좋은 점")
    lines += [f"- {p}" for p in pros] or ["- (정리하지 못했어요)"]
    lines.append("### 👎 아쉬운 점")
    lines += [f"- {c}" for c in cons] or ["- 눈에 띄는 단점은 적어요"]
    if others and focus_txt != "없음":
        lines.append(f"\n그 밖에: {others}")
    lines.append(f"\n> 💬 {overall}")

    suggest = [f"{meta['name']}와 비슷한 제품 추천해줘", f"{meta['name']}랑 다른 제품 비교해줘"]
    if "톤업" in meta["name"] and not needs and not other_needs:
        suggest.insert(0, "톤업 효과는 어때요?")
    return {
        "status": "ok",
        "data": {
            "tool": "summarize", "goods_no": goods_no, "name": meta["name"], "rating": meta["rating"],
            "review_count": meta["review_count"], "recent_note": meta["recent_note"], "condition": condition,
            "stats": stats, "focus": [m["need"] for m in focus_metrics] if asked_now else [],
            "focus_line": focus_line, "pros": pros, "cons": cons, "others": others, "overall": overall,
            "suggest": suggest, "docs": docs,
            "memo": {"goods_no": goods_no, "name": meta["name"]},
        },
        "markdown": "\n".join(lines).strip(),
        "notices": notices,
    }


def x_not_in(m: dict, needs: list[str]) -> bool:
    return m["need"] not in needs


def overview(
    products: list[str] | None = None,
    skin_type: str = "",
    skin_tone: str = "",
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    question: str = "",
    query_type: str = "필터해석",
    previous: list[str] | None = None,
    skin_type_note: str = "",
    needs_carried: bool = False,
) -> dict:
    """제품 없이 조건만 물은 질문("지성 유저들은 뭘 좋아해?") — 지금 방식 유지"""
    from graph.subgraphs.filter import run_filter_subgraph
    st = _pseudo_state(
        question, products_mentioned=products or [], skin_type=skin_type, skin_tone=skin_tone,
        user_needs=needs or [], other_needs=other_needs or [], query_type=query_type,
        recommended_products=previous or [], skin_type_note=skin_type_note, needs_carried=needs_carried,
    )
    st.update(run_filter_subgraph(st))
    need = 1 if query_type == "follow_up" else 3
    if len(st.get("retrieved_docs", [])) < need:
        return {"status": "insufficient", "data": {"docs": st.get("retrieved_docs", [])}, "markdown": "", "notices": []}
    return _finish(st)
