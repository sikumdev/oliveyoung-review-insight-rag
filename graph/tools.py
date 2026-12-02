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

from graph.josa import josa
from graph.fmt import pct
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


_IMAGES: dict | None = None


def product_image(goods_no: str) -> str | None:
    """올리브영 대표 사진 주소 (12-01 사용자 결정): data/product_images.json, 없으면 None → 화면은 튜브 그림"""
    global _IMAGES
    if _IMAGES is None:
        import json
        from pathlib import Path
        f = Path(__file__).resolve().parent.parent / "data" / "product_images.json"
        try:
            _IMAGES = json.loads(f.read_text(encoding="utf-8")).get("images", {})
        except (OSError, ValueError):
            _IMAGES = {}
    u = _IMAGES.get(goods_no)
    return u if isinstance(u, str) and u.startswith("https://") else None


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
        "image": product_image(goods_no),
    }


def avg_rate(stat: str) -> float | None:
    """그 기준의 30개 제품 평균 (11-30 성적표 표시) = 긍정 합 ÷ 언급 합 (언급 수 가중)
    = 판정의 보정 평균(retriever.smoothed_rates의 prior)과 같은 값"""
    from rag.retriever import load_product_stats
    vals = [(r.get(f"{stat}_pos"), r.get(f"{stat}_mention") or 0) for r in load_product_stats().values()]
    vals = [(p, m) for p, m in vals if p is not None]
    men = sum(m for _, m in vals)
    return sum(p * m for p, m in vals) / men if men else None


def metric(goods_no: str, need: str) -> dict:
    """제품 × 기준의 원래 숫자 (전체 사용자 기준): 긍정률 · 언급 수"""
    from rag.retriever import load_product_stats
    from graph.needs_lexicon import NEEDS_BY_KEY
    n = NEEDS_BY_KEY[need]
    s = load_product_stats().get(goods_no, {})
    mention = s.get(f"{n.stat}_mention", 0) or 0
    pos = s.get(f"{n.stat}_pos")
    if mention < MIN_MENTION:     # 문턱 하나 (11-30): product_stats는 언급 3건 이상이면 값이 있지만 5건 미만은 숫자 없음
        pos = None
    avg = avg_rate(n.stat)
    # 칭찬 · 불만 (11-30 화면 결정): 칭찬 = 긍정률 × 언급(반올림), 불만 = 언급 − 칭찬, 불만 % = 100 − 칭찬 %
    raw = s.get(f"{n.stat}_pos")
    pos_n = int(round(raw * mention)) if raw is not None else None
    return {"need": need, "label": n.label, "pos": pos, "pct": pct(pos), "mention": mention, "few": mention < FEW_MENTIONS,
            "pos_n": pos_n, "neg_n": (mention - pos_n) if pos_n is not None else None,
            "label_pos": n.label_pos, "label_neg": n.label_neg,       # 11-30 칭찬 · 불만 줄 이름표
            "neg_pct": (100 - pct(pos)) if pos is not None else None,
            "basis": "미리 센 숫자", "avg": avg, "avg_pct": pct(avg)}


def top_metrics(goods_no: str, k: int = 3) -> list[dict]:
    """원하는 기준이 없을 때: 언급이 많은 기준 k개"""
    from graph.needs_lexicon import NEEDS
    ms = [metric(goods_no, n.key) for n in NEEDS]
    ms = [m for m in ms if m["pos"] is not None]
    ms.sort(key=lambda m: -m["mention"])
    return ms[:k]


def metric_text(m: dict) -> str:
    if m.get("instant") and m.get("rare"):
        return f"**{m['label']}** 리뷰에서 거의 언급되지 않아요"
    if m["pos"] is None:
        return f"**{m['label']}** 언급 부족 ({m['mention']}건)"
    # 11-30 화면 결정: 30개 평균 표시는 뺌 → 칭찬 % · 불만 % · 건수 (판정 계산의 보정 평균은 그대로)
    t = f"**{m['label']}** 칭찬 {pct(m['pos'])}% · 불만 {100 - pct(m['pos'])}%"
    if m.get("pos_n") is not None:
        t += f" (칭찬 {m['pos_n']} · 불만 {m['neg_n']}건)"
    else:
        t += f" · 언급 {m['mention']}건"
    if m.get("instant"):
        t += " (지금 판별한 숫자" + (" · AI가 정한 기준" if m.get("ai") else "") + ")" + m.get("tone_text", "")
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


def other_need_notices(other_needs: list[str], judged: dict | None = None) -> list[str]:
    """7개 밖 기준 안내 (10단계 전: 판별하지 못했다고 밝힘 / 가격 · 자차 종류: 데이터 없음)"""
    from graph.needs_lexicon import other_category, OTHER_BY_KEY
    judged = judged or {}
    out = []
    for o in other_needs or []:
        if o in judged:
            continue
        cat = other_category(o)
        if cat and not OTHER_BY_KEY[cat].judgeable:
            out.append(f"'{o}'({cat}){josa(cat, '은/는')[len(cat):]} 제품 정보라 제가 가진 리뷰 데이터로는 알 수 없어서 빼고 봤어요.")
        else:
            out.append(f"{josa(o, '은/는', True)} 미리 집계한 기준이 아니라서 숫자로 반영하지 못했어요.")
    return out


# ── 7개 밖 기준 즉석 판별 (10단계) ───────────────────────────────────────────

def judgeable_others(other_needs: list[str]) -> list[tuple[str, str]]:
    """other_needs 중 리뷰로 판별할 수 있는 것 → [(사용자 표현, 사전 ② 범주)]"""
    from graph.needs_lexicon import other_category, OTHER_BY_KEY
    out, seen = [], set()
    for o in other_needs or []:
        cat = other_category(o)
        if cat and OTHER_BY_KEY[cat].judgeable and cat not in seen:
            out.append((o, cat)); seen.add(cat)
    return out


def outside_criteria(other_needs: list[str], goods_nos: list[str], question: str = "",
                     build_unknown: bool = True) -> dict:
    """
    7개 밖 기준 — 하나의 길 (11-30, graph/criteria.py)
      저장된 기준(확인해 둔 5개 + AI가 만든 것) → 그 제품 리뷰 필터(전부) → 판별 → 셈 (run_instant)
      처음 보는 기준 → build_unknown이면 기준 만들기 도구(graph/criteria_builder.build) → 저장되면 같은 길
                      아니면 pending에 남김 (에이전트: build_criterion 도구를 부를지 에이전트가 정함)
      리뷰로 알 수 없는 조건(사전 ②) → 여기서 다루지 않음 (other_need_notices가 안내)
    → {"items": {raw: {"cat", "aspect", "spec", "ai", "res"}}, "notices": [...], "pending": [raw], "to_needs": [기준 키],
       "skipped": [raw — 톤업 제품 아님 등], "built": [도구 결과]}
    """
    from graph import criteria as C
    out = {"items": {}, "notices": [], "pending": [], "to_needs": [], "skipped": [], "built": []}
    seen = set()
    for raw in other_needs or []:
        r = C.resolve(raw)
        if r["layer"] == "안내":
            continue
        if r["layer"] == "7개":
            out["to_needs"].append(r["need"]); out["skipped"].append(raw)
            continue
        if r["layer"] == "처음":
            if not build_unknown:
                out["pending"].append(raw)
                continue
            from graph import criteria_builder as B
            from graph.events import start, done
            sid = start("🧩", f"'{raw}' 기준을 만드는 중…")
            b = B.build(raw, question, [product_meta(g)["name"] for g in goods_nos])
            out["built"].append({k: v for k, v in b.items() if k != "history"})
            done(sid, "🧩", f"'{raw}' 기준 " + {"saved": "만들어 저장", "reused": f"→ 기존 '{b.get('name')}' 기준",
                                                "failed": "만들지 못함", "unknowable": "리뷰로 알 수 없음",
                                                "absent": "리뷰에 그 말이 없음",
                                                "exists": "이미 있음"}.get(b["status"], b["status"]))
            if b["status"] in ("failed", "unknowable", "absent"):
                out["notices"].append(B.notice(b)); out["skipped"].append(raw)
                continue
            r = b["resolved"]
            if r["layer"] == "7개":
                out["to_needs"].append(r["need"]); out["skipped"].append(raw)
                continue
        if r["aspect"] in seen:
            out["skipped"].append(raw)
            continue
        seen.add(r["aspect"])
        out["items"][raw] = {"cat": r["label"], "aspect": r["aspect"], "spec": r["spec"], "ai": r["source"] == "AI"}
    return out


def run_instant(cat: str, goods_nos: list[str], aspect: str = "", spec: dict | None = None) -> dict:
    """즉석 판별 + 진행 상태 (처음에는 LLM 판별, 저장된 뒤에는 바로). aspect · spec: AI가 만든 기준 (graph/criteria)"""
    from rag.instant import judge
    from graph.events import start, done
    sid = start("🔬", f"'{cat}'을 말한 리뷰를 찾는 중…")
    box = {}

    def prog(total, todo):
        box["total"], box["todo"] = total, todo
        if todo:
            done(sid, "🔬", f"'{cat}'을 말한 리뷰 {total}건 확인 · {todo}건 판별 중…")
    res = judge(aspect or cat, goods_nos, on_progress=prog, spec=spec)
    done(sid, "🔬", f"'{cat}' 리뷰 {res['reviews']}건 판별 완료" + (f" (새로 {res['judged_now']}건)" if res["judged_now"] else " (저장된 결과)"))
    return res


def instant_notice(raw: str, cat: str, res: dict, ai: bool = False) -> str:
    """즉석 판별 안내 — 이름은 범주(지속력 · 눈시림 · 향 …)로. 사용자 표현 조각('땀에 안 지')을 그대로 보여 주지 않음 (11-28)
    이번에 새로 판별한 리뷰가 없으면(저장분만 씀) '방금 판별'이라고 하지 않음"""
    # 표시 2종 (11-30): 7개 = "미리 센 숫자" / 그 밖 전부 = "지금 판별한 숫자" (+ AI가 만든 기준이면 "AI가 정한 기준")
    tail = " AI가 정한 기준이에요." if ai else ""
    return f"{josa(cat or raw, '은/는', True)} 지금 판별한 숫자예요 (단어가 든 리뷰 {res['reviews']:,}건 판별).{tail}"


# 톤업 답변에 "같은 피부톤 사용자 숫자"를 붙일지 (11-27 사용자 결정: 붙이지 않음)
# 근거: 톤업 제품만으로 다시 잰 반쪽 검증에서 피부톤 묶음 고유 차이 상관 0.02 — 묶음 차이가 재현되지 않음
# 피부톤은 피부타입과 같이 "보여 주는 리뷰를 고르는 데"만 쓴다. 숫자 · 순위 · 판정은 전체 기준.
# 묶음 숫자를 세는 코드(rag/instant.py tones · tone_metric)와 검증 스크립트(eval/instant_check.py)는 근거로 남겨 둠
SHOW_TONE_GROUP_NUMBERS = False


def tone_text(per_goods: dict, goods_no: str, skin_tone: str) -> tuple[str, str]:
    """톤업 줄에 붙일 내 피부톤 묶음 숫자 → (붙일 글, 안내)"""
    from rag.instant import tone_metric
    t = tone_metric(per_goods, goods_no, skin_tone)
    if not t:
        return "", ""
    if not t["enough"]:
        return "", f"{t['group']}톤 사용자 리뷰가 {t['mention']}건뿐이라 전체 기준으로 봤어요"
    return f" (내 피부톤 {t['group']} {pct(t['pos'])}% · {t['mention']}건)", ""


# ── 추천 ─────────────────────────────────────────────────────────────────────

def say_recommend(skin_type: str, skin_tone: str, needs: list[str], other_needs: list[str]) -> str:
    """답변 첫 줄 (코드 템플릿): 이해한 조건을 한 문장으로"""
    from graph.needs_lexicon import NEEDS_BY_KEY
    who = " ".join(x for x in (skin_type, skin_tone) if x)
    want = ", ".join([NEEDS_BY_KEY[n].label for n in needs] + list(other_needs or []))
    if who and want:
        return f"{who} 피부에 '{want}'을 찾으시는군요. 전체 리뷰 기준으로 골라 봤어요."
    if want:
        return f"'{want}'을 찾으시는군요. 전체 리뷰 기준으로 골라 봤어요."
    if who:
        return f"{who} 피부에 맞는 선크림을 찾으시는군요. 전체 평가가 좋은 순으로 골라 봤어요."
    return "전체 평가가 좋은 순으로 골라 봤어요."


TENDENCY_Z = 2.0   # 피부타입이 특히 자주 말하는 기준으로 볼 z 하한


def skin_tendency_need(skin_type: str) -> str:
    """피부타입이 다른 피부타입보다 특히 자주 말하는 기준 (z ≥ 2인 것 중 가장 큰 것, 없으면 "")"""
    from rag.retriever import skin_type_tendency, normalize_skin_type
    from graph.needs_lexicon import NEEDS
    items = skin_type_tendency().get(normalize_skin_type(skin_type or ""), [])
    if items and items[0]["z"] >= TENDENCY_Z:
        return next((n.key for n in NEEDS if n.stat == items[0]["aspect"]), "")
    return ""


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
    # 7개 밖 기준 → 30개 제품 전부 즉석 판별 → 원하는 기준처럼 점수에 포함
    instant = {}
    if extra_z is None:
        from rag.retriever import load_product_stats
        from rag.instant import z_scores
        from rag.products import toneup_goods
        all_goods = list(load_product_stats())
        for raw, cat in judgeable_others(other_needs):
            res = run_instant(cat, toneup_goods() if cat == "톤업" else all_goods)
            instant[raw] = {"cat": cat, "res": res}
        extra_z = {raw: z_scores(v["res"]["per_goods"]) for raw, v in instant.items()} or None
    from graph.events import start, done
    sid = start("📊", "30개 제품에 점수를 매기는 중…")
    ranked = [(g, sc) for g, sc in rank_products(needs, extra_z=extra_z) if g not in excl]
    toneup_only = any(v["cat"] == "톤업" for v in instant.values())
    if toneup_only:   # 톤업을 기준으로 물으면 톤업 제품(제품 정보로 정함) 안에서만 순위
        from rag.products import toneup_goods
        tset = set(toneup_goods())
        ranked = [(g, sc) for g, sc in ranked if g in tset]
    top = ranked[:top_k]
    done(sid, "📊", "30개 제품 점수 계산 완료")
    if not top:
        return {"status": "insufficient", "data": {}, "markdown": "", "notices": ["추천할 제품이 더 없어요."]}

    ladder = review_ladder(skin_type, skin_tone)
    sid = start("📝", f"상위 {len(top)}개 제품의 {ladder[0][2]} 리뷰를 찾는 중…")
    qv = vec_str(question or " ".join(needs) or "선크림")
    items = []
    all_docs = []
    for rank, (g, sc) in enumerate(top, 1):
        meta = product_meta(g)
        metrics = [metric(g, n) for n in needs] if (needs or instant) else top_metrics(g)
        for raw, v in instant.items():
            from rag.instant import metric_of
            m = metric_of(v["res"]["per_goods"], g, v["cat"], v.get("spec"))
            if SHOW_TONE_GROUP_NUMBERS and v["cat"] == "톤업" and skin_tone:
                m["tone_text"], m["tone_note"] = tone_text(v["res"]["per_goods"], g, skin_tone)
                if m["tone_note"]:
                    m["tone_note"] = f"{product_meta(g)['name']}: {m['tone_note']}"
            metrics.append(m)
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
            if instant:
                # 7개 밖 기준: 즉석 판별 결과에서 긍정 2 + 부정 1 (톤업은 내 피부톤 묶음 사용자 것)
                from rag.instant import fetch_judged, TONE_GROUPS, TONE_TO_GROUP
                seen = {d.metadata["id"] for d in got}
                for v in instant.values():
                    tones = TONE_GROUPS.get(TONE_TO_GROUP.get(skin_tone, ""), ()) if (v["cat"] == "톤업" and tn) else ()
                    for sent, k in (("positive", 2), ("negative", 1)):
                        for d in fetch_judged(g, v["cat"], sent, st, tones, k=k, exclude_ids=tuple(seen)):
                            seen.add(d.metadata["id"]); got.append(d)
            if not needs and not instant:
                got = fetch_reviews(g, st, tn, query_vec=qv, k=3)
            if got:
                docs, used_label = got, label
                break
        all_docs.extend(docs)
        items.append({
            "rank": rank, **meta, "score": sc, "metrics": metrics,
            "review_label": used_label,
            "quote": "",    # LLM이 리뷰에서 고르고 코드가 검사 (아래)
            "docs": docs,
        })

    done(sid, "📝", f"{ladder[0][2]} 리뷰 {len(all_docs)}건 확인")
    sid = start("✍️", "제품별 설명을 정리하는 중…")
    # LLM: 제품별 설명 문장 (구조화 출력 1번)
    # 리뷰는 전체를 준다 (길면 물은 기준을 말한 부분 앞뒤)
    from graph.review_text import words_for, excerpt, check_quote
    crit_words = words_for(list(needs) + [v["cat"] for v in instant.values()])
    blocks = []
    for it in items:
        rv = "\n".join(
            f"  - [{d.metadata.get('aspect_label', '') or '리뷰'}] {excerpt(d.page_content, crit_words)}"
            for d in it["docs"][:6]
        )
        blocks.append(f"[{it['goods_no']}] {it['name']}\n{rv or '  - (리뷰 없음)'}")
    need_desc = ", ".join(f"{NEEDS_BY_KEY[n].label} ({NEEDS_BY_KEY[n].description})" for n in needs)
    need_desc = ", ".join(x for x in [need_desc] + [v["cat"] for v in instant.values()] if x)
    texts = {}
    closing = ""
    try:
        res: RecommendWriteResult = get_llm().with_structured_output(RecommendWriteResult).invoke([
            {"role": "system", "content": RECOMMEND_WRITE_SYSTEM},
            {"role": "human", "content": RECOMMEND_WRITE_HUMAN.format(
                question=question,
                needs=need_desc or "없음 (전체 평가 순)",
                skin_type=skin_type or "모름", skin_tone=skin_tone or "모름",
                products="\n\n".join(blocks),
           )},
        ])
        texts = {t.goods_no: t for t in res.items}
        closing = res.closing
    except Exception:
        pass
    done(sid, "✍️", "제품별 설명 정리 완료")
    for it in items:
        t = texts.get(it["goods_no"])
        # 인용: LLM이 고른 문장이 이 제품의 긍정 리뷰 원문에 있고, 기준 단어가 들어 있을 때만. 아니면 붙이지 않음
        sources = [d.page_content for d in it["docs"] if d.metadata.get("aspect_label") != "negative"]
        it["quote"] = check_quote(t.quote, sources, crit_words) if t else ""
        it["quote_rejected"] = bool(t and t.quote and not it["quote"])
        it["quote_raw"] = t.quote if t else ""     # 확인용 (화면에는 안 씀)
        # 기준 내용이 리뷰에 없으면 LLM이 비워 둔다 → 그 줄을 비움 (지어낸 설명으로 채우지 않음)
        # TODO(12-01): 추천을 다시 켜면 one_line · closing(AI 글)에 비교 카드의 .aib · .src.ai 'AI 작성' 표시 부품을 붙일 것
        it["one_line"] = t.one_line if t else "리뷰 요약을 만들지 못했어요"
        it["pros"] = t.pros if t else "리뷰에서 자주 나온 장점을 정리하지 못했어요."
        if t and crit_words and not it["quote"]:
            # 원하는 기준이 있는데 그 기준을 말한 리뷰 문장을 확인하지 못함 → 한 줄 · 장점도 비움 (지어내지 않게)
            #   예: 지속력 긍정 라벨인데 실제로는 "촉촉하게 유지돼요"인 리뷰만 있을 때 "지속력이 뛰어나요"라고 쓰는 것을 막음
            it["one_line"], it["pros"] = "", ""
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
    for raw, v in instant.items():
        notices.append(instant_notice(raw, v["cat"], v["res"]))
    if toneup_only:
        from rag.products import toneup_goods
        notices.append(f"톤업 제품 {len(toneup_goods())}개 안에서 골랐어요 (제품 이름 · 분류로 정한 톤업 제품).")
    tone_notes = sorted({m.get("tone_note") for it in items for m in it["metrics"] if m.get("tone_note")})
    notices += tone_notes[:2]
    notices += other_need_notices(other_needs, extra_z)
    tendency = None
    if not needs and not extra_z:
        notices.append("따로 말씀하신 기준이 없어서 전체 평가가 좋은 순으로 골랐어요.")
        tendency = skin_tendency_need(skin_type)
        if tendency:
            notices.append(f"{skin_type} 사용자들은 리뷰에서 '{NEEDS_BY_KEY[tendency].label}'을 특히 자주 말해요.")
    if excl:
        notices.append(f"앞에서 추천한 {len(excl)}개는 빼고 골랐어요.")
    notices += extra_notices or []

    labels = {it["review_label"] for it in items}
    review_who = items[0]["review_label"] if len(labels) == 1 else f"{ladder[0][2]} 리뷰 우선(없으면 넓힘)"
    title_need = ", ".join([NEEDS_BY_KEY[n].label for n in needs] + [v["cat"] for v in instant.values()] +
                           ([k for k in (extra_z or {}) if k not in instant]))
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
        if it["pros"]:
            lines.append(f"- 👍 {it['pros']}")
        lines.append(f"- ⚠️ {it['caution']}")
        lines.append(f"- 🎯 {it['best_for']}")
        if it["quote"]:
            lines.append(f"- 💬 “{it['quote']}” — {it['review_label']} 리뷰")
        lines.append("")
    if closing:
        lines += ["---", f"> 💡 {closing}"]

    suggest = []
    if not needs and not extra_z:
        # 기준 버튼 (누르면 그 기준으로 다시 추천). 피부타입이 특히 자주 말하는 기준이 있으면 첫 번째로
        order = ["백탁없음", "산뜻함", "보습"]
        if tendency:
            order = [tendency] + [n for n in order if n != tendency]
        suggest += [NEEDS_BY_KEY[n].button + (" 다시 보기" if n == tendency else "") for n in order[:3]]
    if needs_carried and needs:
        suggest.append("기준 없이 다시 보기")
    if any(v["cat"] == "톤업" for v in instant.values()) and not skin_tone:
        suggest += ["쿨톤 사용자 리뷰 보기", "웜톤 사용자 리뷰 보기"]
    if len(items) >= 2:
        suggest += ["1위랑 2위 비교해줘", "1위 제품 리뷰 요약해줘"]
    data_items = [{k: v for k, v in it.items() if k != "docs"} for it in items]
    return {
        "status": "ok",
        "data": {
            "tool": "recommend", "title": title, "subtitle": subtitle, "items": data_items,
            "needs": needs, "other_needs": other_needs, "skin_type": skin_type, "skin_tone": skin_tone,
            "goods_nos": [it["goods_no"] for it in items], "closing": closing, "suggest": suggest,
            "say": say_recommend(skin_type, skin_tone, needs, other_needs),
            "instant": {raw: {"cat": v["cat"], "reviews": v["res"]["reviews"], "judged_now": v["res"]["judged_now"],
                              "seconds": v["res"]["seconds"]} for raw, v in instant.items()},
            "docs": all_docs,
        },
        "markdown": "\n".join(lines).strip(),
        "notices": notices,
    }


# ── 비교 ─────────────────────────────────────────────────────────────────────

AI_COMPARE_MIN = 10   # 비교: AI가 만든 기준은 두 제품 모두 언급 10건 이상일 때만 판정 (11-30 결정 1번)
Z_STRONG, Z_MILD = 2.0, 1.0            # |z| ≥ 2 우세 · 1 ≤ |z| < 2 약간 우세 · |z| < 1 비슷
OFFICIAL_STRONG, OFFICIAL_MILD = 0.10, 0.05   # 공식 발림성(표본 수 없음): 10%p 이상 우세 · 5~10%p 약간 우세
def _summary_local_ref() -> str:
    from graph import summary_prompts as SP
    t = SP.current_tag()
    return f"{t}:{SP._sha(t)}"


def praise_phrase(pct_: int) -> str:
    """칭찬 비율 → 총평 첫 문장 말 (11-30 사용자 결정, 설계 값 — 시험 결과를 보고 바꾸지 않음)"""
    if pct_ >= 90:
        return "대부분 칭찬해요"
    if pct_ >= 70:
        return "칭찬이 많아요"
    if pct_ >= 50:
        return "칭찬이 많지만 불만도 꽤 있어요"
    return "불만이 더 많아요"


def lead_sentence(metrics: list[dict]) -> str:
    """AI 총평 첫 문장 = 코드가 칭찬 비율로 정함 (AI 글이 숫자와 반대로 말하지 않게, 11-30)
    metrics: 물은 기준들(있으면) 또는 가장 많이 말한 기준 하나. 언급 5건 미만(숫자 없음)인 기준은 문장 없음
    기준 이름은 '…없음'을 뗀 말 ('백탁 없음' → '백탁은 …')"""
    parts = []
    for m in metrics:
        if m.get("pct") is None or (m.get("mention") or 0) < MIN_MENTION:
            continue
        base = _re.sub(r"\s*없음$", "", m["label"])
        parts.append(f"{josa(base, '은/는')} {praise_phrase(m['pct'])}.")
    return " ".join(parts)


def few_mention_notice(cat: str, mention: int, ai: bool = False, word_reviews: int = 0) -> str:
    """언급이 MIN_MENTION 미만인 즉석 · AI 기준의 안내 한 줄
    11-30 olive_docs 결정 3: 0건이면 "0건뿐이라 …"가 어색함
      - 단어가 든 리뷰도 없음 → 찾지 못했다고 (보여 줄 리뷰 없음)
      - 단어가 든 리뷰는 있는데 판별에서 모두 '해당 없음' → 그 리뷰는 보이므로 "찾지 못했어요"만 쓰면 틀림 (단위 시험에서 발견)"""
    tail = " AI가 정한 기준이에요." if ai else ""
    if mention == 0 and not word_reviews:
        return f"이 제품 리뷰에서는 {josa(cat, '을/를', True)} 말한 리뷰를 찾지 못했어요." + tail
    if mention == 0:
        return (f"이 제품 리뷰에서 {josa(cat, '을/를', True)} 좋다거나 아쉽다고 말한 리뷰는 찾지 못했어요. "
                "그 단어가 든 리뷰만 보여 드려요." + tail)
    return (f"{josa(cat, '은/는', True)} 이 제품 리뷰에서 언급이 {mention}건뿐이라 숫자를 내지 않았어요. "
            "그 단어가 든 리뷰만 보여 드려요." + tail)


from rag.retriever import MIN_MENTION  # noqa: E402  표 칸 · 판정: 언급 5건 미만이면 "언급 부족" · 판정하지 않음 (문턱 하나)
MIN_CELL_MENTION = MIN_MENTION
COMPARE_AUTO_MAX = 5                   # 물은 기준이 없을 때 표에 넣는 최대 기준 수
COMPARE_AUTO_FALLBACK = 3              # (12-02부터 안 씀) 예전: 전부 "비슷"이면 차이가 큰 순으로 이만큼
VERDICT_WORDS = ("우세", "약간 우세", "비슷")


# 12-01 사용자 결정: 제품이 셋 이상이면 판정은 1위와 2위만 비교한 것 — 판정 문구에 밝힘 (판정 계산은 그대로, 두 제품이면 문구 그대로)
RANK_PAIR_PREFIX = "1 · 2위 차이: "
RANK_PAIR_NOTE = ("제품이 셋 이상이면 판정은 기준마다 1위와 2위만 비교한 결과예요 (3위부터는 판정에 넣지 않아요). "
                  "순위는 리뷰 수까지 감안한 순서라, 리뷰가 적은 제품은 칭찬 %가 높아도 뒤로 갈 수 있어요")


def rank_of(j: dict, goods_nos: list[str], min_n: int = 3) -> dict:
    """셋 이상 비교의 기준별 순위 (12-01 사용자 요청): 판정과 같은 값(rank_by: 보정 긍정률 p · 공식 점수)으로 높은 순.
    같은 값이면 같은 순위(1 · 1 · 3), 판정하지 않음이거나 두 제품이면 순위 없음 ({})"""
    by = j.get("rank_by") or {}
    if len(goods_nos) < min_n or j.get("verdict") == "판정하지 않음" or len(by) < 2:
        return {}
    vals = sorted(by.values(), reverse=True)
    return {g: 1 + sum(1 for x in vals if x > by[g]) for g in goods_nos if g in by}


def short_names(names: list[str]) -> list[str]:
    """화면용 짧은 이름 (chat.html shortNames와 같은 규칙): 첫 낱말, 첫 낱말이 겹치면 두 낱말"""
    one = [n.split()[0] if n.split() else n for n in names]
    return [" ".join(n.split()[:2]) if one.count(one[i]) > 1 else one[i] for i, n in enumerate(names)]


def compare_headline(rows: list[dict], goods_nos: list[str], names: list[str]) -> dict:
    """비교 표 맨 위 판정 한 문장 (12-02 사용자 확정, 코드가 씀 · AI 아님). 화면은 lead를 초록으로
      - 우세 · 약간 우세가 가장 많은 제품: "{제품}이 N개 기준에서 앞서요" / 1개면 "{제품}이 {기준}에서 앞서요"
      - 이긴 수가 같은 제품이 여럿이면 "{A} · {B}가 각각 N개 기준에서 앞서요"
      - sub(회색): 다른 제품이 이긴 기준("{제품}은 {기준}에서 앞서요") + 비슷한 기준("… 은 비슷해요", 셋 이상 "… 은 1 · 2위가 비슷해요")
      - 이긴 기준이 없으면 "기준마다 차이가 크지 않아요". 판정하지 않음 줄은 문장에 넣지 않음"""
    from graph.josa import josa
    sn = dict(zip(goods_nos, short_names(names)))
    wins: dict = {}
    for r in rows:
        if r.get("winner"):
            wins.setdefault(r["winner"], []).append(r["axis"])
    same = [r["axis"] for r in rows if r.get("verdict") == "비슷"]
    lead, tail, subs = "", "기준마다 차이가 크지 않아요", []
    if wins:
        best = max(len(v) for v in wins.values())
        tops = [g for g in goods_nos if len(wins.get(g, [])) == best]
        if len(tops) == 1:
            g = tops[0]
            lead_j = josa(sn[g], "이/가")
            lead, tail = sn[g], lead_j[len(sn[g]):] + (f" {best}개 기준에서 앞서요" if best > 1 else f" {wins[g][0]}에서 앞서요")
        else:
            joined = " · ".join(sn[g] for g in tops)
            lead, tail = joined, josa(sn[tops[-1]], "이/가")[len(sn[tops[-1]]):] + f" 각각 {best}개 기준에서 앞서요"
        for g in goods_nos:
            if g in wins and g not in tops:
                subs.append(f"{josa(sn[g], '은/는')} {' · '.join(wins[g])}에서 앞서요")
    if same:
        last = same[-1]
        subs.append(f"{' · '.join(same[:-1] + [josa(last, '은/는')])} " + ("1 · 2위가 비슷해요" if len(goods_nos) >= 3 else "비슷해요"))
    return {"lead": lead, "tail": tail, "sub": ", ".join(subs)}


def verdict_from_z(z: float) -> str:
    a = abs(z)
    return "우세" if a >= Z_STRONG else ("약간 우세" if a >= Z_MILD else "비슷")


def judge_stat(aspect: str, goods_nos: list[str]) -> dict:
    """
    기준 7개 판정 (집계 기준, 전체 사용자)
      보정 긍정률 p = (긍정 + 20 × 전체 평균) ÷ (언급 + 20)
      z = (pA − pB) ÷ sqrt(pA(1−pA)/(nA+20) + pB(1−pB)/(nB+20))   (1위 vs 2위)
    """
    import math
    from rag.retriever import smoothed_rates, SMOOTHING_K
    rates = smoothed_rates(aspect)
    vals = [(g, rates.get(g, {"p": 0.5, "raw": None, "mention": 0})) for g in goods_nos]
    order = sorted(vals, key=lambda x: -x[1]["p"])
    (ga, a), (gb, b) = order[0], order[1]
    var = a["p"] * (1 - a["p"]) / (a["mention"] + SMOOTHING_K) + b["p"] * (1 - b["p"]) / (b["mention"] + SMOOTHING_K)
    z = (a["p"] - b["p"]) / math.sqrt(var) if var > 0 else 0.0
    v = verdict_from_z(z)
    if any(r["mention"] < MIN_MENTION or r["raw"] is None for _, r in vals):   # 문턱 하나: 한쪽이라도 언급 5건 미만이면 판정 안 함
        v = "판정하지 않음"
    # 11-30 화면 결정: '칭찬 N% (M건 중)', 숫자 없는 칸은 '언급 M건뿐'
    cells = {
        g: (f"칭찬 {pct(r['raw'])}% ({r['mention']}건 중)" if r["raw"] is not None and r["mention"] >= MIN_CELL_MENTION
            else f"언급 {r['mention']}건뿐")
        for g, r in vals
    }
    counts = {g: {"pos_n": int(round(r["raw"] * r["mention"])) if r["raw"] is not None else None, "mention": r["mention"]}
              for g, r in vals}
    return {
        "basis": "리뷰 집계", "verdict": v, "winner": None if v in ("비슷", "판정하지 않음") else ga, "z": round(z, 2),
        **({"reason": f"언급 {MIN_MENTION}건 미만인 제품이 있어 판정하지 않았어요"} if v == "판정하지 않음" else {}),
        "cells": cells, "values": {g: {"pos": r["raw"], "mention": r["mention"], "p": round(r["p"], 4)} for g, r in vals},
        "counts": counts,
        "rank_by": {g: r["p"] for g, r in vals},          # 12-01: 판정과 같은 순서(보정 긍정률 p) — 셋 이상 화면 순위
    }


def cell_items(j: dict, goods_nos: list[str]) -> list[dict]:
    """비교 칸마다 화면 숫자 (11-30): 판정과 같은 숫자 — 리뷰 집계 · 즉석 = 칭찬 % · 칭찬 수 · 언급 수, 공식 = 공식 %"""
    out = []
    for g in goods_nos:
        if j.get("basis") == "올리브영 공식":
            sc = (j.get("values") or {}).get(g, {}).get("score")
            out.append({"goods_no": g, "official": pct(sc) if sc is not None else None})
            continue
        c = (j.get("counts") or {}).get(g)
        if not c:
            out.append({"goods_no": g, "pct": None, "mention": None, "pos_n": None})
            continue
        ok = c["pos_n"] is not None and c["mention"] >= MIN_MENTION
        out.append({"goods_no": g, "pct": pct(c["pos_n"] / c["mention"]) if ok else None, "pos_n": c["pos_n"], "mention": c["mention"]})
    return out


def row_label_pos(kind: str, ax: str, label: str) -> str:
    """비교 줄 기준 이름 옆 자연스러운 말 (칭찬 쪽): 7개 = 사전, 확인 기준 = ASPECT_LABELS, AI 기준 = 저장된 이름표"""
    from graph.needs_lexicon import NEEDS
    from rag.instant import ASPECT_LABELS
    for n in NEEDS:
        if label in (n.label, n.key):
            return n.label_pos
    if label in ASPECT_LABELS:
        return ASPECT_LABELS[label][0]
    try:
        from graph import criteria as C
        d = C.find_saved(label)
        return (d or {}).get("label_pos", "") or ""
    except Exception:
        return ""


def judge_official(goods_nos: list[str], column: str = "spreadability_score") -> dict:
    """올리브영 공식 발림성 (표본 수 없음): 차이 10%p 이상 우세 · 5~10%p 약간 우세 · 5%p 미만 비슷"""
    from rag.retriever import load_review_summary
    summ = load_review_summary()
    vals = [(g, (summ.get(g, {}).get("metadata") or {}).get(column)) for g in goods_nos]
    usable = sorted([(g, v) for g, v in vals if v is not None], key=lambda x: -x[1])
    if len(usable) < 2:
        verdict, winner, gap = "비슷", None, 0.0
    else:
        gap = usable[0][1] - usable[1][1]
        verdict = "우세" if gap >= OFFICIAL_STRONG else ("약간 우세" if gap >= OFFICIAL_MILD else "비슷")
        winner = None if verdict == "비슷" else usable[0][0]
    return {
        "basis": "올리브영 공식", "verdict": verdict, "winner": winner, "gap": round(gap, 3),
        "cells": {g: (f"공식 {pct(v)}%" if v is not None else "점수 없음") for g, v in vals},
        "values": {g: {"score": v} for g, v in vals},
        "rank_by": {g: v for g, v in usable},              # 12-01: 판정과 같은 순서(공식 점수) — 점수 없는 제품은 순위 없음
    }


def _q_counts(aspect: str, goods_no: str) -> tuple[int, int]:
    """저장된 판별 라벨의 (칭찬 수, 불만 수)"""
    from graph.evidence import _q
    r = _q("""SELECT count(*) FILTER (WHERE x.sentiment='positive') AS p, count(*) FILTER (WHERE x.sentiment='negative') AS n
              FROM review_aspects_extra x WHERE x.aspect = %s AND x.goods_no = %s""", (aspect, goods_no))[0]
    return int(r["p"] or 0), int(r["n"] or 0)


def compare_axes(needs: list[str], other_needs: list[str]) -> tuple[list[tuple[str, str]], bool]:
    """
    비교 기준 (COMPARE_AXIS LLM 호출 없이 intake 결과로)
    → ([(종류, 기준)], 자동 여부)   종류: "stat"(기준 7개) | "other"(7개 밖)
    11-28: 발림성은 리뷰 판별 기준이 됨 → 올리브영 공식 발림성 점수로 판정하던 경로(judge_official)는 쓰지 않음
    """
    from graph.needs_lexicon import other_category, OTHER_BY_KEY
    axes = [("stat", n) for n in needs]
    for o in other_needs:
        cat = other_category(o)
        if cat and not OTHER_BY_KEY[cat].judgeable:
            continue     # 가격 · 자차 종류 등 제품 정보 → 판정하지 않고 안내만
        axes.append(("other", o))
    return axes, not axes


def compare(
    goods_nos: list[str],
    needs: list[str] | None = None,
    other_needs: list[str] | None = None,
    skin_type: str = "",
    skin_tone: str = "",
    question: str = "",
    skin_type_note: str = "",
    extra_judgments: dict | None = None,
    extra_notices: list[str] | None = None,
    build_unknown: bool = True,
) -> dict:
    """
    비교 — 기준별 우세 / 약간 우세 / 비슷 (전체 사용자 기준). 피부타입은 예시 리뷰에만
    - 물은 기준: 기준 7개 → 집계 판정 / 그 밖 → outside_criteria 한 길(필터 → 판별 → 셈 → judge_pair) (11-30)
      AI가 만든 기준은 두 제품 모두 언급 10건 이상일 때만 판정(참고용) · 만들지 못한 기준은 "판정하지 않음"
    - 물은 기준이 없으면: 기준 7개를 전부 계산해 "비슷"이 아닌 것만(최대 5개), 전부 비슷이면 차이 큰 순 3개
    - extra_judgments: 7개 밖 기준을 즉석 판별한 판정 {기준: judge 결과} (10단계)
    - LLM: 한 줄 결론 + 제품별 "이런 분께" (+ 7개 밖 기준 리뷰 판정) — 1번
    """
    # 비교는 임베딩 · 유사도 검색을 쓰지 않음 (11-30 근거 리뷰를 evidence.pick_compare로)
    from graph.needs_lexicon import NEEDS_BY_KEY, NEEDS
    from graph.prompts import CompareWriteResult, COMPARE_WRITE_SYSTEM, COMPARE_WRITE_HUMAN
    from graph.llm import get_llm

    goods_nos = list(dict.fromkeys(goods_nos))[:4]
    needs = [n for n in (needs or []) if n in NEEDS_BY_KEY]
    other_needs = list(other_needs or [])
    metas = {g: product_meta(g) for g in goods_nos}
    instant_notes = []
    if extra_judgments is None:
        # 7개 밖 기준(리뷰로 판별 가능) → 두 제품만 즉석 판별 → 4단계와 같은 3단계 판정
        from rag.instant import judge_pair
        extra_judgments = {}
        oc = outside_criteria(other_needs, goods_nos, question, build_unknown)
        instant_notes += oc["notices"]
        instant_notes += [f"{josa(o, '은/는', True)} 아직 세지 못했어요 (처음 보는 기준이에요)." for o in oc["pending"]]
        needs = needs + [n for n in oc["to_needs"] if n not in needs]
        pending_criteria = oc["pending"]
        for raw, v in oc["items"].items():
            cat, ai = v["cat"], v["ai"]
            if cat == "톤업" and not ai:
                from rag.products import is_toneup_product
                not_tu = [g for g in goods_nos if not is_toneup_product(g)]
                if not_tu:   # 톤업 제품이 아닌 것에 톤업을 물음 → 판정하지 않음
                    tu = [g for g in goods_nos if g not in not_tu]
                    res = run_instant(cat, tu) if tu else {"per_goods": {}, "reviews": 0}
                    cells = {g: ("톤업 제품 아님" if g in not_tu else
                                 (f"칭찬 {pct(res['per_goods'][g]['pos'] / res['per_goods'][g]['mention'])}% ({res['per_goods'][g]['mention']}건 중)"
                                  if res["per_goods"].get(g, {}).get("mention", 0) >= MIN_MENTION
                                  else f"언급 {res['per_goods'].get(g, {}).get('mention', 0)}건뿐")) for g in goods_nos}
                    names = ", ".join(josa(metas[g]["name"], "은/는") for g in not_tu)
                    extra_judgments[raw] = {"basis": "즉석 판별", "verdict": "판정하지 않음", "winner": None, "z": 0.0,
                                            "cells": cells, "values": {}, "reason": f"{names} 톤업 제품이 아니에요"}
                    instant_notes.append(f"{names} 톤업 제품이 아니에요. 톤업은 판정하지 않았어요.")
                    continue
            res = run_instant(cat, goods_nos, v["aspect"], v["spec"])
            # 비교 판정 (11-30 결정 1번): AI가 만든 기준은 두 제품 모두 언급 10건 이상일 때만 판정 + "참고용"
            #   7개 · 확인해 둔 5개는 언급 5건 문턱 그대로
            j = judge_pair(res["per_goods"], goods_nos, aspect=v["aspect"] or cat,
                           min_mention=AI_COMPARE_MIN if ai else MIN_MENTION)
            j["label"] = cat
            j["aspect"], j["spec"], j["words"] = v["aspect"] or cat, v["spec"], list(res.get("words") or [])
            if ai:
                j["basis"] = "AI가 정한 기준"
                if j["verdict"] == "판정하지 않음":
                    j["reason"] = f"AI가 정한 기준이라 두 제품 모두 언급 {AI_COMPARE_MIN}건 이상일 때만 판정해요"
                else:
                    j["reason"] = "AI가 정한 기준이라 참고용이에요"
            if SHOW_TONE_GROUP_NUMBERS and cat == "톤업" and skin_tone:
                notes = []
                for g in goods_nos:
                    t, nt = tone_text(res["per_goods"], g, skin_tone)
                    if t and not j["cells"][g].startswith("언급 "):
                        j["cells"][g] += t.replace(" (내 피부톤 ", " · ").replace(")", "")
                    if nt:
                        notes.append(nt)
                instant_notes += sorted(set(notes))[:1]
            j["reason"] = j.get("reason") or instant_notice(raw, cat, res, ai)
            extra_judgments[raw] = j
            instant_notes.append(instant_notice(raw, cat, res, ai))
    else:
        oc = {"skipped": [], "built": [], "pending": []}
        pending_criteria = []
    extra_judgments = extra_judgments or {}
    handled = set(extra_judgments) | set(oc["skipped"]) | set(oc["pending"]) | {b["raw"] for b in oc["built"]}
    axes, auto = compare_axes(needs, [o for o in other_needs if o not in handled])
    auto = auto and not extra_judgments
    from graph.events import start, done
    pair = " · ".join(metas[g]["name"].split()[0] for g in goods_nos)
    sid = start("⚖️", f"{pair}를 비교하는 중…")

    rows = []
    if auto:
        cand = [("stat", n.key, judge_stat(n.stat, goods_nos)) for n in NEEDS]
        diff = [c for c in cand if c[2]["verdict"] not in ("비슷", "판정하지 않음")]
        strength = lambda c: abs(c[2].get("z", 0)) if c[0] == "stat" else c[2].get("gap", 0) / 0.05
        # 12-02 사용자 결정: 줄 고르기만 바꿈 (판정 계산 그대로) — 최대 COMPARE_AUTO_MAX줄
        #   ① 판정이 난 줄(우세 · 약간 우세) 강한 순 ② 남은 자리는 '비슷' 줄, 비교하는 제품들 언급 수 합이 많은 순
        #   ③ '판정하지 않음' 줄은 맨 뒤, 자리가 남을 때만 (언급 수 합이 많은 순)
        mention_sum = lambda c: sum((c[2].get("values") or {}).get(g, {}).get("mention", 0) for g in goods_nos)
        same = [c for c in cand if c[2]["verdict"] == "비슷"]
        none = [c for c in cand if c[2]["verdict"] == "판정하지 않음"]
        rows = (sorted(diff, key=lambda c: -strength(c)) + sorted(same, key=lambda c: -mention_sum(c))
                + sorted(none, key=lambda c: -mention_sum(c)))[:COMPARE_AUTO_MAX]
    else:
        for kind, ax in axes:
            if kind == "stat":
                rows.append(("stat", ax, judge_stat(NEEDS_BY_KEY[ax].stat, goods_nos)))
            elif kind == "official":
                rows.append(("official", ax, judge_official(goods_nos)))
            else:
                # 3층(집계하지 않은 기준)은 비교 판정을 하지 않음 — 안내 한 줄 (11-30 사용자 결정, 비교 3층은 다음 단계)
                rows.append(("other", ax, {"basis": "집계하지 않은 기준", "verdict": "판정하지 않음", "winner": None,
                                           "reason": "집계하지 않은 기준이라 비교 판정은 하지 않았어요",
                                           "cells": {g: "—" for g in goods_nos}, "values": {}}))
    for ax, j in extra_judgments.items():
        from graph.needs_lexicon import other_category
        rows.append(("instant", j.get("label") or other_category(ax) or ax, j))

    done(sid, "⚖️", f"{pair} 판정 완료 ({len(rows)}개 기준)")
    sid = start("✍️", "결론을 정리하는 중…")
    # 근거 리뷰 (11-30 — 요약과 같은 원칙, graph/evidence.pick_compare): 표에 나오는 줄만 · 줄마다 제품마다 4개를
    #   그 제품 그 기준의 실제 칭찬 : 불만 비율로, 임베딩 없이. AI 입력 = 화면 리뷰(보이는 것 + 더 보기)
    from graph import evidence
    from rag.retriever import count_reviews
    from graph.review_text import excerpt
    ladder = review_ladder(skin_type, skin_tone)
    ev_rows = []
    for k, ax, j in rows:
        er = {"axis": NEEDS_BY_KEY[ax].label if k == "stat" else ax, "kind": k, "key": ax,
              "verdict": j.get("verdict") if j else "", "winner": j.get("winner") if j else None, "counts": {}, "skip": {}}
        if k == "stat":
            er["col"] = NEEDS_BY_KEY[ax].stat
            for g in goods_nos:
                c = count_reviews(g, aspect=er["col"])
                er["counts"][g] = (c["positive"], c["negative"])
        elif k == "instant":
            er.update(aspect=j.get("aspect") or ax, spec=j.get("spec"), words=j.get("words") or [])
            for g in goods_nos:
                if j["cells"].get(g) == "톤업 제품 아님":
                    er["skip"][g] = "톤업 제품 아님"
                vv = (j.get("values") or {}).get(g) or {}
                er["counts"][g] = (vv.get("pos", 0), vv.get("mention", 0) - vv.get("pos", 0))
            if not j.get("values"):    # 판정하지 않은 줄(언급 부족 · 톤업 아님)은 values가 비어 있음 → 저장된 라벨로 셈
                for g in goods_nos:
                    got = _q_counts(er["aspect"], g)
                    er["counts"][g] = got
        ev_rows.append(er)
    ev = evidence.pick_compare(goods_nos, ev_rows, ladder)
    all_docs = evidence.compare_docs(ev)
    review_txt = []
    for g in goods_nos:
        mine = [(axis, it) for gg, axis, it in evidence.compare_items(ev) if gg == g]
        review_txt.append(f"[{g}] {metas[g]['name']}\n" + "\n".join(
            f"  - [{axis} {evidence.SENT_WORD.get(it['sentiment'], '언급')}] {excerpt(it['_content'], ())}" for axis, it in mine))

    def row_label(kind, ax):
        return NEEDS_BY_KEY[ax].label if kind == "stat" else ax

    table_for_llm = "\n".join(
        f"- {row_label(k, ax)}: " + (
            f"{j['verdict']}" + (f" → {metas[j['winner']]['name']}" if j.get("winner") else "")
            if j else "(7개 밖 기준 — 리뷰로 판정해 주세요)")
        for k, ax, j in rows
    )
    others = [ax for k, ax, j in rows if k == "other" and j is None]
    best_for, conclusion = {}, ""
    compare_status = "failed"      # 11-30: AI 결론 · 이런 분께가 만들어졌는지 (화면 · 글은 ok일 때만)
    try:
        w: CompareWriteResult = get_llm().with_structured_output(CompareWriteResult).invoke([
            {"role": "system", "content": COMPARE_WRITE_SYSTEM},
            {"role": "human", "content": COMPARE_WRITE_HUMAN.format(
                question=question, skin_type=skin_type or "모름", table=table_for_llm,
                others=", ".join(others) or "없음", reviews="\n\n".join(review_txt))},
        ])
        best_for = {p.goods_no: p.best_for for p in w.products}
        conclusion = w.conclusion
        compare_status = "ok"
        oj = {j.axis: j for j in w.other_judgments}
        for i, (k, ax, j) in enumerate(rows):
            if k == "other" and j is None:
                o = oj.get(ax)
                win = o.winner_goods_no if o and o.winner_goods_no in goods_nos else None
                rows[i] = (k, ax, {
                    "basis": "리뷰 요약(LLM)", "verdict": "우세" if win else "비슷", "winner": win,
                    "reason": f"집계 데이터 없음 · 리뷰 요약 기준 — {o.reason if o else '판정하지 못했어요'}",
                    "cells": {g: "—" for g in goods_nos}, "values": {},
                })
    except Exception:
        for i, (k, ax, j) in enumerate(rows):
            if k == "other" and j is None:
                rows[i] = (k, ax, {"basis": "리뷰 요약(LLM)", "verdict": "비슷", "winner": None,
                                   "reason": "판정하지 못했어요", "cells": {g: "—" for g in goods_nos}, "values": {}})

    done(sid, "✍️", "결론 정리 완료")
    # 표 (코드)
    names = [metas[g]["name"] for g in goods_nos]
    lines = [f"## ⚖️ {' vs '.join(names)}",
             "> 전체 사용자 리뷰 기준 · 리뷰 수까지 감안해 판정했어요", "",
             "| 기준 | " + " | ".join(names) + " | 판정 |",
             "|:--|" + "|".join([":--:"] * len(names)) + "|:--|"]
    data_rows = []
    for k, ax, j in rows:
        label = row_label(k, ax)
        if j["verdict"] == "판정하지 않음":
            vtext = "판정하지 않음"
        elif j["verdict"] == "비슷":
            vtext = "비슷"
        elif j["verdict"] == "약간 우세":
            vtext = f"{metas[j['winner']]['name']} 약간 우세 (차이 작음)"
        else:
            vtext = f"{metas[j['winner']]['name']} 우세"
        if j["basis"] == "리뷰 요약(LLM)":
            vtext += " (집계 데이터 없음 · 리뷰 요약 기준)"
        if j["basis"] in ("즉석 판별", "AI가 정한 기준"):
            vtext += " (지금 판별한 숫자" + (" · AI가 정한 기준" if j["basis"] == "AI가 정한 기준" else "") + ")"
        if len(goods_nos) >= 3 and j["verdict"] != "판정하지 않음":
            vtext = f"{RANK_PAIR_PREFIX}{vtext}"      # 12-01 사용자 결정: 셋 이상이면 판정은 1위 vs 2위만 (judge_stat · judge_official)
        rk = rank_of(j, goods_nos)        # 셋 이상: 칸마다 판정과 같은 순서의 순위
        lines.append(f"| {label} | " + " | ".join(j["cells"][g] + (f" · {rk[g]}위" if g in rk else "") for g in goods_nos) + f" | {vtext} |")
        data_rows.append({"axis": label, "kind": k, "basis": j["basis"], "verdict": j["verdict"],
                          # 11-30 화면 결정: 칸마다 칭찬 % · 칭찬 수 · 언급 수(공식 줄은 공식 %), 기준 이름 옆 자연스러운 말
                          "items": cell_items(j, goods_nos), "label_pos": row_label_pos(k, ax, label),
                          "winner": j.get("winner"), "winner_name": metas[j["winner"]]["name"] if j.get("winner") else "",
                          "cells": [j["cells"][g] for g in goods_nos], "values": j.get("values", {}),
                          "z": j.get("z"), "reason": j.get("reason", ""), "tone": j.get("tone"),
                          "rank": rank_of(j, goods_nos, min_n=2)})     # 12-02 비교 표: 두 제품도 칸에 'N위' (마크다운은 셋 이상만)
    note = ["> 숫자 = 그 기준을 말한 리뷰 중 칭찬 비율 (말한 리뷰 수). 판정은 리뷰 수를 감안한 차이로: "
            "뚜렷하면 우세, 작으면 약간 우세, 구분되지 않으면 비슷 (언급 5건 미만은 판정하지 않음)"]
    if len(goods_nos) >= 3:
        note.append(f"> {RANK_PAIR_NOTE}")
    if any(k == "official" for k, _, _ in rows):
        note.append("> 발림성: '공식 N%' = 올리브영 공식 발림성 점수(리뷰 설문 '아주 만족해요' 비율). 10%p 이상 우세 · 5~10%p 약간 우세")
    for k, ax, j in rows:
        if k in ("other", "instant"):
            note.append(f"> {ax}: {j['reason']}")
    recent = [f"{metas[g]['name']}: {metas[g]['recent_note']}" for g in goods_nos if metas[g]["recent_note"]]
    if recent:
        note.append("> ⚠️ " + " · ".join(recent))
    if auto:
        note.append("> 물은 기준이 없어서 판정이 난 기준을 먼저, 리뷰가 많은 기준까지 최대 5개를 보여 드려요.")
    lines += [""] + ["  \n".join(note)]
    if compare_status == "ok":     # AI 글(이런 분께 · 결론)은 만들어졌을 때만 (실패면 기본 문장도 넣지 않음)
        lines += ["", "### 👤 이런 분께"]
        lines += [f"- **{metas[g]['name']}**: {best_for.get(g, '리뷰에서 뚜렷한 차이를 찾기 어려워요')}" for g in goods_nos]
    # 12-02 사용자 결정: 💡 AI 결론 한 줄은 마크다운 · 화면에서 뺌 (판정 한 문장과 겹침). 같은 호출의 이런 분께는 그대로,
    #   프롬프트는 그대로 (data.conclusion은 기록용으로만 남음)
    ev_md = evidence.compare_markdown(ev, {g: metas[g]["name"] for g in goods_nos})
    if ev_md:
        lines += ["", "### 🧾 근거 리뷰"] + ev_md

    notices = []
    if skin_type_note:
        notices.append(skin_type_note)
    if ev["widened"] and len(ladder) > 1:
        notices.append(f"{ladder[0][2]} 리뷰가 모자란 칸은 더 넓은 조건의 리뷰로 채웠어요 (리뷰마다 쓴 사람의 피부타입을 붙였어요).")
    notices += extra_notices or []
    notices += [n for n in instant_notes if n not in notices]
    notices += other_need_notices([o for o in other_needs if o not in extra_judgments and o not in handled
                                   and not any(k == "other" and ax == o for k, ax, _ in rows)])
    winners = [r["winner"] for r in data_rows if r.get("winner")]
    top = max(set(winners), key=winners.count) if winners else goods_nos[0]
    headline = compare_headline(data_rows, goods_nos, [metas[g]["name"] for g in goods_nos])
    suggest = [f"{metas[top]['name']} 리뷰 요약해줘"]
    return {
        "status": "ok",
        "data": {
            "tool": "compare", "products": [{"goods_no": g, "name": metas[g]["name"], "rating": metas[g].get("rating"),
                                             "review_count": metas[g].get("review_count"), "image": metas[g].get("image")} for g in goods_nos],
            "pending_criteria": pending_criteria, "criteria_built": oc["built"],
            "rows": data_rows, "auto_axes": auto, "note": note, "best_for": best_for, "conclusion": conclusion,
            "compare_status": compare_status,      # ok | failed — 화면 AI 결론 · 이런 분께는 ok일 때만
            "headline": headline,                  # 12-02 비교 표 맨 위 판정 한 문장 (코드)
            "suggest": suggest, "docs": all_docs, "evidence": evidence.compare_public(ev),
            "memo": {"goods_nos": goods_nos, "names": names},
            "say": f"{' vs '.join(names)}, 전체 사용자 리뷰 숫자로 비교해 봤어요.",
        },
        "markdown": "\n".join(lines).strip(),
        "notices": notices,
    }


SUMMARY_MIN_REVIEWS = 10   # 조건 사다리: 이보다 적으면 한 칸 넓힘
# 근거 리뷰 개수는 graph/evidence.py (11-30: 유사도 검색 SUMMARY_SIMILAR_K · SUMMARY_LABELED_SIM 없앰)


class _SkipSummary(Exception):
    """요약 문장을 만들지 않는 경우 (3층 관련 리뷰 3건 미만만 물었을 때)"""


class _AiOff(Exception):
    """12-01: AI 총평을 운영에서 끔 — 요약 LLM을 부르지 않음 (summary_status 'off')"""


def summary_level(goods_no: str, skin_type: str, skin_tone: str):
    """요약 조건 사다리 → (사다리, [(설명, 리뷰 수)], 고른 칸 (피부타입 코드, 피부톤 코드, 설명))"""
    from rag.retriever import count_reviews
    ladder = review_ladder(skin_type, skin_tone)
    level = ladder[-1]
    counts = []
    for st, tn, label in ladder:
        n = count_reviews(goods_no, st, tn)["total"]
        counts.append((label, n))
        if n >= SUMMARY_MIN_REVIEWS or (st, tn) == ("", ""):
            level = (st, tn, label)
            break
    return ladder, counts, level


def summary_evidence(goods_no: str, ladder: list, cond_label: str, focus_needs: list[str],
                     instant_pg: dict, stats: list[dict]) -> tuple[dict, list[dict]]:
    """
    요약 근거 리뷰 고르기 (11-30) — DB 조회만 (임베딩 · LLM 없음). 확인 스크립트가 이 함수만 따로 부름
    instant_pg: {즉석 판별 범주: 이 제품의 per_goods 값 {pos, mention, word_reviews}}
    stats: 성적표 (기준 안 물음이면 앞 4칸에 근거를 붙임)
    instant_pg 값에 "aspect"(판별 결과 열쇠) · "spec"(AI 기준 정의) · "words"(필터 단어)가 있으면 그걸로 리뷰를 찾음
    """
    from rag.retriever import count_reviews
    from graph.needs_lexicon import NEEDS_BY_KEY
    from graph import evidence
    rungs = ladder[[x[2] for x in ladder].index(cond_label):]
    asked_mode = bool(focus_needs or instant_pg)
    crit = []
    if asked_mode:
        for n in focus_needs:
            c = count_reviews(goods_no, aspect=NEEDS_BY_KEY[n].stat)     # 비율은 전체 사용자 기준 (숫자와 같게)
            crit.append({"key": n, "label": NEEDS_BY_KEY[n].label, "kind": "stat", "col": NEEDS_BY_KEY[n].stat,
                         "pos": c["positive"], "neg": c["negative"]})
        for cat, pg in instant_pg.items():
            crit.append({"key": cat, "label": cat, "kind": "instant", "cat": cat, "aspect": pg.get("aspect") or cat,
                         "spec": pg.get("spec"), "words": pg.get("words") or (),
                         "pos": pg["pos"], "neg": pg["mention"] - pg["pos"], "rare": pg["mention"] < MIN_MENTION})
    else:
        for m in [m for m in stats[:4] if not m.get("instant") and m["mention"]]:
            n = NEEDS_BY_KEY[m["need"]]
            pos_n = round((m["pos"] or 0) * m["mention"])
            crit.append({"key": m["need"], "label": n.label, "kind": "stat", "col": n.stat,
                         "pos": pos_n, "neg": m["mention"] - pos_n})
    ev = evidence.pick(goods_no, rungs, crit, asked=asked_mode, low=not asked_mode)
    return ev, crit


def quote_criteria(focus_metrics: list[dict], rest: list[dict], instant: dict) -> list[dict]:
    """요약에 보이는 기준(물은 기준 + 다른 기준 4개) → evidence.pick_quotes 입력 (숫자 있는 기준만, 12-01)"""
    from graph.needs_lexicon import NEEDS_BY_KEY
    by_cat = {v["cat"]: v for v in instant.values()}
    out, seen = [], set()
    for m in focus_metrics + rest[:4]:
        if m.get("pct") is None or m["label"] in seen:
            continue
        seen.add(m["label"])
        neg = m.get("neg_pct") if m.get("neg_pct") is not None else 100 - m["pct"]
        if m["need"] in NEEDS_BY_KEY:
            out.append({"key": m["need"], "label": m["label"], "kind": "stat", "col": NEEDS_BY_KEY[m["need"]].stat, "neg_pct": neg})
        elif m["need"] in by_cat:
            v = by_cat[m["need"]]
            out.append({"key": v["cat"], "label": m["label"], "kind": "instant", "cat": v["cat"], "aspect": v.get("aspect") or v["cat"],
                        "spec": v.get("spec"), "words": tuple((v.get("spec") or {}).get("words") or v["res"].get("words") or ()),
                        "neg_pct": neg})
    return out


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
    build_unknown: bool = True,
) -> dict:
    """
    제품 평가 요약 — 그 제품 리뷰만
    - 7개 밖 기준 (11-30): outside_criteria 한 길. 처음 보는 기준은 build_unknown이면 기준 만들기 도구를 부름
      (에이전트는 False로 부르고, 남은 기준은 data.pending_criteria로 알려 줌)
    - 조건 사다리: 피부타입+피부톤 → 피부타입 → 전체 (리뷰 10건 미만이면 한 칸 넓힘), 어느 조건인지 밝힘
    - 숫자: 기준별 언급 수 · 긍정률 (전체 사용자 기준). 원하는 기준 먼저
    - asked_now=True (이번 질문에서 기준을 물음): 그 기준 숫자를 맨 위에 크게
    - asked_now=False (앞에서 이어 쓴 기준 / 기준 없음): 숫자 순서만 (언급 많은 4칸)
    - 근거 리뷰 (11-30): 성적표 칸마다 그 칸을 만든 라벨의 리뷰 (graph/evidence.py). 임베딩 · 유사도 검색 없음
      LLM이 읽는 리뷰 = 화면에 있는 근거 리뷰(보이는 것 + 더 보기)와 같음
    """
    from rag.retriever import count_reviews
    from graph.needs_lexicon import NEEDS_BY_KEY, NEEDS, other_category
    from graph.prompts import SummaryWriteResult, SUMMARY_WRITE_SYSTEM, SUMMARY_WRITE_HUMAN
    from graph.llm import get_llm

    needs = [n for n in (needs or []) if n in NEEDS_BY_KEY]
    other_needs = list(other_needs or [])
    meta = product_meta(goods_no)

    from graph.events import start, done
    sid = start("🔎", f"{meta['name']} 리뷰를 모으는 중…")
    # 조건 사다리
    ladder, counts, level = summary_level(goods_no, skin_type, skin_tone)
    st, tn, cond_label = level
    n_level = dict(counts)[cond_label]
    condition = f"{cond_label} 리뷰 {n_level}건으로 요약했어요"
    widened = [lab for lab, n in counts if lab != cond_label]
    if widened:
        condition = (f"{widened[0]} 리뷰가 {dict(counts)[widened[0]]}건뿐이라 "
                     f"{cond_label} 리뷰 {n_level}건으로 넓혀서 요약했어요")

    # 7개 밖 기준을 이번에 물었으면: 하나의 길 (11-30) — 저장된 기준은 필터 → 판별 → 셈, 처음 보는 기준은 기준 만들기
    instant = {}
    not_toneup_note = ""
    oc = {"items": {}, "notices": [], "pending": [], "to_needs": [], "skipped": [], "built": []}
    if asked_now:
        from rag.products import is_toneup_product
        oc = outside_criteria(other_needs, [goods_no], question, build_unknown)
        for n in oc["to_needs"]:
            if n not in needs:
                needs.append(n)
        for raw, v in oc["items"].items():
            if v["cat"] == "톤업" and not v["ai"] and not is_toneup_product(goods_no):
                not_toneup_note = f"{josa(meta['name'], '은/는')} 톤업 제품이 아니에요. 톤업은 판정하지 않았어요."
                continue
            instant[raw] = {**v, "res": run_instant(v["cat"], [goods_no], v["aspect"], v["spec"])}
    focus_needs = needs if asked_now else []

    # 숫자 (전체 사용자 기준): 원하는 기준 먼저, 나머지는 언급 많은 순
    rest = [m for m in (metric(goods_no, x.key) for x in NEEDS) if x_not_in(m, needs) and m["pos"] is not None]
    rest.sort(key=lambda m: -m["mention"])
    focus_metrics = [metric(goods_no, n) for n in needs]
    for raw, v in instant.items():
        from rag.instant import metric_of
        m = metric_of(v["res"]["per_goods"], goods_no, v["cat"], v.get("spec"))
        m["ai"] = v.get("ai", False)
        if SHOW_TONE_GROUP_NUMBERS and v["cat"] == "톤업" and skin_tone:
            m["tone_text"], m["tone_note"] = tone_text(v["res"]["per_goods"], goods_no, skin_tone)
        focus_metrics.append(m)
    stats = focus_metrics + rest

    # 근거 리뷰 (11-30): 성적표 칸마다 그 칸을 만든 리뷰 — 조건 사다리는 요약 조건부터
    from graph import evidence
    ev, crit = summary_evidence(goods_no, ladder, cond_label, focus_needs,
                                {v["cat"]: {**v["res"]["per_goods"][goods_no], "aspect": v["aspect"] or v["cat"],
                                            "spec": v["spec"], "words": tuple(v["res"].get("words") or ())}
                                 for v in instant.values()}, stats)
    ev_labels = {c["key"]: c["label"] for c in crit}
    docs = evidence.to_docs(ev, ev_labels)
    ev_rows = {r["key"]: r for r in ev["rows"]}
    # 12-01: 좋은 점 · 아쉬운 점은 코드가 DB 라벨로 고른 리뷰 인용 (요약 조건 사다리, 물은 기준이 있어도 다른 기준 리뷰까지)
    qp = evidence.pick_quotes(goods_no, ladder[[x[2] for x in ladder].index(cond_label):],
                              quote_criteria(focus_metrics, rest, instant))

    done(sid, "🔎", f"{meta['name']} · {cond_label} 리뷰 {len(docs)}건 확인")
    from graph import summary_prompts as _SPo
    _ai_on = _SPo.ai_overall_on()          # 12-01: 운영에서는 꺼짐 (LLM 호출 없음)
    sid = start("✍️", f"{meta['name'].split()[0]} 리뷰를 요약하는 중…") if _ai_on else None
    # LLM 요약 1번
    # 리뷰 전체 (길면 물은 기준을 말한 부분 앞뒤)
    from graph.review_text import words_for, excerpt
    sum_words = words_for(list(focus_needs) + [v["cat"] for v in instant.values() if not v.get("ai")]
                          or [c["key"] for c in crit if c["kind"] == "stat"]) \
        + tuple(w for v in instant.values() if v.get("ai") for w in (v["spec"] or {}).get("words", []))
    reviews_txt = "\n".join(
        f"- [{d.metadata.get('aspect_label') or ('평점 ' + str(d.metadata.get('score')))}] {excerpt(d.page_content, sum_words)}"
        for d in docs
    )
    focus_txt = ", ".join([NEEDS_BY_KEY[n].label for n in focus_needs] + [v["cat"] for v in instant.values()]) \
        or ", ".join(other_needs if asked_now else []) or "없음"
    # 7개 밖 기준만 물었는데 모두 언급 5건 미만이면 요약하지 않음 — 숫자 없이 필터에 걸린 리뷰만 (11-30)
    skip_llm = bool(instant) and not focus_needs and all(
        v["res"]["per_goods"][goods_no]["mention"] < MIN_MENTION for v in instant.values())
    summary_prompt_ref = ""
    praise_reasons, complaint_reasons, pros_items = [], [], []
    try:
        if skip_llm:
            raise _SkipSummary
        if not _ai_on:
            raise _AiOff

        # 11-30 (가): 버전 관리 프롬프트 (graph/summary_prompts, LangSmith) — v2는 기준별 칭찬 · 불만 숫자를 같이 줌
        from graph import summary_prompts as SP
        sp, summary_prompt_ref = SP.get_prompt()
        sv = {"name": meta["name"], "question": question, "focus": focus_txt, "condition": condition,
              "reviews": reviews_txt or "(리뷰 없음)", "numbers": SP.numbers_text(focus_metrics + rest[:4]),
              # v4 (12-01): 코드 판정 첫 문장을 입력에 — AI 글이 판정과 어긋나지 않게 (아래 lead와 같은 함수 · 같은 입력)
              "lead": lead_sentence(focus_metrics if asked_now and focus_metrics else [m for m in rest if m["pos"] is not None][:1])
              or "(판정 없음 — 언급이 적음)"}
        # v5 (12-01): 숫자 대신 코드가 고른 두 목록 (불만 30% 미만 / 이상)
        sv["allowed_pros"], sv["must_cons"] = SP.criteria_lists(focus_metrics + rest[:4])
        # v6 (12-01): 총평만 — 좋은 점 · 아쉬운 점 인용 리뷰도 [기준 칭찬/불만] 표시로 같이 읽힘
        _ids = {d.metadata.get("id") for d in docs}
        _extra = [f"- [{it['label']} {'칭찬' if it['sentiment'] == 'positive' else '불만'}] {excerpt(it['_content'], sum_words)}"
                  for it in qp["pros"] + qp["cons"] if it["id"] not in _ids]
        sv["reviews"] = "\n".join(x for x in (reviews_txt, *_extra) if x) or "(리뷰 없음)"
        w: SummaryWriteResult = get_llm().with_structured_output(SP.result_model(SP.current_tag())).invoke(
            sp.format_messages(**{k: v for k, v in sv.items() if k in sp.input_variables}))
        if not hasattr(w, "pros"):            # v6 (12-01): AI는 총평만 — focus · pros · cons는 코드
            focus_line, pros, cons, others, overall = "", [], [], "", w.overall
        elif hasattr(w, "praise_reasons"):      # v5: 두 칸을 코드가 이음 · pros는 {criterion, reason}
            praise_reasons, complaint_reasons = list(w.praise_reasons), list(w.complaint_reasons)
            focus_line = SP.join_focus(praise_reasons, complaint_reasons)
            pros_items = [i.model_dump() for i in w.pros]
            pros = [i.reason for i in w.pros]            # 화면(확정 디자인)은 글 목록을 씀
            cons, others, overall = w.cons, w.others, w.overall
        else:
            focus_line, pros, cons, others, overall = w.focus, w.pros, w.cons, w.others, w.overall
        summary_status = "ok"
    except _SkipSummary:
        focus_line, pros, cons, others, overall = "", [], [], "", ""
        summary_status = "skipped"
    except _AiOff:
        focus_line, pros, cons, others, overall = "", [], [], "", ""
        summary_status = "off"
    except Exception:
        # 11-30 사용자 결정: 실패하면 AI 글을 만들지 않음 (실패 문장을 'AI 작성'처럼 보이지 않게) — 상태 값으로 화면 · 글이 가름
        focus_line, pros, cons, others, overall = "", [], [], "", ""
        summary_status = "failed"

    from graph import summary_prompts as _SP
    # 요약을 건너뛴 경우(7개 밖 기준만 물었는데 언급 5건 미만)는 11-30 결정대로 필터에 걸린 리뷰만 — 인용도 안 냄
    quotes_by_code = _SP.current_tag() not in ("v1", "v2", "v3", "v4", "v5") and summary_status != "skipped"
    if quotes_by_code:      # 12-01: 좋은 점 · 아쉬운 점 = 코드가 고른 리뷰 인용 (화면이 쓰는 글 목록 칸 그대로 · 원본은 pros_items · cons_items)
        pros = [evidence.quote_line(it) for it in qp["pros"]]
        cons = [evidence.quote_line(it) for it in qp["cons"]]
        pros_items = [{k: v for k, v in it.items() if not k.startswith("_")} for it in qp["pros"]]
    cons_items = [{k: v for k, v in it.items() if not k.startswith("_")} for it in qp["cons"]] if quotes_by_code else []
    if sid is not None:
        done(sid, "✍️", "리뷰 요약 완료")
    # 11-30: 총평 첫 문장은 코드 (물은 기준 → 그 기준들, 없으면 가장 많이 말한 기준)
    lead = lead_sentence(focus_metrics if asked_now and focus_metrics else [m for m in rest if m["pos"] is not None][:1])
    notices = []
    # 답 맨 위: 숫자가 어디서 왔는지 (11-30) — 1층 "리뷰 ○건을 세어 낸 숫자", 2층 "판별해 세어 낸"(instant_notice),
    #   3층 "집계하지 않은 기준 · 관련 리뷰 ○건 요약"(숫자 없음), 제품 정보면 "리뷰로 판단할 수 없어요"
    for m in focus_metrics:      # 표시 2종 (11-30): 7개 = 미리 센 숫자
        if not m.get("instant") and asked_now:
            notices.append(f"{josa(m['label'], '은/는', True)} 미리 센 숫자예요 (언급 리뷰 {m['mention']:,}건).")
    notices += oc["notices"]
    notices += [f"{josa(o, '은/는', True)} 아직 세지 못했어요 (처음 보는 기준이에요)." for o in oc["pending"]]
    if skin_type_note:
        notices.append(skin_type_note)
    if needs and not asked_now:
        notices.append("앞에서 말씀하신 " + ", ".join(f"'{NEEDS_BY_KEY[n].label}'" for n in needs)
                       + " 기준 숫자를 먼저 보여 드려요. 리뷰는 그 기준으로 거르지 않았어요.")
    for raw, v in instant.items():
        mention = v["res"]["per_goods"][goods_no]["mention"]
        if mention < MIN_MENTION:
            notices.append(few_mention_notice(v["cat"], mention, v.get("ai", False),
                                              v["res"]["per_goods"][goods_no].get("word_reviews", 0)))
        else:
            notices.append(instant_notice(raw, v["cat"], v["res"], v.get("ai", False)))
        for m in focus_metrics:
            if m.get("tone_note"):
                notices.append(m["tone_note"])
    if not_toneup_note:
        notices.append(not_toneup_note)
    rest_other = [o for o in other_needs if o not in instant and o not in oc["skipped"] and o not in oc["pending"]
                  and not any(o == b["raw"] for b in oc["built"])
                  and not (not_toneup_note and other_category(o) == "톤업")]
    if rest_other and asked_now and not focus_needs and not instant:
        notices += other_need_notices(rest_other)
    elif rest_other:
        notices += other_need_notices(rest_other)
    # 사다리: 요약 조건 칸에서 모자란 기준 칸만 넓혀 채웠으면 밝힘 (11-30, 비교와 같은 문구)
    if len(ladder) > 1 and any(d.metadata.get("level") not in (cond_label, "필터에 걸린 리뷰 전부") for d in docs):
        notices.append(f"{cond_label} 리뷰가 모자란 칸은 더 넓은 조건의 리뷰로 채웠어요 (리뷰마다 쓴 사람의 피부타입을 붙였어요).")
    if len(docs) < 3 and not instant:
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
    if lead:      # 12-01: 코드 판정 문장은 그 기준 숫자 바로 위(맨 위) — AI 글보다 먼저
        lines += [f"**{lead}**", ""]
    if focus_metrics and (asked_now or instant):
        for m in focus_metrics:
            lines.append(f"### {metric_text(m)}")
            if m["need"] in ev_rows:
                lines += evidence.markdown_rows(ev_rows[m["need"]])
        if rest:
            lines.append("> 다른 기준: " + " · ".join(metric_text(m) for m in rest[:4]))
    else:
        for m in stats[:4]:
            lines.append(f"- {metric_text(m)}")
            if m["need"] in ev_rows:
                lines += evidence.markdown_rows(ev_rows[m["need"]])
    lines.append("> 숫자 = 그 기준을 말한 리뷰 중 칭찬 · 불만 비율과 건수 (전체 사용자 기준). 7개 기준은 미리 센 숫자")
    lines.append("")
    if focus_line and focus_txt != "없음":
        lines.append(f"**{focus_txt}**: {focus_line}")
        lines.append("")
    if quotes_by_code:      # 12-01: 리뷰 인용 (코드) — AI 실패여도 냄
        if pros:
            lines.append("### 👍 좋은 점 (리뷰 인용)")
            lines += [f"- {p}" for p in pros]
        if cons:
            lines.append("### 👎 아쉬운 점 (리뷰 인용)")
            lines += [f"- {c}" for c in cons]
    if summary_status == "ok" and not quotes_by_code:     # v5까지: AI가 쓴 좋은 점 · 아쉬운 점
        lines.append("### 👍 좋은 점")
        lines += [f"- {p}" for p in pros] or ["- (정리하지 못했어요)"]
        lines.append("### 👎 아쉬운 점")
        lines += [f"- {c}" for c in cons] or ["- 눈에 띄는 단점은 적어요"]
    if summary_status == "ok":
        if others and focus_txt != "없음":
            lines.append(f"\n그 밖에: {others}")
        lines.append(f"\n> 💬 {overall} · AI 작성")
    tail = evidence.markdown_tail(ev, ev_labels)
    if tail:
        lines += ["", "### 🧾 근거 리뷰"] + tail

    suggest = [f"{josa(meta['name'], '이랑/랑')} 다른 제품 비교해줘"]   # 추천 버튼은 뺌 (11-28 추천 기능 제거)
    if "톤업" in meta["name"] and not needs and not other_needs:
        suggest.insert(0, "톤업 효과는 어때요?")
    return {
        "status": "ok",
        "data": {
            "tool": "summarize", "goods_no": goods_no, "name": meta["name"], "rating": meta["rating"],
            "review_count": meta["review_count"], "recent_note": meta["recent_note"], "image": meta.get("image"), "condition": condition,
            # 화면 '리뷰 N건 분석' (11-30): 숫자는 전체 사용자 기준이라 그 제품의 수집 리뷰 전부 = 사다리의 가장 넓은 칸
            "analyzed": max(dict(counts).values()) if counts else n_level,
            "stats": stats, "focus": [m["need"] for m in focus_metrics] if asked_now else [],
            "criteria_built": oc["built"], "pending_criteria": oc["pending"], "summarized": not skip_llm,
            "instant": {raw: {"cat": v["cat"], "reviews": v["res"]["reviews"], "judged_now": v["res"]["judged_now"],
                              "seconds": v["res"]["seconds"]} for raw, v in instant.items()},
            "focus_line": focus_line, "pros": pros, "cons": cons, "others": others, "overall": overall,
            "praise_reasons": praise_reasons, "complaint_reasons": complaint_reasons, "pros_items": pros_items,   # v5 (12-01)
            "cons_items": cons_items, "quotes_by_code": quotes_by_code,      # v6 (12-01): 좋은 점 · 아쉬운 점 = 코드 인용
            "quote_lists": {"ok": qp["ok"], "must": qp["must"], "excluded": qp["excluded"]},
            "summary_status": summary_status,
            "lead": lead,      # 총평 첫 문장 (코드, AI 글 아님)
            "summary_prompt_ref": summary_prompt_ref,
            "summary_prompt_local": _summary_local_ref(),      # 12-01: 저장소 글의 태그 · 해시 (실행 결과를 저장소 글자와 잇기)      # ok | skipped(LLM 안 부름) | failed — 화면 AI 상자는 ok일 때만
            "suggest": suggest, "docs": docs, "evidence": evidence.public(ev),
            "memo": {"goods_no": goods_no, "name": meta["name"]},
            "say": f"{meta['name']} 리뷰를 정리해 봤어요.",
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
