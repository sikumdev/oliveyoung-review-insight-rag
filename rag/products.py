"""
rag/products.py
제품 이름 → 제품 확정 (3단계)

이전: resolve_goods_no가 여러 제품에 걸리면 첫 번째 것을 조용히 썼다 (달바 3개, 라운드랩 2개, 비플레인 2개, 넘버즈인 2개)
지금: {"status": "ok" | "ambiguous" | "not_found", ...}를 돌려주고, 모호하면 부르는 쪽이 후보를 보여 주고 되묻는다

규칙
  1. 제품 코드 형식(A + 14자리) → 그대로
  2. 공백을 지운 이름에 질문의 이름이 통째로 들어 있는 제품
  3. 없으면 단어별로 모두 들어 있는 제품 (불용어 제외)
  4. 여러 개면:
     - 사용자가 브랜드 말고도 단어를 더 말했고(예: "라운드랩 수분 선크림"), 후보를 가르는 단어(예: "톤업")를
       말하지 않았으며, 그 단어가 없는 후보가 하나뿐이면 → 그 후보 (기본 제품)
     - 그 밖에는 ambiguous (후보 목록)
  5. 하나도 없으면 not_found + 비슷한 이름 후보 (LLM 일반 지식으로 답하지 않음)
"""

from graph.josa import josa
import difflib
import re

from rag.retriever import load_review_summary

# 이름 대조에서 뺄 말 (제품 종류 · 요청 말)
STOPWORDS = {"선크림", "선세럼", "선크", "선", "크림", "세럼", "스틱", "해줘", "추천", "제품", "거", "것", "어때", "비교"}


def _compact(t: str) -> str:
    return "".join(ch for ch in (t or "").lower() if ch.isalnum())


def catalog() -> dict[str, dict]:
    """{goods_no: {name(표시 이름), full, compact, tokens, reviews}}"""
    from graph.tools import display_name
    out = {}
    for g, v in load_review_summary().items():
        name = display_name(v.get("goods_name", g))
        out[g] = {
            "goods_no": g,
            "name": name,
            "full": v.get("goods_name", g),
            "compact": _compact(name),
            "tokens": name.split(),
            "reviews": (v.get("metadata") or {}).get("stat_review_count", 0) or 0,
        }
    return out


def _tokens(query: str) -> list[str]:
    q = re.sub(r"(이랑|랑|하고|와|과|은|는|이|가|을|를|의|도|요)$", "", query.strip())
    return [w for w in re.split(r"\s+", q) if w and w not in STOPWORDS]


def choice_label(goods_no: str, group: list[str]) -> str:
    """되묻기 버튼 이름: 브랜드와 끝의 '선크림'을 뺀 부분 ('달바 핑크 톤업 선크림' → '핑크 톤업')"""
    cat = catalog()
    toks = cat[goods_no]["tokens"][:]
    brands = {cat[g]["tokens"][0] for g in group}
    if len(brands) == 1 and len(toks) > 1:
        toks = toks[1:]
    while len(toks) > 1 and toks[-1] in ("선크림", "선세럼", "선", "크림"):
        toks = toks[:-1]
    return " ".join(toks)


def resolve_product(query: str, within: list[str] | None = None) -> dict:
    """
    이름 → {"status": "ok", "goods_no", "name"}
          | {"status": "ambiguous", "query", "candidates": [{goods_no, name, label}]}
          | {"status": "not_found", "query", "similar": [이름]}
    within: 후보 안에서만 찾기 (되묻기 답 "퍼플" 처리)
    """
    cat = catalog()
    pool = {g: cat[g] for g in (within or cat) if g in cat}
    q = (query or "").strip()
    if re.fullmatch(r"A\d{12}", q) and q in cat:
        return {"status": "ok", "goods_no": q, "name": cat[q]["name"]}
    cq = _compact(q)
    toks = _tokens(q)
    hits = [g for g, c in pool.items() if cq and cq in c["compact"]] if cq else []
    if not hits and toks:
        hits = [g for g, c in pool.items() if all(_compact(t) in c["compact"] for t in toks)]
    if len(hits) == 1:
        return {"status": "ok", "goods_no": hits[0], "name": cat[hits[0]]["name"]}
    if len(hits) > 1:
        # 후보를 가르는 단어 (모든 후보에 있지는 않은 단어)
        common = set.intersection(*(set(cat[g]["tokens"]) for g in hits))
        distinct = {g: set(cat[g]["tokens"]) - common for g in hits}
        said_distinct = any(_compact(t) in {_compact(x) for x in distinct[g]} for g in hits for t in toks)
        base = [g for g in hits if not distinct[g]]
        if len(toks) >= 2 and not said_distinct and len(base) == 1:
            return {"status": "ok", "goods_no": base[0], "name": cat[base[0]]["name"]}
        hits.sort(key=lambda g: -cat[g]["reviews"])
        return {
            "status": "ambiguous", "query": q,
            "candidates": [{"goods_no": g, "name": cat[g]["name"], "label": choice_label(g, hits)} for g in hits],
        }
    # 없음 → 비슷한 이름 (브랜드·이름 단어가 비슷한 것만, 없으면 빈 목록)
    key = _compact("".join(toks)) or cq

    def sim(c):
        whole = difflib.SequenceMatcher(None, key, c["compact"]).ratio()
        word = max((difflib.SequenceMatcher(None, _compact(t), _compact(w)).ratio()
                    for t in toks for w in c["tokens"]), default=0)
        return max(whole, word)
    scored = sorted(((sim(c), c["name"]) for c in pool.values()), reverse=True)
    return {"status": "not_found", "query": q, "similar": [n for sc, n in scored[:3] if sc >= 0.6]}


def most_reviewed(goods_nos: list[str]) -> str:
    """모호한데 답이 '모름'/빈 값이면: 올리브영 리뷰 수가 가장 많은 제품"""
    cat = catalog()
    return max(goods_nos, key=lambda g: cat.get(g, {}).get("reviews", 0))


def ask_ambiguous_question(items: list[dict]) -> str:
    """'달바는 핑크 톤업 / 그린 톤업 / 퍼플 톤업 중 어떤 건가요?' (여러 개면 한 질문에)"""
    parts = []
    for it in items:
        labels = " / ".join(c["label"] for c in it["candidates"])
        q = " ".join(w for w in it["query"].split() if w not in ("선크림", "썬크림", "선세럼", "제품")) or it["query"]
        parts.append(f"{josa(q, '은/는', True)} {labels} 중 어떤 건가요?")
    return " ".join(parts)


# ── 톤업 제품 (제품 정보로 정함: 제품 이름 + 이름 앞 분류 태그) ───────────────
# 톤업을 기준으로 물으면 이 제품들 안에서만 순위 · 판정 (리뷰 판별로 정하지 않음 —
# "톤업 그런 거 없이 좋아요" 같은 리뷰가 톤업 긍정으로 잡혀 톤업 제품이 아닌 풀리 · 로벡틴이 상위에 들었음, 11-27)
TONEUP_RE = re.compile(r"톤업|토닝|톤보정|CC\s*선크림")


def is_toneup_product(goods_no: str) -> bool:
    item = load_review_summary().get(goods_no, {})
    return bool(TONEUP_RE.search(item.get("goods_name", "")))


def toneup_goods() -> list[str]:
    return [g for g in load_review_summary() if is_toneup_product(g)]
