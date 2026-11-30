"""
graph/evidence.py
제품 평가 요약의 근거 리뷰 (11-30 사용자 결정)

전에는 "질문과 비슷한 리뷰"(임베딩 유사도)를 골라 LLM에 줬다. "닥터지 어때?"처럼 내용이 없는 질문에서는
사실상 아무 리뷰나 뽑혔고, 화면 숫자와 LLM이 읽은 리뷰가 따로 놀았다(고른 리뷰가 화면에 안 보여 드러나지 않았음).
지금은 성적표의 칸마다 그 칸을 만든 라벨의 리뷰를 근거로 붙인다. 임베딩 · LLM 호출 없음 (DB 조회만).

  기준을 안 물음 (mode "default")
    성적표 칸(언급 많은 기준 4개)마다: 보이는 것 1개(칭찬 · 불만 중 많은 쪽)
                                     + 더 보기: 실제 비율대로 몇 개 더 (보이는 것 포함 기준당 최대 DEFAULT_PER)
    별점 3점 이하: 보이는 것 LOW_VISIBLE개 + 더 보기 (합쳐서 최대 LOW_MAX)
  기준을 물음 (mode "asked") — 미리 집계한 기준 · 즉석 판별 기준 똑같이
    기준마다: 칭찬 1~2 + 불만 1~2 보이게, 나머지 더 보기. 합쳐서 ASKED_TOTAL 안에서 칭찬 : 불만은 실제 비율대로
    (불만 · 칭찬이 실제로 있으면 비율로 0이 나와도 1개는 둠)
    7개 밖 기준인데 언급(칭찬 + 불만)이 5건 미만: 숫자 없음 + 필터(단어)에 걸린 리뷰 전부를 그대로 (row.rare, 11-30 문턱 하나)
  조건 사다리: 요약 조건(피부타입+피부톤 → 피부타입 → 전체)에서 고르고, 모자라면 다음 칸으로 넓혀 채움
              (리뷰마다 쓴 사람의 피부타입 · 피부톤을 같이 붙임)
  같은 표시 안의 순서: 기준 단어가 든 문장이 있고 → 그 문장이 짧고(10~80자) → 최근 것
  인용: 원문에 있고 기준 단어가 든 문장 (graph/review_text.check_quote 통과한 것만). 없으면 인용 없이 리뷰 앞부분
  LLM이 읽는 리뷰 = 여기서 고른 리뷰 전부(보이는 것 + 더 보기) = 화면에 있는 리뷰
"""
import re

from graph.review_text import words_for, check_quote, mentions, QUOTE_MIN
from graph.needs import compact

CAND = 60            # 한 묶음(기준 × 칭찬/불만 × 사다리 칸)에서 순서를 매길 후보 수 (최신순)
DEFAULT_PER = 4      # 기준 안 물음: 기준당 최대 (보이는 1개 포함)
LOW_VISIBLE = 2      # 별점 3점 이하: 보이는 수
LOW_MAX = 5          # 별점 3점 이하: 보이는 것 + 더 보기 합
ASKED_TOTAL = 12     # 기준 물음: 기준 전부 합쳐서 (= 예전 SUMMARY_LABELED_K)
ASKED_MIN_PER = 4    # 기준이 많아도 기준당 이만큼은
LOW_SCORE = 3

SENT_WORD = {"positive": "칭찬", "negative": "불만"}
_SPLIT = re.compile(r"(?<=[.!?~…])\s*|\n+|(?<=[요다죠네음함됨듯ㅎㅋㅠ])\s+")


def _q(sql, params):
    from rag.retriever import get_conn
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        conn.close()


def _who(st: str, tn: str) -> str:
    from rag.retriever import SKIN_TYPE_NAME, SKIN_TONE_NAME
    return " · ".join(x for x in (SKIN_TYPE_NAME.get(st or "", ""), SKIN_TONE_NAME.get(tn or "", "")) if x)


def best_quote(text: str, words: tuple) -> str:
    """
    기준 단어가 든 문장 (check_quote 통과한 것만). 없으면 ''
    고르는 순서: 앞쪽 단어(그 기준의 대표 단어 — '자극' · '순하'가 '민감'보다 앞)가 든 문장 → 짧은 문장
    ('민감' · '예민'처럼 피부 소개에도 쓰는 단어만 든 문장이 먼저 뽑히지 않게)
    """
    sents = [s.strip() for s in _SPLIT.split(" ".join((text or "").split())) if s and s.strip()]
    hits = [s for s in sents if len(compact(s)) >= QUOTE_MIN and (not words or mentions(s, words))]
    def first_word(x):
        c = compact(x)
        return min((i for i, w in enumerate(words) if w in c), default=len(words))
    for s in sorted(hits, key=lambda x: (first_word(x), len(x))):
        q = check_quote(s, [text], words)
        if q:
            return q
    return ""


def _rank_key(r: dict):
    """정렬 키 (작을수록 먼저). 최근 순은 _rank에서 먼저 정렬해 두고 안정 정렬로 유지 (created_at은 문자열 · 날짜 둘 다 옴)"""
    q = r["quote"]
    return (q == "", 0 if 10 <= len(q) <= 80 else 1)


def _rank(rows: list[dict], first=None) -> list[dict]:
    rows = sorted(rows, key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return sorted(rows, key=lambda r: ((first(r),) if first else ()) + _rank_key(r))


# ── 후보 조회 (사다리 한 칸) ───────────────────────────────────────────────────
_BASE = "r.id::text AS id, r.content, r.score, r.skin_type, r.skin_tone, r.created_at"


def _stat_rows(goods_no, col, sentiment, st, tn, exclude):
    where, params = ["r.goods_no = %s", f"r.{col} = %s"], [goods_no, sentiment]
    if st:
        where.append("r.skin_type = %s"); params.append(st)
    if tn:
        where.append("r.skin_tone = %s"); params.append(tn)
    if exclude:
        where.append("NOT (r.id::text = ANY(%s))"); params.append(list(exclude))
    return _q(f"SELECT {_BASE} FROM reviews r WHERE {' AND '.join(where)} ORDER BY r.created_at DESC LIMIT {CAND}", params)


def _instant_rows(goods_no, cat, sentiment, st, tn, exclude, aspect=""):
    from rag.instant import TONE_GROUPS, TONE_TO_GROUP
    from rag.retriever import SKIN_TONE_NAME
    where, params = ["x.aspect = %s", "x.sentiment = %s", "r.goods_no = %s"], [aspect or cat, sentiment, goods_no]
    if st:
        where.append("r.skin_type = %s"); params.append(st)
    if tn:
        # 톤업은 피부톤 묶음(쿨 · 웜 · 뉴트럴)으로 — 예전 요약과 같음. 다른 기준은 피부톤 그대로
        codes = TONE_GROUPS.get(TONE_TO_GROUP.get(SKIN_TONE_NAME.get(tn, ""), ""), ()) if cat == "톤업" else (tn,)
        where.append("r.skin_tone = ANY(%s)"); params.append(list(codes or (tn,)))
    if exclude:
        where.append("NOT (r.id::text = ANY(%s))"); params.append(list(exclude))
    return _q(f"""SELECT {_BASE} FROM review_aspects_extra x JOIN reviews r ON r.id::text = x.review_id
                  WHERE {' AND '.join(where)} ORDER BY r.created_at DESC LIMIT {CAND}""", params)


def _low_rows(goods_no, st, tn, exclude):
    from graph.needs_lexicon import NEEDS
    cols = ", ".join(f"r.{n.stat} AS lab_{n.key}" for n in NEEDS)
    where, params = ["r.goods_no = %s", f"r.score <= {LOW_SCORE}"], [goods_no]
    if st:
        where.append("r.skin_type = %s"); params.append(st)
    if tn:
        where.append("r.skin_tone = %s"); params.append(tn)
    if exclude:
        where.append("NOT (r.id::text = ANY(%s))"); params.append(list(exclude))
    return _q(f"SELECT {_BASE}, {cols} FROM reviews r WHERE {' AND '.join(where)} "
              f"ORDER BY r.created_at DESC LIMIT {CAND}", params)


def _ev(r: dict, crit: str, sentiment: str | None, quote: str, rung_label: str) -> dict:
    return {"id": r["id"], "criterion": crit, "sentiment": sentiment, "score": r["score"], "quote": quote,
            "who": _who(r.get("skin_type"), r.get("skin_tone")), "level": rung_label,
            "date": str(r.get("created_at") or "")[:10],
            "_content": r["content"], "_created": r.get("created_at"),
            "_st": r.get("skin_type") or "", "_tn": r.get("skin_tone") or ""}


def _fill(fetch, k: int, words: tuple, rungs: list, seen: set, crit: str, sentiment: str | None) -> list[dict]:
    """사다리 칸을 차례로 보며 k개까지 (칸 안에서는 _rank_key 순)"""
    out = []
    for st, tn, label in rungs:
        if len(out) >= k:
            break
        rows = fetch(st, tn, tuple(seen))
        for r in rows:
            r["quote"] = best_quote(r["content"], words)
        rows = _rank(rows)
        for r in rows[: k - len(out)]:
            seen.add(r["id"])
            out.append(_ev(r, crit, sentiment, r["quote"], label))
    return out


def _split_counts(total: int, pos: int, neg: int) -> tuple[int, int]:
    """total개를 칭찬 : 불만 실제 비율대로 (있는 쪽은 최소 1개)"""
    if pos + neg == 0:
        return 0, 0
    n_pos = round(total * pos / (pos + neg))
    n_neg = total - n_pos
    if neg and n_neg == 0:
        n_pos, n_neg = total - 1, 1
    if pos and n_pos == 0:
        n_pos, n_neg = 1, total - 1
    return min(n_pos, pos), min(n_neg, neg)


def _visible_n(n: int) -> int:
    return 0 if n == 0 else (2 if n >= 3 else 1)


def pick(goods_no: str, rungs: list, criteria: list[dict], asked: bool, low: bool) -> dict:
    """
    criteria: [{"key", "label", "kind": "stat"|"instant", "col"(stat) | "cat"(instant),
                "pos": 칭찬 수 또는 긍정 비율의 분자, "neg": 불만 수, "rare": 언급 5건 미만 (MIN_MENTION)}]
    rungs: 요약 조건부터 시작하는 사다리 [(피부타입 코드, 피부톤 코드, 설명)]
    → {"mode", "rows": [{key, label, kind, rare, visible: [ev], more: [ev]}], "low": {visible, more}}
    """
    seen: set = set()
    rows = []
    per = DEFAULT_PER if not asked else max(ASKED_TOTAL // max(len(criteria), 1), ASKED_MIN_PER)
    for c in criteria:
        words = tuple(c.get("words") or ()) if c.get("spec") else words_for([c["key"] if c["kind"] == "stat" else c["cat"]])
        if c["kind"] == "stat":
            def fetch(sent, col=c["col"]):
                return lambda st, tn, ex: _stat_rows(goods_no, col, sent, st, tn, ex)
        else:
            def fetch(sent, cat=c["cat"], asp=c.get("aspect") or c["cat"]):
                return lambda st, tn, ex: _instant_rows(goods_no, cat, sent, st, tn, ex, aspect=asp)
        row = {"key": c["key"], "label": c["label"], "kind": c["kind"], "rare": bool(c.get("rare")),
               "visible": [], "more": []}
        if c.get("rare"):
            # 언급 5건 미만: 숫자 없이 필터에 걸린 리뷰를 그대로 (라벨이 있으면 칭찬/불만 표시)
            from rag.instant import matching_reviews
            asp = c.get("aspect") or c["cat"]
            ids = [r["id"] for r in matching_reviews(asp, [goods_no], spec=c.get("spec"))]
            if ids:
                got = _q(f"""SELECT {_BASE}, x.sentiment FROM reviews r LEFT JOIN review_aspects_extra x
                             ON x.review_id = r.id::text AND x.aspect = %s WHERE r.id::text = ANY(%s)
                             ORDER BY r.created_at DESC""", (asp, ids))
                for r in got:
                    if r["id"] in seen:
                        continue
                    seen.add(r["id"])
                    s = r["sentiment"] if r.get("sentiment") in SENT_WORD else None
                    row["visible"].append(_ev(r, c["key"], s, best_quote(r["content"], words), "필터에 걸린 리뷰 전부"))
            rows.append(row)
            continue
        if asked:
            n_pos, n_neg = _split_counts(per, c["pos"], c["neg"])
            got = {s: _fill(fetch(s), n, words, rungs, seen, c["key"], s)
                   for s, n in (("positive", n_pos), ("negative", n_neg))}
            for s in ("positive", "negative"):
                v = _visible_n(len(got[s]))
                row["visible"] += got[s][:v]
                row["more"] += got[s][v:]
        else:
            major = "positive" if c["pos"] >= c["neg"] else "negative"
            minor = "negative" if major == "positive" else "positive"
            n_major, n_minor = _split_counts(per, c["pos"], c["neg"]) if major == "positive" else \
                tuple(reversed(_split_counts(per, c["pos"], c["neg"])))
            g_major = _fill(fetch(major), n_major, words, rungs, seen, c["key"], major)
            g_minor = _fill(fetch(minor), n_minor, words, rungs, seen, c["key"], minor)
            if not g_major and g_minor:       # 많은 쪽 리뷰가 이 조건에 하나도 없으면 다른 쪽을 보임
                g_major, g_minor = g_minor, []
            row["visible"] = g_major[:1]
            row["more"] = g_major[1:] + g_minor
        rows.append(row)
    lows = {"visible": [], "more": []}
    if low:
        from graph.needs_lexicon import NEEDS
        out = []
        for st, tn, label in rungs:
            if len(out) >= LOW_MAX:
                break
            cand = _low_rows(goods_no, st, tn, tuple(seen))
            for r in cand:
                # 불만이라고 판별된 기준이 있으면 그 기준 단어가 든 문장을 인용, 없으면 짧은 문장 아무거나
                neg = [n for n in NEEDS if r.get(f"lab_{n.key}") == "negative"]
                r["neg_crit"] = neg[0].key if neg else ""
                r["quote"] = best_quote(r["content"], words_for([neg[0].key])) if neg else ""
                if not r["quote"]:
                    r["quote"] = best_quote(r["content"], ())
            cand = _rank(cand, first=lambda r: r["neg_crit"] == "")
            for r in cand[: LOW_MAX - len(out)]:
                seen.add(r["id"])
                e = _ev(r, r["neg_crit"], "negative" if r["neg_crit"] else None, r["quote"], label)
                out.append(e)
        lows = {"visible": out[:LOW_VISIBLE], "more": out[LOW_VISIBLE:]}
    return {"mode": "asked" if asked else "default", "rows": rows, "low": lows}


def all_items(ev: dict) -> list[dict]:
    """화면에 있는 리뷰 전부 (보이는 것 + 더 보기) — LLM에 줄 리뷰와 같음"""
    out = []
    for row in ev["rows"]:
        out += row["visible"] + row["more"]
    return out + ev["low"]["visible"] + ev["low"]["more"]


def to_docs(ev: dict, labels: dict) -> list:
    """LLM · retrieved_docs용 Document. metadata.aspect_label = '보습 칭찬' · '평점 2' 같은 표시"""
    from langchain_core.documents import Document
    docs = []
    for it in all_items(ev):
        if it["criterion"] and it["sentiment"]:
            lab = f"{labels.get(it['criterion'], it['criterion'])} {SENT_WORD[it['sentiment']]}"
        else:
            lab = ""
        if it["score"] is not None and it["score"] <= LOW_SCORE and it in ev["low"]["visible"] + ev["low"]["more"]:
            lab = f"평점 {it['score']}" + (f" · {lab}" if lab else "")
        docs.append(Document(page_content=it["_content"], metadata={
            "id": it["id"], "score": it["score"], "aspect_label": lab or f"평점 {it['score']}",
            "created_at": it["_created"], "skin_type": it["_st"], "skin_tone": it["_tn"], "level": it["level"]}))
    return docs


def public(ev: dict) -> dict:
    """화면 data용 (원문 · datetime 뺌)"""
    strip = lambda xs: [{k: v for k, v in x.items() if not k.startswith("_")} for x in xs]
    return {"mode": ev["mode"],
            "rows": [{**r, "visible": strip(r["visible"]), "more": strip(r["more"])} for r in ev["rows"]],
            "low": {"visible": strip(ev["low"]["visible"]), "more": strip(ev["low"]["more"])}}


def _line(it: dict, with_label: str = "") -> str:
    mark = {"positive": "👍", "negative": "👎"}.get(it["sentiment"], "·")
    q = it["quote"] or "(기준 문장을 찾지 못한 리뷰)"
    tail = " · ".join(x for x in (it["who"], f"⭐{it['score']}" if it["score"] is not None else "") if x)
    return f"{mark} {with_label}“{q}”" + (f" ({tail})" if tail else "")


def markdown_rows(row: dict) -> list[str]:
    return [f"  - {_line(it)}" for it in row["visible"]]


def markdown_tail(ev: dict, labels: dict) -> list[str]:
    """별점 낮은 리뷰 + 리뷰 더 보기 (Studio용, <details>로 접음)"""
    lines = []
    if ev["low"]["visible"]:
        lines.append("**별점 3점 이하 — 이런 불만도 있었어요**")
        lines += [f"- {_line(it)}" for it in ev["low"]["visible"]]
    more = [(labels.get(r["key"], r["label"]), it) for r in ev["rows"] for it in r["more"]] + \
           [("별점 3점 이하", it) for it in ev["low"]["more"]]
    if more:
        lines.append(f"\n<details><summary>리뷰 더 보기 ({len(more)}개)</summary>\n")
        lines += [f"- {_line(it, f'{lab} · ')}" for lab, it in more]
        lines.append("\n</details>")
    return lines


# ── 비교의 근거 리뷰 (11-30 사용자 결정 — 요약과 같은 원칙) ────────────────────────
CMP_PER = 4      # 줄마다 · 제품마다 (보이는 1 + 더 보기)


def pick_compare(goods_nos: list[str], rows: list[dict], rungs: list) -> dict:
    """
    비교 표의 줄마다 · 제품마다 근거 리뷰 CMP_PER개 — 임베딩 없음 (요약 evidence.pick과 같은 순서 · 사다리)
    rows: 표에 나오는 줄만 [{"axis", "kind": "stat"|"instant"|..., "key", "col"(stat) | "aspect" · "spec" · "words"(instant),
           "verdict", "winner", "counts": {goods_no: (칭찬 수, 불만 수)}, "skip": {goods_no: 이유}}]
      칭찬 : 불만 = 그 제품 그 기준의 실제 비율. 언급 5건 미만(instant)이면 필터에 걸린 리뷰를 그대로 (rare)
      보이는 1개 = 판정을 설명하는 쪽: 이긴 쪽은 칭찬, 진 쪽은 불만(있으면) / 비슷 · 판정하지 않음이면 각 제품의 많은 쪽
    → {"rows": [{"axis", "kind", "by_goods": {g: {"visible", "more", "rare", "skip"}}}], "widened": bool}
    """
    from rag.retriever import MIN_MENTION
    seen: set = set()
    out, widened = [], False
    for r in rows:
        row = {"axis": r["axis"], "kind": r["kind"], "by_goods": {}}
        if r["kind"] not in ("stat", "instant"):
            out.append(row)
            continue
        words = tuple(r.get("words") or ()) if r.get("spec") else words_for([r["key"]])
        for g in goods_nos:
            cell = {"visible": [], "more": [], "rare": False, "skip": r.get("skip", {}).get(g, "")}
            if cell["skip"]:
                row["by_goods"][g] = cell
                continue
            pos, neg = r["counts"].get(g, (0, 0))
            if r["kind"] == "instant" and pos + neg < MIN_MENTION:
                # 언급 5건 미만: 숫자 · 판정 없이 필터에 걸린 리뷰를 그대로 (요약과 같음)
                from rag.instant import matching_reviews
                ids = [x["id"] for x in matching_reviews(r["aspect"], [g], spec=r.get("spec"))]
                got = _q(f"""SELECT {_BASE}, x.sentiment FROM reviews r LEFT JOIN review_aspects_extra x
                             ON x.review_id = r.id::text AND x.aspect = %s WHERE r.id::text = ANY(%s)
                             ORDER BY r.created_at DESC""", (r["aspect"], ids)) if ids else []
                items = []
                for x in got:
                    if x["id"] in seen:
                        continue
                    seen.add(x["id"])
                    s = x["sentiment"] if x.get("sentiment") in SENT_WORD else None
                    items.append(_ev(x, r["key"], s, best_quote(x["content"], words), "필터에 걸린 리뷰 전부"))
                cell.update(visible=items[:1], more=items[1:], rare=True)
                row["by_goods"][g] = cell
                continue
            if r["kind"] == "stat":
                fetch = lambda s, col=r["col"], gg=g: (lambda st, tn, ex: _stat_rows(gg, col, s, st, tn, ex))
            else:
                fetch = lambda s, asp=r["aspect"], gg=g: (lambda st, tn, ex: _instant_rows(gg, asp, s, st, tn, ex, aspect=asp))
            n_pos, n_neg = _split_counts(CMP_PER, pos, neg)
            got = {"positive": _fill(fetch("positive"), n_pos, words, rungs, seen, r["key"], "positive"),
                   "negative": _fill(fetch("negative"), n_neg, words, rungs, seen, r["key"], "negative")}
            # 보이는 1개: 판정을 설명하는 쪽
            if r.get("winner") and r["verdict"] not in ("비슷", "판정하지 않음"):
                want = "positive" if g == r["winner"] else "negative"
            else:
                want = "positive" if pos >= neg else "negative"
            first = got[want][:1] or got["positive" if want == "negative" else "negative"][:1]
            rest = [x for x in got["positive"] + got["negative"] if x not in first]
            cell.update(visible=first, more=rest)
            widened = widened or any(x["level"] != rungs[0][2] for x in first + rest)
            row["by_goods"][g] = cell
        out.append(row)
    return {"rows": out, "widened": widened}


def compare_items(ev: dict) -> list[tuple[str, str, dict]]:
    """(goods_no, 줄 이름, 리뷰) — 화면에 있는 리뷰 전부 (보이는 것 + 더 보기) = LLM에 줄 리뷰"""
    return [(g, row["axis"], it) for row in ev["rows"] for g, cell in row["by_goods"].items()
            for it in cell["visible"] + cell["more"]]


def compare_docs(ev: dict) -> list:
    from langchain_core.documents import Document
    return [Document(page_content=it["_content"], metadata={
        "id": it["id"], "goods_no": g, "score": it["score"], "created_at": it["_created"],
        "skin_type": it["_st"], "skin_tone": it["_tn"], "level": it["level"],
        "aspect_label": f"{axis} {SENT_WORD.get(it['sentiment'], '언급')}"}) for g, axis, it in compare_items(ev)]


def compare_public(ev: dict) -> dict:
    strip = lambda xs: [{k: v for k, v in x.items() if not k.startswith("_")} for x in xs]
    return {"widened": ev["widened"], "rows": [
        {"axis": r["axis"], "kind": r["kind"], "by_goods": {g: {**c, "visible": strip(c["visible"]), "more": strip(c["more"])}
                                                        for g, c in r["by_goods"].items()}} for r in ev["rows"]]}


def compare_markdown(ev: dict, names: dict) -> list[str]:
    """줄마다 제품별 보이는 1개 + 나머지는 <details>로 접음"""
    lines, more = [], []
    for r in ev["rows"]:
        parts = []
        for g, c in r["by_goods"].items():
            if c["skip"]:
                parts.append(f"{names[g]}: {c['skip']}")
            elif c["visible"]:
                parts.append(f"{names[g]} {_line(c['visible'][0])}")
            more += [f"- {r['axis']} · {names[g]} · {_line(it)}" for it in c["more"]]
        if parts:
            lines.append(f"- **{r['axis']}** — " + " / ".join(parts))
    if more:
        lines += [f"\n<details><summary>리뷰 더 보기 ({len(more)}개)</summary>\n"] + more + ["\n</details>"]
    return lines


# ── 좋은 점 · 아쉬운 점 인용 (12-01 사용자 결정 · 시니어 3명 검토) ─────────────────────────────────────
#   AI가 쓰던 pros · cons를 코드가 DB 라벨로 고른 리뷰 인용으로 바꿈 (요약 v5까지 AI는 근거 리뷰가 없는 기준까지 채웠음)
#   - 아쉬운 점: 불만 MUST_NEG % 이상 기준마다 그 기준 negative 라벨 리뷰 인용 1개
#   - 좋은 점: 불만 MUST_NEG % 미만 기준마다 그 기준 positive 라벨 리뷰 인용 1개.
#     불만 MUST_NEG % 이상 기준에 라벨(positive · negative)이 붙은 리뷰는 후보에서 뺌 (단어 목록이 아니라 DB 라벨로)
#   - 고르는 순서는 pick과 같은 일반 규칙 (요약 조건 → 넓힘, 기준 단어가 든 문장 → 10~80자 → 최근). 인용이 없으면 그 기준은 비움
MUST_NEG = 30


def _labeled_ids(goods_no: str, c: dict) -> set:
    """그 기준에 칭찬 · 불만 라벨이 붙은 이 제품 리뷰 id 전부 (사다리 무관 — 거르기용)"""
    if c["kind"] == "stat":
        rows = _q(f"SELECT r.id::text AS id FROM reviews r WHERE r.goods_no = %s AND r.{c['col']} IN ('positive','negative')",
                  (goods_no,))
    else:
        rows = _q("""SELECT x.review_id AS id FROM review_aspects_extra x JOIN reviews r ON r.id::text = x.review_id
                     WHERE r.goods_no = %s AND x.aspect = %s AND x.sentiment IN ('positive','negative')""",
                  (goods_no, c.get("aspect") or c["cat"]))
    return {r["id"] for r in rows}


def pick_quotes(goods_no: str, rungs: list, criteria: list[dict]) -> dict:
    """
    criteria: [{"key", "label", "kind": "stat"|"instant", "col" | "cat"/"aspect", "neg_pct", "spec"?, "words"?}] (숫자 있는 기준만)
    → {"pros": [ev + label], "cons": [ev + label], "must": [기준 이름], "ok": [기준 이름], "excluded": 뺀 리뷰 수}
    """
    must = [c for c in criteria if c.get("neg_pct") is not None and c["neg_pct"] >= MUST_NEG]
    ok = [c for c in criteria if c.get("neg_pct") is not None and c["neg_pct"] < MUST_NEG]
    excluded = set()
    for c in must:
        excluded |= _labeled_ids(goods_no, c)
    seen: set = set()

    def one(c, sent, extra_ex=()):
        words = tuple(c.get("words") or ()) if c.get("spec") else words_for([c["key"] if c["kind"] == "stat" else c["cat"]])
        if c["kind"] == "stat":
            fetch = lambda st, tn, ex: _stat_rows(goods_no, c["col"], sent, st, tn, ex)
        else:
            fetch = lambda st, tn, ex: _instant_rows(goods_no, c["cat"], sent, st, tn, ex, aspect=c.get("aspect") or c["cat"])
        tmp = set(seen) | set(extra_ex)
        got = _fill(fetch, 1, words, rungs, tmp, c["key"], sent)
        got = [g for g in got if g["quote"]]
        if got:
            seen.add(got[0]["id"])
            return {**got[0], "label": c["label"]}
        return None
    cons = [x for x in (one(c, "negative") for c in must) if x]
    pros = [x for x in (one(c, "positive", excluded) for c in ok) if x]
    return {"pros": pros, "cons": cons, "must": [c["label"] for c in must], "ok": [c["label"] for c in ok],
            "excluded": len(excluded)}


def quote_line(it: dict) -> str:
    """화면 · 답 글 한 줄: 기준 · “리뷰 쓴 사람의 말” (피부 · 별점)"""
    tail = " · ".join(x for x in (it.get("who"), f"⭐{it['score']}" if it.get("score") is not None else "") if x)
    return f"{it['label']} · “{it['quote']}”" + (f" ({tail})" if tail else "")
