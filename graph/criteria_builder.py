"""
graph/criteria_builder.py
기준 만들기 도구 (11-30 사용자 결정) — 겉은 함수(도구) 하나, 안은 작은 LangGraph 서브그래프. 워크플로 · 에이전트가 같이 씀

  ① draft  (LLM): 기준 이름 · 같은 뜻의 기존 기준(same_as) · 단어 묶음(칭찬 쪽 · 불만 쪽, 줄기) · 판별 설명 3칸 · 제외 낱말
  ② check  (코드): 한 글자 / 30개 제품 전체 리뷰의 10% 넘게 걸림 / 제품 · 브랜드 이름 조각 / 기존 7개 기준 단어와 겹침
                   단어마다 걸린 건수 · 문장 2~3개 (graph/criteria.check_words)
  ③ fix    (LLM): 걸린 단어와 문장 + 핵심어가 든 실제 리뷰 문장(criteria.review_snippets)을 보고 고침 → ② (최대 MAX_FIX번)
  ④ finish (코드):
       same_as가 기존 기준이면 그걸 씀 (새로 만들지 않음)
       usable=false면 "리뷰로 알 수 없는 조건"
       MAX_FIX번 뒤에도 걸린 단어가 있으면 코드가 그 단어를 뺌 → 남은 단어가 없으면 저장하지 않고 "아직 세지 못하는 기준"
       저장: graph/criteria.save (열쇠 = 정규화한 이름, 같은 기준은 다시 만들지 않음, 묶음 · 설명이 바뀌면 버전 올림)
  단계 수는 코드가 정함 (메인 에이전트는 "처음 보는 기준이면 이 도구를 부를지"만 판단)
  LLM을 부르는 곳은 draft_llm · fix_llm 두 함수 (단위 시험에서 바꿔 끼움)
"""
from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel, Field

MAX_FIX = 2


class CriterionDraft(BaseModel):
    usable: bool = Field(description="써 보고 느끼는 것이라 리뷰로 셀 수 있으면 true")
    # 11-30 olive_docs 결정 5 (나): same_as보다 먼저 채움 (구조화 출력은 칸 순서대로 생성 → 재사용 판단 전에 따져 보게)
    target: str = Field(default="", description="무엇을 보나 (평가 대상 한 구절)")
    timing: str = Field(default="", description="느끼는 때: '바를 때' / '바른 뒤 겉모습' / '시간이 지난 뒤' 중 하나")
    direction: str = Field(default="", description="사용자가 바라는 쪽 (예: '있기를 바람' / '없기를 바람')")
    same_as: str = Field(default="", description="뜻이 같은 기존 기준 이름 (없으면 빈 문자열)")
    name: str = Field(description="짧은 명사 기준 이름")
    # 11-30 olive_docs 결정 6: 리뷰는 검증된 주제어로 찾음 (평가어만으로는 찾지 않음)
    anchors: list[str] = Field(default_factory=list,
                               description="주제어 1~3개: 이 기준이 무엇에 대한 것인지 가리키는 말(명사 · 짧은 줄기). "
                                           "사용자 표현에 있는 말이나 같은 뜻의 말. 좋다 · 편하다 · 불편 같은 평가어는 안 됨")
    pos_words: list[str] = Field(default_factory=list, description="칭찬 쪽 표현 줄기")
    neg_words: list[str] = Field(default_factory=list, description="불만 쪽 표현 줄기")
    exclude: list[str] = Field(default_factory=list, description="찾을 단어를 품지만 다른 뜻인 낱말")
    # 11-30 화면 결정: 칭찬 줄 · 불만 줄 이름표 (코드 검사: 한국어 · 12자 이하 · 숫자 없음 · 서로 다름, 어기면 일반 규칙)
    label_pos: str = Field(default="", description="칭찬 줄 이름표: 사용자가 바라는 쪽을 반드시 '…요'로 끝나는 해요체 짧은 말로 (8자 안팎, 예: '빗질이 부드러워요')")
    label_neg: str = Field(default="", description="불만 줄 이름표: 그 반대쪽을 반드시 '…요'로 끝나는 해요체 짧은 말로 (8자 안팎, 예: '빗질이 엉켜요')")
    desc_pos: str = Field(default="", description="칭찬으로 볼 리뷰")
    desc_neg: str = Field(default="", description="불만으로 볼 리뷰")
    desc_none: str = Field(default="", description="말 안 함으로 볼 리뷰")


class WordsFix(BaseModel):
    pos_words: list[str]
    neg_words: list[str]
    exclude: list[str] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list, description="고친 주제어 1~3개 (바꿀 필요 없으면 빈 목록)")
    desc_pos: str = Field(default="", description="비어 있던 판별 설명을 채울 때만")
    desc_neg: str = Field(default="", description="비어 있던 판별 설명을 채울 때만")


class BuildState(TypedDict, total=False):
    raw: str
    question: str
    products: list[str]
    draft: dict
    check: dict
    fixes: int
    history: list
    prompt_ref: str
    result: dict
    dry_run: bool            # 실험(eval/criteria_builder_eval.py): 저장하지 않고 결과만
    target: str              # 실험: "처음 보는 기준"으로 다룰 기존 기준 키 — 기존 이름 목록 · 7개 단어 겹침 검사에서 뺌


# ── LLM 두 함수 (단위 시험에서 바꿔 끼움) ─────────────────────────────────────────

def _vars(p, **kw) -> dict:
    """프롬프트 버전마다 변수가 다름 (v1: seven 없음) → 그 프롬프트가 받는 것만"""
    return {k: v for k, v in kw.items() if k in p.input_variables}


def draft_llm(raw: str, question: str, products: list[str], existing: list[str], skip: str = "") -> tuple[CriterionDraft, str]:
    from graph.llm import get_criteria_llm
    from graph.criteria_prompts import get_prompt, DRAFT_NAME, seven_names
    p, ref = get_prompt(DRAFT_NAME)
    # 11-30 문제 5: v12부터 기존 기준을 '이름: 설명' 한 줄씩 (v11까지는 이름만 쉼표로)
    from graph.criteria_prompts import uses_desc_list
    ex = ("\n" + "\n".join(f"  - {e}" for e in existing)) if uses_desc_list() else ", ".join(e.split(":")[0] for e in existing)
    msgs = p.format_messages(**_vars(p, raw=raw, question=question or raw, products=", ".join(products[:6]),
                                     existing=ex, seven=seven_names(skip)))
    return get_criteria_llm().with_structured_output(CriterionDraft).invoke(msgs), ref


def fix_llm(draft: dict, check: dict, skip: str = "") -> tuple[WordsFix, str]:
    from graph.llm import get_criteria_llm
    from graph.criteria_prompts import get_prompt, FIX_NAME, seven_names
    p, ref = get_prompt(FIX_NAME)
    # 11-30: 걸린 단어 목록 뒤에 핵심어가 든 실제 리뷰 문장을 붙임 (check["snippets"], n_fix가 넣음) — 모든 버전의 {problems} 칸
    msgs = p.format_messages(**_vars(p, name=draft["name"], pos_words=draft["pos_words"], neg_words=draft["neg_words"],
                                     exclude=draft.get("exclude", []), total=check["total"],
                                     problems=problems_text(check) + check.get("snippets_text", ""),
                                     seven=seven_names(skip)))
    return get_criteria_llm().with_structured_output(WordsFix).invoke(msgs), ref


def problems_text(check: dict) -> str:
    lines = []
    for w in check["flagged"]:
        i = check["words"][w]
        ex = " / ".join(f"“{x}”" for x in i["examples"][:3])
        side = {"pos": "칭찬 쪽", "neg": "불만 쪽", "exclude": "제외 낱말", "anchor": "주제어", "desc": "판별 설명"}[i["side"]]
        lines.append(f"- '{w}' ({side}): {', '.join(i['problems'])} · 걸린 리뷰 {i['hits']}건"
                     + (f" · 예: {ex}" if ex else ""))
    return "\n".join(lines)


# ── 노드 ────────────────────────────────────────────────────────────────────────

def n_draft(st: BuildState) -> dict:
    from graph import criteria as C
    existing = C.existing_with_desc()
    if st.get("target"):      # 실험: 그 기준을 처음 보는 것으로 (기존 이름에서 뺌)
        existing = [n for n in existing if C.key_of(n.split(":")[0]) not in (C.key_of(st["target"]), C.key_of(st["raw"]))]
    d, ref = draft_llm(st["raw"], st.get("question", ""), st.get("products", []), existing, st.get("target", ""))
    return {"draft": d.model_dump(), "fixes": 0, "prompt_ref": ref, "history": [{"step": "draft", "draft": d.model_dump()}]}


def n_check(st: BuildState) -> dict:
    from graph import criteria as C
    d = st["draft"]
    ch = C.check_words(d["pos_words"], d["neg_words"], d.get("exclude"), skip_seven=st.get("target", ""),
                       name=d.get("name") or st["raw"], raw=st["raw"], anchors=d.get("anchors") or [],
                       desc={"desc_pos": d.get("desc_pos", ""), "desc_neg": d.get("desc_neg", "")})
    return {"check": ch, "history": st.get("history", []) + [
        {"step": "check", "flagged": ch["flagged"], "hits": {w: i["hits"] for w, i in ch["words"].items()},
         "problems": {w: ch["words"][w]["problems"] for w in ch["flagged"] if w in ch["words"]}}]}   # 버린 이유 (11-30 기록)


def n_fix(st: BuildState) -> dict:
    from graph import criteria as C
    sn = C.review_snippets(st["raw"], st["draft"].get("name", ""),
                           anchors=st["check"].get("anchors_ok") or st["draft"].get("anchors"))   # 실제 리뷰 문장 (코드 · DB, LLM 없음)
    # 11-30 결정 6-4: 사용자 표현 · 주제어 후보 · 후보별 DB 건수(코드 계산)를 같이 넘김
    cands = list(st["draft"].get("anchors") or []) + C.core_words(st["raw"])
    counts = C.anchor_counts(cands, st["draft"].get("exclude"))
    cand_text = ("\n\n사용자 표현: " + st["raw"] + "\n주제어 후보와 30개 제품 리뷰 수 (코드가 셈, 3건 이상 · 전체의 10% 이하만 주제어로 씀):\n"
                 + "\n".join(f"- '{x['word']}': {x['hits']}건 ({round(100 * x['share'], 1)}%)"
                              + (f" · 예: “{x['examples'][0]}”" if x["examples"] else "") for x in counts)
                 + "\n주제어(anchors)는 이 기준이 무엇에 대한 것인지 가리키는 말. 칭찬 · 불만 단어는 주제어를 품은 말만 씁니다.")
    check = {**st["check"], "snippets_text": C.snippets_text(sn) + cand_text}
    fx, ref = fix_llm(st["draft"], check, st.get("target", ""))
    d = {**st["draft"], "pos_words": fx.pos_words, "neg_words": fx.neg_words, "exclude": fx.exclude}
    if fx.anchors:
        d["anchors"] = fx.anchors
    for k in ("desc_pos", "desc_neg"):
        if not (d.get(k) or "").strip() and getattr(fx, k, ""):
            d[k] = getattr(fx, k)
    return {"draft": d, "fixes": st.get("fixes", 0) + 1, "prompt_ref": st.get("prompt_ref", "") + f" + {ref}",
            "history": st.get("history", []) + [{"step": "fix", "pos_words": fx.pos_words, "neg_words": fx.neg_words,
                                                  "exclude": fx.exclude, "anchors": d.get("anchors", []), "prompt_ref": ref,
                                                  "anchor_counts": [{k: x[k] for k in ("word", "hits", "share")} for x in counts],
                                                  "snippet_word": sn["word"], "snippet_hits": sn["hits"],
                                                  "snippets": sn["sentences"]}]}   # AI에게 준 실제 리뷰 문장 (11-30 기록)


def n_finish(st: BuildState) -> dict:
    from graph import criteria as C
    from graph.llm import CRITERIA_MODEL
    d, ch = st["draft"], st.get("check") or {"flagged": [], "words": {}}
    if not (d.get("name") or "").strip():   # 실험 (b)에서 이름을 비워 낸 경우가 있었음 → 사용자 표현으로 (빈 열쇠로 저장되지 않게)
        d = {**d, "name": st["raw"]}
    base = {"raw": st["raw"], "fixes": st.get("fixes", 0), "history": st.get("history", []), "prompt_ref": st.get("prompt_ref", ""),
            # 11-30 결정 5 (나) 3: dry_run에서도 재사용 판단 칸이 기록에 남게
            "judge": {k: d.get(k, "") for k in ("target", "timing", "direction", "same_as")}}
    if d.get("same_as"):
        r = C.resolve_name(d["same_as"])
        if r:
            # 재사용 기록 (차단 없음): 결과 · 운영 로그 둘 다
            try:
                stats = C.reuse_stats(st["raw"], r, d.get("anchors"))
            except Exception as e:          # 기록 실패가 답을 막지 않게
                stats = {"error": str(e)[:200]}
            rec = {"raw": st["raw"], **base["judge"], "reuse": stats, "prompt_ref": base["prompt_ref"], "dry_run": bool(st.get("dry_run"))}
            if not st.get("dry_run"):
                C.log_reuse(rec)
                return {"result": {**base, "status": "reused", "resolved": r, "name": r["label"], "reuse": stats}}
            base["reuse"] = stats           # dry_run은 재사용하지 않고 계속 만들어 보되, 재사용 판단 · 숫자는 기록
    if not d.get("usable", True):
        return {"result": {**base, "status": "unknowable", "name": d.get("name") or st["raw"]}}
    dropped = list(ch["flagged"])
    pos = [w for w in d["pos_words"] if w not in dropped]
    neg = [w for w in d["neg_words"] if w not in dropped]
    anchors = list(ch.get("anchors_ok") or [])
    d = {**d, "anchors": anchors, "exclude": C.auto_exclude(pos + neg + anchors, d.get("name") or st["raw"], raw=st["raw"], exclude=
                                        [x for x in d.get("exclude", []) if x not in ch.get("bad_exclude", [])])}
    # 11-30 결정 6: 검증된 주제어가 있으면 칭찬 · 불만 단어가 다 빠져도 주제어만으로 저장 (극성은 판별 LLM이 설명으로 정함)
    #   주제어가 하나도 통과하지 못하면 저장하지 않음. 낸 주제어가 모두 리뷰 0건이면 "리뷰에 그 말이 없음"
    if not anchors:
        given = [i for k, i in ch["words"].items() if i.get("side") == "anchor"]
        all_zero = bool(given) and all(i.get("hits", 0) == 0 for i in given)
        return {"result": {**base, "status": "absent" if all_zero else "failed", "name": d.get("name") or st["raw"],
                           "dropped": dropped}}
    if any(f"(설명) {k}" in dropped for k in ("desc_pos", "desc_neg")):
        return {"result": {**base, "status": "failed", "name": d.get("name") or st["raw"], "dropped": dropped}}
    if st.get("dry_run"):
        return {"result": {**base, "status": "dry_run", "name": d.get("name"), "dropped": dropped,
                           "draft": {**d, "pos_words": pos, "neg_words": neg}}}
    saved = C.save({**d, "pos_words": pos, "neg_words": neg}, st["raw"], st.get("fixes", 0), dropped,
                   st.get("prompt_ref", ""), CRITERIA_MODEL)
    return {"result": {**base, "status": "saved", "name": saved["name"], "dropped": dropped,
                       "resolved": C.resolve_name(saved["name"])}}


def _after_draft(st: BuildState) -> str:
    d = st["draft"]
    if st.get("dry_run"):
        return "check"
    return "finish" if (d.get("same_as") or not d.get("usable", True)) else "check"


def _after_check(st: BuildState) -> str:
    if not st["check"]["flagged"] or st.get("fixes", 0) >= MAX_FIX:
        return "finish"
    return "fix"


_GRAPH = None


def subgraph():
    global _GRAPH
    if _GRAPH is None:
        from langgraph.graph import StateGraph, END
        g = StateGraph(BuildState)
        g.add_node("draft", n_draft)
        g.add_node("check", n_check)
        g.add_node("fix", n_fix)
        g.add_node("finish", n_finish)
        g.set_entry_point("draft")
        g.add_conditional_edges("draft", _after_draft, {"check": "check", "finish": "finish"})
        g.add_conditional_edges("check", _after_check, {"fix": "fix", "finish": "finish"})
        g.add_edge("fix", "check")
        g.add_edge("finish", END)
        _GRAPH = g.compile()
    return _GRAPH


def build(raw: str, question: str = "", products: list[str] | None = None) -> dict:
    """
    기준 만들기 도구 → {"status": "saved"|"reused"|"failed"|"unknowable"|"exists", "name", "resolved"(resolve 결과), ...}
    이미 7개 · 저장된 기준이면 만들지 않음 (status "exists")
    """
    from graph import criteria as C
    r = C.resolve(raw)
    if r["layer"] != "처음":
        return {"status": "exists", "raw": raw, "name": r["label"], "resolved": r}
    out = subgraph().invoke({"raw": raw, "question": question, "products": products or []})
    _log_build(out["result"])
    return out["result"]


# 시험 기록용 (11-30 olive_docs 결정 4): 기준 만들기 이력을 프로세스 안에 남겨 시험 실행기가 읽음.
#   답(도구 결과 · 화면)에는 이력을 넣지 않음 — tools.py가 built에서 history를 빼는 동작 그대로. 최근 50건만
BUILD_LOG: list[dict] = []


def _log_build(res: dict) -> None:
    import time
    BUILD_LOG.append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **{k: res.get(k) for k in
                      ("raw", "status", "name", "fixes", "dropped", "prompt_ref", "judge", "reuse", "history")}})
    del BUILD_LOG[:-50]


def build_log_since(n: int) -> list[dict]:
    """시험 실행기: 문항 전 len(BUILD_LOG)를 재 두고, 문항 뒤 이 함수로 그 사이 이력만"""
    return BUILD_LOG[n:]


def notice(res: dict) -> str:
    """도구 결과 → 답 맨 위 안내 (저장 · 재사용은 셈 결과 안내가 따로 붙으므로 없음)"""
    if res["status"] == "failed":
        return f"{_q(res['raw'])} 아직 세지 못하는 기준이에요. 리뷰에서 찾을 단어를 정하지 못했어요."
    if res["status"] == "absent":
        return f"{_q(res['raw'])} 30개 제품 리뷰에서 그 말을 찾지 못했어요. 리뷰에 없는 말이라 세지 못해요."
    if res["status"] == "unknowable":
        return f"{_q(res['raw'])} 써 보고 느끼는 것이 아니라 리뷰로는 알 수 없어요."
    return ""


def _q(w: str) -> str:
    from graph.josa import josa
    return josa(w, "은/는", True)
