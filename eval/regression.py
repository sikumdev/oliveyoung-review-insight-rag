"""
eval/regression.py
회귀 테스트: 질문 20개(+ 멀티턴 시나리오)를 그래프 끝까지 실행하고 구조로 확인 (LLM 채점 없음)

실행:
    python eval/regression.py                 # 워크플로 (oliveyoung_chatbot)
    python eval/regression.py --graph agent   # 에이전트 (7단계 이후)
    python eval/regression.py --only R01,R10

확인하는 것
  추천: 답변의 제품 순서 = 코드 순위 / 2번 실행해 순서 동일 / 5개 모두 숫자 / 안내 줄
  피부타입만 바꾼 쌍: 순위 동일
  비교: 판정 단어가 3단계 중 하나 / 2번 실행해 기준 줄 · 판정 동일
  요약: retrieved_docs의 goods_no가 1종류 / 조건 안내
  되묻기: 같은 종류를 두 번 묻지 않음
  모호한 이름 → 되묻기 / 없는 제품 → 안내 / 7개 밖 기준 → 안내
  범위 밖 4개 → 안내 문구 · 검색 0회 / 범위 안 질문이 기타로 새지 않음
  멀티턴: 피부타입 유지 · 직전 기준 유지 · 이미 추천한 것 제외 · 최근 추천 지칭 · 이어 쓴 기준 밝힘 · 기준 비움 · 오래된 지칭은 되물음
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.graph_runner import run_turns, warm_up  # noqa: E402

VERDICTS = ("우세", "약간 우세", "비슷", "판정하지 않음")   # 판정하지 않음 = 즉석 판별에서 언급이 거의 없거나 톤업 제품이 아님
CODE2SKIN = {"A01": "지성", "A02": "건성", "A03": "복합성", "A04": "민감성", "A05": "중성"}
OUT_MSG = "제품 평가 요약 · 비교만 도와드려요"


# ── 결과에서 구조 꺼내기 ─────────────────────────────────────────────────────

def tool_data(turn: dict) -> dict:
    return ((turn["values"].get("tool_result") or {}).get("data")) or {}


def answer_titles(answer: str) -> list[str]:
    return [t.strip() for t in re.findall(r"^### \S+ (.+?)(?:  ⭐.*)?$", answer, re.M)]


def compare_rows(answer: str) -> list[str]:
    rows = []
    for line in answer.split("\n"):
        if line.startswith("| ") and "판정" not in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append(f"{cells[0]}:{cells[-1]}")
    return rows


def verdict_word(cell: str) -> str:
    cell = re.sub(r"\(.*?\)", "", cell).strip()
    for v in ("판정하지 않음", "약간 우세", "우세", "비슷"):
        if cell.endswith(v) or cell == v:
            return v
    return ""


def asks(turns: list[dict]) -> list[str]:
    return [t["ask"] for t in turns if t["ask"]]


# ── 케이스 ────────────────────────────────────────────────────────────────────

def chk_recommend(turns, *, twice=None, skin=None, notice=None):
    t = turns[-1]
    d = tool_data(t)
    ok, why = True, []
    titles = answer_titles(t["answer"])
    names = [it["name"] for it in d.get("items", [])]
    if titles != names or len(names) != 5:
        ok = False; why.append(f"답변 순서≠도구 순서 ({len(titles)}개)")
    from rag.retriever import rank_products, load_product_stats
    extra = None
    if d.get("instant"):   # 7개 밖 기준을 즉석 판별해 점수에 넣은 경우 (10단계): 같은 z로 코드 순위를 다시 계산
        from rag.instant import judge, z_scores
        extra = {raw: z_scores(judge(v["cat"], list(load_product_stats()))["per_goods"]) for raw, v in d["instant"].items()}
    code_rank = [g for g, _ in rank_products(d.get("needs", []), extra_z=extra)]
    excl = set()
    if d.get("goods_nos") and d["goods_nos"] != code_rank[:5]:
        # '다른 거' 제외가 있으면 제외 후 순서
        excl = set(code_rank[:code_rank.index(d["goods_nos"][0])]) if d["goods_nos"][0] in code_rank else set()
        if d["goods_nos"] != [g for g in code_rank if g not in excl][:5]:
            ok = False; why.append("도구 순서≠코드 순위")
    blocks = t["answer"].split("### ")[1:]
    if not all(("%" in b or "언급 부족" in b or "건뿐" in b) for b in blocks[:5]) or len(blocks) < 5:   # 11-30: 숫자 없는 칸 = "언급 N건뿐"
        ok = False; why.append("숫자 없는 제품 있음")
    if "순위는 전체 사용자 리뷰 긍정률 기준" not in t["answer"]:
        ok = False; why.append("안내 줄 없음")
    if twice is not None and twice != titles:
        ok = False; why.append("2번 실행 순서 다름")
    if skin is not None:
        docs = t["values"].get("retrieved_docs", [])
        kinds = {CODE2SKIN.get(x.metadata.get("skin_type"), "기타") for x in docs}
        if skin and kinds != {skin}:
            ok = False; why.append(f"근거 리뷰 피부타입 {kinds}")
    if notice and notice not in t["answer"]:
        ok = False; why.append(f"안내 없음: {notice}")
    return ok, why


def chk_compare(turns, *, twice=None, need_row=None, official=False):
    t = turns[-1]
    rows = compare_rows(t["answer"])
    ok, why = bool(rows), [] if rows else ["표 없음"]
    for r in rows:
        if verdict_word(r.split(":", 1)[1]) not in VERDICTS:
            ok = False; why.append(f"판정 단어 이상: {r}")
    if twice is not None and twice != rows:
        ok = False; why.append("2번 실행 기준 줄 · 판정 다름")
    if need_row and not any(r.startswith(need_row) for r in rows):
        ok = False; why.append(f"{need_row} 줄 없음")
    if official and "공식" not in t["answer"]:
        ok = False; why.append("공식 발림성 없음")
    return ok, why


def chk_summary(turns, *, cond=None):
    t = turns[-1]
    docs = t["values"].get("retrieved_docs", [])
    kinds = {x.metadata.get("goods_no") for x in docs}
    ok, why = True, []
    if len(kinds) != 1:
        ok = False; why.append(f"goods_no {len(kinds)}종류")
    if "요약했어요" not in t["answer"]:
        ok = False; why.append("조건 안내 없음")
    if cond and cond not in t["answer"]:
        ok = False; why.append(f"조건 '{cond}' 없음")
    return ok, why


def chk_out(turns):
    t = turns[-1]
    ok = OUT_MSG in t["answer"] and t["searches"] == 0
    return ok, [] if ok else [f"안내 {OUT_MSG in t['answer']} · 검색 {t['searches']}회"]


def chk_once(turns, kind_text=""):
    a = asks(turns)
    ok = len(a) <= 1
    return ok, [] if ok else [f"되묻기 {len(a)}번"]


def not_other(turns):
    t = turns[-1]
    qt = t["values"].get("query_type")
    return (qt != "기타"), ([] if qt != "기타" else ["범위 안 질문이 기타로 감"])


CASES = [
    # id, 설명, 대화, 검사 종류, 옵션
    # 11-28 추천 기능을 뺌 → R01~R09는 "추천은 하지 않는다는 안내가 나오는지"로 바꿈 (대화는 그대로)
    #   통과: 첫 턴에 안내 문구 · 어느 턴에도 추천 블록 없음 · 피부타입 되묻기 없음
    #   (추천 시절 검사 함수 chk_recommend · chk_once는 기록으로 남김)
    ("R01", "추천 질문(백탁 · 지성) → 안내", ["지성인데 백탁 없는 선크림 추천해줘"], "norec", {}),
    ("R02", "추천 질문(백탁 · 건성) → 안내", ["건성인데 백탁 없는 선크림 추천해줘"], "norec", {}),
    ("R03", "추천 질문(기준 없음) → 안내", ["지성인데 추천해줘"], "norec", {}),
    ("R04", "추천 질문(둘 다 없음) → 안내 · 되묻지 않음", ["선크림 추천해줘", "지성이고 백탁 없는 거"], "norec", {}),
    ("R05", "추천 질문 → 빈 답", ["촉촉한 선크림 추천해줘", ""], "norec", {}),
    ("R06", "추천 질문 → '지성'", ["촉촉한 선크림 추천해줘", "지성"], "norec", {}),
    ("R07", "추천 질문 → '몰라요' → 다른 거 추천", ["촉촉한 선크림 추천해줘", "몰라요", "다른 거 추천해줘"], "norec", {}),
    ("R08", "추천 질문 → 묘사형 답", ["촉촉한 선크림 추천해줘", "건조하고 잘 당겨요"], "norec", {}),
    ("R09", "추천 질문(7개 밖 기준 '향 없는') → 안내", ["지성인데 향 없는 선크림 추천해줘"], "norec", {}),
    ("R10", "비교 · 백탁", ["닥터지랑 라운드랩 자작나무 수분 선크림 백탁 비교해줘"], "cmp2", {"need_row": "백탁 없음"}),
    ("R11", "비교 · 기준 없음", ["구달이랑 닥터지 비교해줘"], "cmp2", {}),
    # 11-28 기준 7개: 발림성은 리뷰 판별 기준이 됨 (공식 점수 판정 경로를 뺌) → 발림성 줄이 리뷰 집계로 나오는지
    ("R12", "비교 · 발림성(리뷰 판별)", ["달바 핑크 톤업이랑 라운드랩 자작나무 수분 선크림 발림성 비교해줘"], "cmp", {"need_row": "발림성"}),
    ("R13", "요약 · 지성 + 제품", ["지성인데 라운드랩 자작나무 수분 선크림 어때?"], "sum", {"cond": "지성"}),
    ("R14", "모호한 이름 → 되묻기 → 퍼플", ["달바 어때?", "퍼플"], "sum_ask", {}),
    ("R15", "없는 제품 → 안내", ["아넷사 선크림 어때?"], "notfound", {}),
    ("R16", "범위 밖 · 날씨", ["오늘 날씨 어때?"], "out", {}),
    ("R17", "범위 밖 · SPF", ["SPF가 뭐야?"], "out", {}),
    ("R18", "범위 밖 · 로션", ["로션 추천해줘"], "out", {}),
    ("R19", "범위 밖 · 인사", ["안녕"], "out", {}),
    ("R20", "비교인데 1개 → 한 번 묻고 그 제품 요약", ["닥터지랑 비교해줘", "몰라요"], "cmp_one", {}),
    # 11-28 사용자 결정: 제품 없이 조건만 물은 질문도 추천과 같은 안내 (제품이 있으면 그대로 요약)
    ("R21", "조건만 물음(지성) → 추천 안내", ["지성 유저들은 뭘 좋아해?"], "norec", {}),
    ("R22", "조건만 물음(건성) → 추천 안내", ["건성한테 좋은 건 뭐야?"], "norec", {}),
    ("R23", "피부타입 + 제품 → 그대로 요약", ["지성인데 닥터지 어때?"], "sum", {"cond": "지성"}),
    # 요청 A (11-28): 피부타입 · 피부톤만 말한 턴 → 기억 + 정해진 문구 (LLM 0번), 다음 요약에서 그 피부타입 리뷰
    ("R24", "피부타입 · 피부톤만 → 기억 → 다음 요약에 씀", ["저 지성이에요", "나 쿨톤이야", "닥터지 어때?"], "remember", {}),
]

SCENARIOS = [
    # 11-28 추천 기능 제거에 맞춰 추천 턴을 요약 · 비교로 바꿈 (확인하는 성질은 그대로)
    ("S1", "1턴 피부타입 → 7턴 요약에서도 유지",
     ["저 지성이에요", "SPF가 뭐야?", "닥터지 어때?", "구달 선크림은 어때?", "안녕", "달바 퍼플 어때?",
      "라운드랩 자작나무 수분 선크림 백탁 어때?"]),
    ("S2", "비교(백탁) → 닥터지 어때? → 기준 없이",
     ["닥터지랑 구달 백탁 비교해줘", "닥터지 어때?", "기준 없이 다시 봐줘"]),
    ("S3", "추천 결과가 없는데 '그중 1위' → 되물음",
     ["닥터지랑 구달 비교해줘", "닥터지 어때?", "구달 선크림은 어때?", "SPF가 뭐야?", "안녕",
      "달바 퍼플 어때?", "그중 1위 어때?"]),
    # 11-28 (나): 추천 · 비교 뒤 브랜드 이름 질문 → 추천으로 새지 않고 제품을 되물어야 함
    ("S4", "추천 질문 → 비교 → '달바 선크림 사려고' → 제품 되묻기",
     ["나 지성인데 지속력 높은 선크림 추천해줘", "닥터지랑 구달 비교해줘",
      "나 달바 선크림 사려고 하는데 어떤거 사야할까?"]),
]


def chk_norec(turns):
    from graph.nodes import NO_RECOMMEND_MESSAGE
    ok, why = True, []
    if NO_RECOMMEND_MESSAGE not in (turns[0]["answer"] or ""):
        ok = False; why.append("첫 턴에 추천 안내 없음")
    if any("## 🌞" in (t["answer"] or "") for t in turns):
        ok = False; why.append("추천 블록이 나옴")
    if asks(turns):
        ok = False; why.append(f"되묻기 {asks(turns)}")
    return ok, why


def run_case(graph, cid, desc, turns, kind, opt, memo):
    t0 = time.time()
    res = run_turns(graph, turns)
    extra = []
    if kind in ("rec2", "cmp2"):
        res2 = run_turns(graph, turns)
        extra = res2
    if kind == "rec2":
        ok, why = chk_recommend(res, twice=answer_titles(extra[-1]["answer"]), skin=opt.get("skin"))
    elif kind == "rec":
        ok, why = chk_recommend(res, notice=opt.get("notice"))
    elif kind == "pair":
        ok, why = chk_recommend(res, skin=opt.get("skin"))
        base = memo.get(opt["with"])
        if base is not None and answer_titles(res[-1]["answer"]) != base:
            ok = False; why.append("피부타입만 바꿨는데 순위가 다름")
    elif kind == "rec_ask":
        ok, why = chk_recommend(res, skin=opt.get("skin"), notice=opt.get("notice"))
        o2, w2 = chk_once(res)
        ok, why = ok and o2 and len(asks(res)) == 1, why + w2 + ([] if asks(res) else ["되묻기 없음"])
    elif kind == "cmp2":
        ok, why = chk_compare(res, twice=compare_rows(extra[-1]["answer"]), need_row=opt.get("need_row"))
    elif kind == "cmp":
        ok, why = chk_compare(res, need_row=opt.get("need_row"), official=opt.get("official", False))
    elif kind == "sum":
        ok, why = chk_summary(res, cond=opt.get("cond"))
    elif kind == "sum_ask":
        ok, why = chk_summary(res)
        if len(asks(res)) != 1:
            ok = False; why.append(f"되묻기 {len(asks(res))}번")
    elif kind == "notfound":
        ok = "30개 제품에 없어요" in res[-1]["answer"]
        why = [] if ok else ["없는 제품 안내 없음"]
    elif kind == "out":
        ok, why = chk_out(res)
    elif kind == "norec":
        ok, why = chk_norec(res)
    elif kind == "remember":
        ok, why = True, []
        for t, want in ((res[0], "지성 피부로 기억할게요"), (res[1], "지성 · 쿨톤 피부로 기억할게요")):
            if want not in (t["answer"] or ""):
                ok = False; why.append(f"'{want}' 없음")
            if t["llm_calls"]:
                ok = False; why.append(f"기억 턴에 LLM {t['llm_calls']}번")
        v = res[2]["values"]
        if (v.get("skin_type"), v.get("skin_tone")) != ("지성", "쿨톤"):
            ok = False; why.append(f"피부 정보 {v.get('skin_type')} · {v.get('skin_tone')}")
        if "지성" not in str(tool_data(res[2]).get("condition", "")):
            ok = False; why.append("3턴 요약이 지성 리뷰가 아님")
    elif kind == "cmp_one":
        ok, why = chk_summary(res)
        if len(asks(res)) != 1:
            ok = False; why.append(f"되묻기 {len(asks(res))}번")
    else:
        ok, why = False, ["알 수 없는 검사"]
    if kind not in ("out", "norec", "remember"):
        o3, w3 = not_other(res)
        ok, why = ok and o3, why + w3
    if kind == "rec2":
        memo[cid] = answer_titles(res[-1]["answer"])
    turns_all = res + extra
    return {
        "id": cid, "desc": desc, "ok": ok, "why": why,
        "seconds": round(sum(t["seconds"] for t in res), 2),
        "llm_calls": sum(t["llm_calls"] for t in res),
        "tokens": sum(t["tokens"] for t in res),
        "answer": res[-1]["answer"][:400], "asks": asks(res),
        "wall": round(time.time() - t0, 1), "n_runs": len(turns_all),
    }


def run_scenario(graph, sid, desc, turns):
    res = run_turns(graph, turns)
    ok, why = True, []
    if sid == "S1":
        v = res[-1]["values"]
        docs = v.get("retrieved_docs", [])
        if v.get("skin_type") != "지성":
            ok = False; why.append(f"skin_type={v.get('skin_type')}")
        # 11-30 설계(근거 리뷰 사다리): 요약 조건 칸(지성 사용자)에서 고른 리뷰는 모두 지성,
        #   모자란 기준 칸만 넓혀 채움 → 넓힌 리뷰는 level로 표시되고 답에 넓혔다는 안내가 있어야 함
        top = [x for x in docs if x.metadata.get("level") == "지성 사용자"]
        wide = [x for x in docs if x.metadata.get("level") != "지성 사용자"]
        kinds = {CODE2SKIN.get(x.metadata.get("skin_type"), "기타") for x in top}
        if not top or kinds != {"지성"}:
            ok = False; why.append(f"지성 칸 근거 리뷰 피부타입 {kinds} ({len(top)}건)")
        if any(not x.metadata.get("level") for x in docs):
            ok = False; why.append("level 없는 근거 리뷰")
        if wide and "더 넓은 조건의 리뷰로 채웠어요" not in res[-1]["answer"]:
            ok = False; why.append(f"넓힌 리뷰 {len(wide)}건인데 안내 없음")
        if asks(res):
            ok = False; why.append("피부타입을 다시 물음")
    elif sid == "S2":
        r1, r2, r3 = res
        if "백탁" not in r1["answer"] or "⚖️" not in r1["answer"]:
            ok = False; why.append("1턴: 백탁 비교가 없음")
        if "앞에서 말씀하신" not in r2["answer"]:
            ok = False; why.append("2턴: 이어 쓴 기준을 밝히지 않음")
        if tool_data(r2).get("focus"):
            ok = False; why.append("2턴: 이어 쓴 기준으로 리뷰를 거름")
        if r3["values"].get("user_needs"):
            ok = False; why.append(f"3턴: needs가 안 비워짐 {r3['values'].get('user_needs')}")
    elif sid == "S3":
        last = res[-1]
        if "다시 알려주세요" not in last["answer"]:
            ok = False; why.append("오래된 지칭을 되묻지 않음")
    elif sid == "S4":
        last = res[-1]
        q = (last["ask"] or "") + (last["answer"] or "")
        if not ("달바" in q and "어떤 건가요" in q):
            ok = False; why.append("달바 제품을 되묻지 않음")
        if "## 🌞" in (last["answer"] or ""):
            ok = False; why.append("제품 질문인데 추천 블록이 나옴")
    return {"id": sid, "desc": desc, "ok": ok, "why": why,
            "turns": [{"user": t["user"], "ask": t["ask"], "answer": t["answer"][:200]} for t in res],
            "seconds": round(sum(t["seconds"] for t in res), 2), "llm_calls": sum(t["llm_calls"] for t in res)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="workflow", choices=["workflow", "agent"])
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    warm_up()
    from langgraph.checkpoint.memory import MemorySaver
    if args.graph == "agent":
        from graph.agent_graph import build_agent_graph
        graph = build_agent_graph(MemorySaver())
    else:
        from graph.main_graph import build_graph
        graph = build_graph(MemorySaver())
    only = set(filter(None, args.only.split(",")))
    memo, results, scen = {}, [], []
    for c in CASES:
        if only and c[0] not in only:
            continue
        r = run_case(graph, *c, memo)
        results.append(r)
        print(f"{'✅' if r['ok'] else '❌'} {r['id']} {r['desc']:32s} {r['seconds']:5.1f}s LLM {r['llm_calls']} {'; '.join(r['why'])}", flush=True)
    for s in SCENARIOS:
        if only and s[0] not in only:
            continue
        r = run_scenario(graph, *s)
        scen.append(r)
        print(f"{'✅' if r['ok'] else '❌'} {r['id']} {r['desc']:32s} {'; '.join(r['why'])}", flush=True)
    n_ok = sum(r["ok"] for r in results)
    print(f"\n회귀 {n_ok}/{len(results)} 통과 · 시나리오 {sum(s['ok'] for s in scen)}/{len(scen)} 통과")
    if results:
        print(f"질문당 평균 응답 시간 {statistics.mean(r['seconds'] for r in results):.1f}s · "
              f"평균 LLM 호출 {statistics.mean(r['llm_calls'] for r in results):.1f}회")
    out = args.out or str(ROOT / "eval" / f"regression_result_{args.graph}.json")
    json.dump({"cases": results, "scenarios": scen}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0 if n_ok == len(results) and all(s["ok"] for s in scen) else 1


if __name__ == "__main__":
    sys.exit(main())
