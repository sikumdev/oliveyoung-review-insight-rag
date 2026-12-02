"""eval/compare_rank_note_check.py — 셋 이상 비교 판정 문구 (12-01 사용자 결정, 돈 0: OpenAI 주소를 막고 DB 읽기만)
  - 셋 이상: 마크다운 판정 칸에 '1 · 2위 차이: ', 안내에 '1위와 2위만' 한 줄, 판정 계산(verdict · winner)은 그대로
  - 두 제품: 문구 그대로 ('1 · 2위' 없음)
    python eval/compare_rank_note_check.py → eval/stage_logs/compare_rank_note_check.json (마지막 data는 캡처용)"""
import json
import os
import sys

os.environ["OPENAI_API_KEY"] = "sk-blocked"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
sys.path.insert(0, ".")
from graph.tools import compare, judge_stat, RANK_PAIR_PREFIX, RANK_PAIR_NOTE  # noqa: E402
from graph.needs_lexicon import NEEDS_BY_KEY  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + json.dumps(detail, ensure_ascii=False)) if detail else "")


THREE = ["A000000180162", "A000000246780", "A000000207901"]     # 닥터지 그린 마일드 · 라운드랩 자작나무 수분 · 아누아 어성초 (screens/22와 같은 질문)
TWO = THREE[:2]
c3 = compare(THREE, needs=["보습", "백탁없음"], question="닥터지 그린 마일드랑 라운드랩 자작나무 수분랑 아누아 어성초 비교해줘", build_unknown=False)
c2 = compare(TWO, needs=["보습", "백탁없음"], question="닥터지 그린 마일드랑 라운드랩 자작나무 수분 비교해줘", build_unknown=False)
md3, md2 = c3["markdown"], c2["markdown"]
rows3 = c3["data"]["rows"]
judged = [r for r in rows3 if r["verdict"] != "판정하지 않음"]
same_calc = all(r["verdict"] == judge_stat(NEEDS_BY_KEY[k].stat, THREE)["verdict"] for r, k in zip(rows3, ["보습", "백탁없음"]))
table3 = [ln for ln in md3.splitlines() if ln.startswith("| ") and not ln.startswith("| 기준")]
check("셋: 판정한 줄마다 '1 · 2위 차이: '", judged and all(RANK_PAIR_PREFIX in ln for ln in table3 if "판정하지 않음" not in ln), table3)
check("셋: 안내에 1위와 2위만 한 줄 (data.note · 마크다운)", any(RANK_PAIR_NOTE in x for x in c3["data"]["note"]) and RANK_PAIR_NOTE in md3)
check("셋: 판정 계산은 그대로 (judge_stat과 같음)", same_calc, [r["verdict"] for r in rows3])
check("둘: 문구 그대로 ('1 · 2위' 없음)", RANK_PAIR_PREFIX not in md2 and RANK_PAIR_NOTE not in md2
      and not any(RANK_PAIR_NOTE in x for x in c2["data"]["note"]))
check("LLM 막힘 (돈 0)", c3["data"].get("compare_status") != "ok", c3["data"].get("compare_status"))

# ── 12-01 셋 이상 순위 (판정과 같은 순서) ──
from graph.tools import rank_of  # noqa: E402
from rag.retriever import smoothed_rates  # noqa: E402
for r, k in zip(rows3, ["보습", "백탁없음"]):
    vals = smoothed_rates(NEEDS_BY_KEY[k].stat)
    want = {g: 1 + sum(1 for h in THREE if vals[h]["p"] > vals[g]["p"]) for g in THREE}
    check(f"셋 · {k}: 순위 = 보정 긍정률 p 순서 (판정과 같음)", r.get("rank") == want, {"rank": r.get("rank"), "want": want})
check("셋: 마크다운 칸에 'N위'", all(any(f"{n}위" in ln for n in (1, 2, 3)) for ln in table3), table3)
rows2 = c2["data"]["rows"]
check("둘: 마크다운엔 순위 없음 · 화면 data엔 순위 (12-02 비교 표: 두 제품도 'N위')", "위 |" not in md2
      and all(r.get("rank") for r in rows2 if r["verdict"] != "판정하지 않음"), [r.get("rank") for r in rows2])
# 12-02 판정 한 문장 (코드)
from graph.tools import compare_headline  # noqa: E402
R = lambda ax, v, w=None: {"axis": ax, "verdict": v, "winner": w}
NM = ["닥터지 그린 마일드 업 선 플러스", "라운드랩 자작나무 수분 선크림", "아누아 어성초 실키"]
h1 = compare_headline([R("보습", "우세", "b"), R("발림성", "우세", "b"), R("백탁 없음", "우세", "b"), R("화장 궁합", "비슷"), R("번들거림 없음", "비슷")], ["a", "b"], NM[:2])
h2 = compare_headline([R("화장 궁합", "약간 우세", "c"), R("보습", "비슷"), R("발림성", "비슷")], ["a", "b", "c"], NM)
h3 = compare_headline([R("보습", "우세", "b"), R("발림성", "우세", "b"), R("백탁 없음", "우세", "a"), R("화장 궁합", "비슷")], ["a", "b"], NM[:2])
h4 = compare_headline([R("보습", "우세", "a"), R("발림성", "우세", "a"), R("백탁 없음", "우세", "b"), R("화장 궁합", "우세", "b")], ["a", "b"], NM[:2])
h5 = compare_headline([R("보습", "비슷"), R("향", "판정하지 않음")], ["a", "b"], NM[:2])
check("판정 문장: 여러 기준 · 비슷 줄", h1 == {"lead": "라운드랩", "tail": "이 3개 기준에서 앞서요", "sub": "화장 궁합 · 번들거림 없음은 비슷해요"}, h1)
check("판정 문장: 기준 1개 · 셋 이상은 '1 · 2위가 비슷해요'", h2 == {"lead": "아누아", "tail": "가 화장 궁합에서 앞서요", "sub": "보습 · 발림성은 1 · 2위가 비슷해요"}, h2)
check("판정 문장 A안: 다른 제품이 이긴 기준을 먼저, 그 뒤 비슷", h3 == {"lead": "라운드랩", "tail": "이 2개 기준에서 앞서요", "sub": "닥터지는 백탁 없음에서 앞서요, 화장 궁합은 비슷해요"}, h3)
check("판정 문장: 이긴 수가 같으면 '각각'", h4 == {"lead": "닥터지 · 라운드랩", "tail": "이 각각 2개 기준에서 앞서요", "sub": ""}, h4)
check("판정 문장: 이긴 기준 없음 · 판정하지 않음은 문장에 안 넣음", h5 == {"lead": "", "tail": "기준마다 차이가 크지 않아요", "sub": "보습은 비슷해요"}, h5)
# 뒤집힘 예: 백탁 없음 — 차앤박 63%(8건)가 로벡틴 76%(75건)보다 p가 높아 순위가 앞섬 (리뷰 수 감안)
REV = ["A000000224140", "A000000190745", "A000000180162"]
cr = compare(REV, needs=["백탁없음"], question="차앤박 애프터레이랑 로벡틴 아쿠아랑 닥터지 비교해줘", build_unknown=False)
rr = cr["data"]["rows"][0]
check("뒤집힘 예: 순위는 p 순서 (화면 %와 다를 수 있음) · 안내 한 줄에 그 이유", rr["rank"]["A000000224140"] < rr["rank"]["A000000190745"]
      and "리뷰가 적은 제품은 칭찬 %가 높아도 뒤로 갈 수 있어요" in cr["markdown"], {"rank": rr["rank"], "cells": rr["cells"]})
# 판정하지 않음 · 동점 · 두 제품: rank_of 규칙
check("rank_of: 판정하지 않음이면 순위 없음", rank_of({"verdict": "판정하지 않음", "rank_by": {"a": .9, "b": .8, "c": .7}}, ["a", "b", "c"]) == {})
check("rank_of: 같은 값은 같은 순위 (1 · 1 · 3)", rank_of({"verdict": "비슷", "rank_by": {"a": .9, "b": .9, "c": .7}}, ["a", "b", "c"]) == {"a": 1, "b": 1, "c": 3})
check("rank_of: 값 없는 제품(공식 점수 없음)은 순위 없음", rank_of({"verdict": "우세", "rank_by": {"a": .9, "c": .7}}, ["a", "b", "c"]) == {"a": 1, "c": 2})
check("rank_of: 두 제품은 순위 없음", rank_of({"verdict": "우세", "rank_by": {"a": .9, "b": .7}}, ["a", "b"]) == {})
# 12-02 물은 기준 없는 비교: 판정 난 줄(강한 순) → 비슷 줄(언급 수 합 많은 순) → 판정하지 않음, 최대 5줄 · 💡 결론 없음
ca = compare(TWO, question="닥터지 그린 마일드랑 라운드랩 자작나무 수분 비교해줘", build_unknown=False)
ra = ca["data"]["rows"]
order_ok = True
seen_same = seen_none = False
for r in ra:
    if r["verdict"] == "비슷": seen_same = True
    elif r["verdict"] == "판정하지 않음": seen_none = True
    elif seen_same or seen_none: order_ok = False
msum = lambda r: sum((r.get("values") or {}).get(g, {}).get("mention", 0) for g in TWO)
sames = [msum(r) for r in ra if r["verdict"] == "비슷"]
check("물은 기준 없음: 최대 5줄 · 판정 난 줄이 먼저 · 비슷 줄은 언급 수 많은 순", len(ra) <= 5 and order_ok and sames == sorted(sames, reverse=True)
      and any(r["verdict"] == "비슷" for r in ra), [(r["axis"], r["verdict"], msum(r)) for r in ra])
check("물은 기준 없음 안내 문구 바뀜", any("판정이 난 기준을 먼저, 리뷰가 많은 기준까지 최대 5개" in x for x in ca["data"]["note"]), ca["data"]["note"])
check("마크다운에 💡 AI 결론 없음", "💡" not in ca["markdown"] and "💡" not in md3)
json.dump({"results": RESULTS, "data_rev": {k: v for k, v in cr["data"].items() if k != "docs"}, "data3": {k: v for k, v in c3["data"].items() if k != "docs"}, "notices3": c3.get("notices", [])},
          open("eval/stage_logs/compare_rank_note_check.json", "w"), ensure_ascii=False, indent=1, default=str)
print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과")
