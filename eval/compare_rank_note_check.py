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
check("둘: 순위 없음 (우세 칩 그대로)", all(not r.get("rank") for r in rows2) and "위 |" not in md2)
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
json.dump({"results": RESULTS, "data_rev": {k: v for k, v in cr["data"].items() if k != "docs"}, "data3": {k: v for k, v in c3["data"].items() if k != "docs"}, "notices3": c3.get("notices", [])},
          open("eval/stage_logs/compare_rank_note_check.json", "w"), ensure_ascii=False, indent=1, default=str)
print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과")
