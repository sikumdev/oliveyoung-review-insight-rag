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
json.dump({"results": RESULTS, "data3": {k: v for k, v in c3["data"].items() if k != "docs"}, "notices3": c3.get("notices", [])},
          open("eval/stage_logs/compare_rank_note_check.json", "w"), ensure_ascii=False, indent=1, default=str)
print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과")
