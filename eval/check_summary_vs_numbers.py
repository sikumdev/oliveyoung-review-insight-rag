"""eval/check_summary_vs_numbers.py — AI 총평 · 좋은 점 · 아쉬운 점이 숫자와 맞는지 읽기용 (돈 듦, 11-30 결정 1 확인)
  불만 30% 넘는 제품 × 기준 5개를 요약 도구로 (워크플로와 같은 함수) → 첫 문장(코드) · AI 글 · 숫자를 나란히 저장
    python eval/cost_meter.py chk_C -- eval/check_summary_vs_numbers.py → stage_logs/check_summary_vs_numbers.json"""
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env")
from graph import tools  # noqa: E402

CASES = [("A000000180162", "백탁없음", "닥터지 백탁 어때?"), ("A000000247874", "백탁없음", "셀퓨전씨 레이저 백탁 어때?"),
         ("A000000184353", "보습", "넘버즈인 3번 보습 어때?"), ("A000000209917", "백탁없음", "제로이드 데일리 백탁 어때?"),
         ("A000000202491", "번들거림없음", "바이오힐 보 콜라겐 번들거림 어때?")]
out = []
for g, need, q in CASES:
    r = tools.summarize(g, needs=[need], question=q)
    d = r["data"]
    m = tools.metric(g, need)
    out.append({"q": q, "칭찬%": m["pct"], "불만%": m["neg_pct"], "건수": [m["pos_n"], m["neg_n"]], "lead": d["lead"],
                "overall": d["overall"], "pros": d["pros"], "cons": d["cons"], "focus": d.get("focus_line"),
                "status": d["summary_status"], "prompt": d.get("summary_prompt_ref")})
    print(json.dumps(out[-1], ensure_ascii=False), flush=True)
json.dump(out, open("eval/stage_logs/check_summary_vs_numbers.json", "w"), ensure_ascii=False, indent=1)
