"""
eval/fill_ai_labels.py
살아 있는 AI 기준(criteria_defs, NOT retired)에 칭찬 줄 · 불만 줄 이름표를 한 번만 채움 (11-30 사용자 허락, 상한 $0.03)
  - 칸 추가: graph/criteria.ensure_table (ALTER … ADD COLUMN IF NOT EXISTS label_pos · label_neg)
  - 이름표 만들기: 기준 만들기 구조화 출력과 같은 칸 설명(CriterionDraft.label_pos/neg)으로 이름표만 (기준 하나에 LLM 1번)
  - 코드 검사(criteria.check_labels) 통과한 것만 UPDATE label_pos · label_neg (버전 · 단어 · 설명 · 판별 라벨은 그대로)
    python eval/cost_meter.py fill_ai_labels -- eval/fill_ai_labels.py   → stage_logs/fill_ai_labels.json
"""
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")
from pydantic import BaseModel, Field  # noqa: E402
from graph import criteria as C  # noqa: E402
from graph.criteria_builder import CriterionDraft  # noqa: E402
from graph.llm import get_criteria_llm  # noqa: E402

COLS = "key, name, version, label_pos, label_neg, retired"


class Labels(BaseModel):
    label_pos: str = Field(description=CriterionDraft.model_fields["label_pos"].description)
    label_neg: str = Field(description=CriterionDraft.model_fields["label_neg"].description)


def snap():
    conn = C._conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {COLS} FROM {C.TABLE} ORDER BY key")
            return [dict(zip([c.strip() for c in COLS.split(",")], r)) for r in cur.fetchall()]
    finally:
        conn.close()


def main():
    C.ensure_table()
    before = snap()
    rows = C.load_all()
    # --failing: 지금 이름표가 검사(check_labels)를 통과하지 못하는 행만 다시 채움 (11-30 해요체 검사 추가 뒤)
    refill = "--failing" in sys.argv or "--empty" in sys.argv
    if "--failing" in sys.argv:
        rows = [d for d in rows if (d.get("label_pos") or d.get("label_neg")) and C.check_labels(d["label_pos"], d["label_neg"]) == ("", "")]
    if "--empty" in sys.argv:          # 11-30 (가): 이름표가 빈 행만 (해요체 규칙 줄을 더한 글로 한 번)
        rows = [d for d in rows if not d.get("label_pos") and not d.get("label_neg")]
    from graph.criteria_prompts import LABEL_RULE, get_prompt, DRAFT_NAME
    _, draft_ref = get_prompt(DRAFT_NAME)
    out = []
    for d in rows:
        sys_t = "선크림 리뷰 챗봇 화면의 칭찬 줄 · 불만 줄 이름표를 만드세요. 기준 정의를 보고, 칭찬 쪽은 사용자가 바라는 쪽입니다."
        if "--empty" in sys.argv:
            sys_t += "\n" + LABEL_RULE
        msg = [{"role": "system", "content": sys_t},
               {"role": "human", "content": f"기준 이름: {d['name']}\n사용자 표현: {', '.join(d['aliases'])}\n"
                                            f"칭찬으로 볼 리뷰: {d['desc_pos']}\n불만으로 볼 리뷰: {d['desc_neg']}"}]
        r = get_criteria_llm().with_structured_output(Labels).invoke(msg)
        lp, ln = C.check_labels(r.label_pos, r.label_neg)
        conn = C._conn()
        try:
            with conn.cursor() as cur:
                if lp or refill:      # 다시 채울 때 검사에 떨어지면 빈 값 → 화면은 일반 규칙 (옛 이름표를 남기지 않음)
                    cur.execute(f"UPDATE {C.TABLE} SET label_pos=%s, label_neg=%s WHERE key=%s AND NOT retired", (lp, ln, d["key"]))
            conn.commit()
        finally:
            conn.close()
        out.append({"key": d["key"], "name": d["name"], "llm": [r.label_pos, r.label_neg], "saved": [lp, ln], "check_ok": bool(lp),
                    "label_rule": "--empty" in sys.argv, "draft_prompt_ref": draft_ref})
        print(d["key"], [r.label_pos, r.label_neg], "→", [lp, ln], flush=True)
    after = snap()
    changed = [(b, a) for b, a in zip(before, after) if b != a]
    other_cols_same = all(b["version"] == a["version"] and b["retired"] == a["retired"] and b["name"] == a["name"] for b, a in zip(before, after))
    json.dump({"rows": out, "before": before, "after": after, "changed_rows": len(changed), "version_retired_name_same": other_cols_same},
              open("eval/stage_logs/fill_ai_labels" + ("_empty" if "--empty" in sys.argv else "_refill" if refill else "") + ".json", "w"), ensure_ascii=False, indent=1, default=str)
    print("바뀐 행", len(changed), "· 버전 · 지움 · 이름 그대로", other_cols_same)


if __name__ == "__main__":
    main()
