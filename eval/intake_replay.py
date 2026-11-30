"""eval/intake_replay.py — 저장된 질문 해석 원본(intake_raw)으로 refine_needs만 다시 돌림 (돈 0, LLM 안 부름)
  12-01 0단계(활용형 맞춤) 확인: old(맞춤 끔) · A(AI 말끝 ≤3) · B(AI 말끝 ≤2) 결과 차이를 출력
  python eval/intake_replay.py
  한계: 여러 턴(T04) · 에이전트 뒤 단계가 바꾼 값(Q12 · P13)은 old 재실행이 저장값과 다름 — 차이 비교는 같은 재실행끼리만
"""
import json, sys
sys.path.insert(0, ".")
import graph.needs as N
from graph.prompts import intake_model, asked_of
FILES = ["v31_dev_intake_workflow", "v31_dev_phrasing_workflow", "v31_dev_phrasing_agent",
         "v31_heldout_phrasing_v2_workflow", "v31_heldout_phrasing_v2_agent", "small_v31_workflow", "small_v31_agent"]
M = intake_model()
orig_align = N.align_term
def run(r):
    raw = r.get("intake_raw")
    if not raw: return None
    res = M.model_validate_json(raw)
    texts = [t for t in r["turns"]]
    needs, quotes = N.needs_from_breakdown(res.needs, texts)
    return N.refine_needs(needs, quotes, res.other_needs, texts[-1], res.products_mentioned,
                          asked_terms=asked_of(res)[0], asked_choices=asked_of(res)[1])
def mode(name):
    if name == "old": N.align_term = lambda t, x: ""
    else:
        N.align_term = orig_align
        N.ALIGN_TERM_TAIL = 3 if name == "A" else 2
out = {}
for name in ("old", "A", "B"):
    mode(name)
    for f in FILES:
        for r in json.load(open(f"eval/stage_logs/{f}.json"))["results"]:
            try: out[(name, f, r["id"])] = (run(r), r)
            except Exception as e: out[(name, f, r["id"])] = (("ERR", str(e)[:80]), r)
n = 0
for (name, f, i), (v, r) in out.items():
    if name == "old": n += 1; continue
    old = out[("old", f, i)][0]
    if v != old:
        key = r["answer_key"].get("needs")
        print(f"[{name}] {f[:30]:30} {i:4} key_needs={key} | old={old[0] if old else None},{old[2] if old else None} -> new={v[0]},{v[2]} quotes={v[1]}")
print("cases per mode:", n, "errors:", sum(1 for k,(v,_) in out.items() if v and v[0]=="ERR"))
# 재현 확인: old 모드 결과가 저장된 user_needs · other_needs와 같은지
mism = [(f, i) for (name, f, i), (v, r) in out.items() if name == "old" and v and v[0] != "ERR"
        and (list(v[0]) != list(r.get("user_needs") or []) or list(v[2]) != list(r.get("other_needs") or []))]
print("old replay mismatch vs stored:", len(mism), mism[:10])
