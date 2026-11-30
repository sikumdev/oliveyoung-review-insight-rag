"""
eval/summary_quotes_check.py — 좋은 점 · 아쉬운 점 코드 인용 확인 (12-01 사용자 결정, 돈 0)
  summary_numbers_cases 20문항 전부: LLM · 임베딩을 막고 요약 도구를 돌려 코드가 고른 인용만 봄 → 채점 v2 · v2.1
  (AI 총평은 막혀서 없음 — 총평은 summary_numbers_runner로 따로)
    python eval/summary_quotes_check.py → eval/stage_logs/summary_quotes_check.json · .md
"""
import importlib.util
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env")
CALLS = {"llm": 0, "embedding": 0}


def _block(kind):
    def f(*a, **k):
        CALLS[kind] += 1
        raise RuntimeError(f"{kind} 호출 금지 (확인 스크립트)")
    return f


import rag.retriever as R  # noqa: E402
import graph.llm as L  # noqa: E402
R.get_query_embedding = _block("embedding")
for n in ("get_llm", "get_judge_llm", "get_criteria_llm"):
    setattr(L, n, _block("llm"))
import langchain_openai  # noqa: E402
langchain_openai.ChatOpenAI.invoke = _block("llm")
langchain_openai.OpenAIEmbeddings.embed_query = _block("embedding")
from graph import tools  # noqa: E402

_sp = importlib.util.spec_from_file_location("runner", "eval/summary_numbers_runner.py")
RN = importlib.util.module_from_spec(_sp)
sys.argv = sys.argv[:1]
_sp.loader.exec_module(RN)


def main():
    cases = json.load(open("eval/summary_numbers_cases.json"))["cases"]
    out = []
    for c in cases:
        r = tools.summarize(c["goods"], needs=[c["need"]] if c["need"] else [], other_needs=[c["other"]] if c["other"] else [],
                            question=c["q"], build_unknown=False)
        d = r["data"]
        m = next((x for x in d.get("stats", []) if x.get("label") == c["crit"]), {})
        neg = m.get("neg_pct")
        pros = [{"criterion": it["label"], "reason": it["quote"]} for it in d.get("pros_items") or []]
        cons = [it["quote"] for it in d.get("cons_items") or []]
        row = {"id": c["id"], "split": c["split"], "band": c["band"], "crit": c["crit"], "칭찬%": m.get("pct"), "불만%": neg,
               "lists": d.get("quote_lists"), "pros": d.get("pros"), "cons": d.get("cons"), "summary_status": d.get("summary_status")}
        for ver in ("v2", "v2.1"):
            f, w, u = RN.score_v2(c, {"focus_line": "", "pros": pros, "cons": cons}, neg, ver)
            row[f"fails_{ver.replace('.', '')}"] = f
        out.append(row)
        print(c["id"], c["crit"], neg, "실패" if row["fails_v21"] else "통과", [f["규칙"][:1] + ":" + f["말"] for f in row["fails_v21"]], flush=True)
    summ = {v: sum(1 for o in out if o[f"fails_{v}"]) for v in ("v2", "v21")}
    summ.update({"문항": len(out), "호출": CALLS, "좋은 점 0개 문항": sum(1 for o in out if not o["pros"]),
                 "아쉬운 점 0개인데 꼭 넣을 기준 있음": sum(1 for o in out if not o["cons"] and (o["lists"] or {}).get("must"))})
    json.dump({"summary": summ, "results": out}, open("eval/stage_logs/summary_quotes_check.json", "w"), ensure_ascii=False, indent=1)
    L_ = [f"# 좋은 점 · 아쉬운 점 코드 인용 (12-01, 돈 0) — 20문항", "", f"합계 {summ}", ""]
    for o in out:
        L_ += [f"## {o['id']} {o['crit']} (불만 {o['불만%']}%, {o['split']}) — 꼭 넣을 기준 {o['lists']['must']} · 좋은 점 기준 {o['lists']['ok']}"]
        L_ += [f"- 👍 {p}" for p in o["pros"]] + [f"- 👎 {x}" for x in o["cons"]]
        L_ += [f"- 실패(v2.1) {f['규칙']} · '{f['말']}' — {f['글']}" for f in o["fails_v21"]] + [""]
    open("eval/stage_logs/summary_quotes_check.md", "w").write("\n".join(L_))
    print("합계", summ)


if __name__ == "__main__":
    main()
