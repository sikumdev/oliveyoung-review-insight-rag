"""eval/quotes_for_human_count.py — 인용 사람 집계 준비 (12-01, 돈 0)
  summary_numbers_cases 20문항의 지금 코드 인용(evidence.pick_quotes, DB 라벨만)을 문항 · 기준 · 👍/👎 · 원문 표로 뽑음
  LLM · 임베딩은 막음 (summary_quotes_check.py와 같은 방식). 세는 것은 사람이 함
    python eval/quotes_for_human_count.py → eval/stage_logs/quotes_for_human_count.md · .json"""
import json
import subprocess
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


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    cases = json.load(open("eval/summary_numbers_cases.json"))["cases"]
    rows = []
    for c in cases:
        r = tools.summarize(c["goods"], needs=[c["need"]] if c["need"] else [], other_needs=[c["other"]] if c["other"] else [],
                            question=c["q"], build_unknown=False)
        d = r["data"]
        for side, items in (("👍", d.get("pros_items") or []), ("👎", d.get("cons_items") or [])):
            for it in items:
                rows.append({"id": c["id"], "split": c["split"], "product": d.get("name", ""), "asked": c["crit"],
                             "side": side, "criterion": it.get("label", ""), "quote": it.get("quote", ""),
                             "review_id": it.get("review_id") or it.get("id")})
        if not (d.get("pros_items") or d.get("cons_items")):
            rows.append({"id": c["id"], "split": c["split"], "product": d.get("name", ""), "asked": c["crit"],
                         "side": "—", "criterion": "", "quote": f"(인용 없음 · summary_status {d.get('summary_status')})", "review_id": None})
    json.dump({"commit": commit, "calls": CALLS, "rows": rows}, open("eval/stage_logs/quotes_for_human_count.json", "w"),
              ensure_ascii=False, indent=1, default=str)
    md = [f"# 인용 사람 집계용 표 (12-01, 코드 {commit}, 돈 0 — LLM {CALLS['llm']}회 · 임베딩 {CALLS['embedding']}회 호출 시도, 모두 막음)", "",
          "- 문항: `eval/summary_numbers_cases.json` 20문항. 인용 = 지금 코드의 `graph/evidence.pick_quotes`가 DB 라벨로 고른 문장 그대로",
          "- 세는 법(사람이 채움): '이 제품 평가?' 칸에 O(이 제품을 그 기준으로 평가한 문장) / X(기준 단어는 있지만 이 제품 평가가 아님) / ?(애매)",
          f"- 인용 수: {sum(1 for r in rows if r['side'] != '—')}개", "",
          "| # | 문항 | 제품 | 물은 기준 | 👍/👎 | 인용 기준 | 원문 | 이 제품 평가? |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        q = r["quote"].replace("|", "\\|")
        md.append(f"| {i} | {r['id']} | {r['product']} | {r['asked']} | {r['side']} | {r['criterion']} | {q} |  |")
    open("eval/stage_logs/quotes_for_human_count.md", "w").write("\n".join(md) + "\n")
    print(len(rows), "줄", CALLS)


if __name__ == "__main__":
    main()
