"""
eval/intake_bench.py
intake 전용 eval: 질문 → user_needs(8개 기준) · other_needs(8개 밖) · query_type 추출이 정답과 맞는지

실행:
    python eval/intake_bench.py                 # 43문항 × 2회
    python eval/intake_bench.py --repeat 1
    python eval/intake_bench.py --only out_01,mix_03
    python eval/intake_bench.py --path agent    # 에이전트 경로 (7단계): state에 최종 저장된 조건

정답 파일: eval/intake_cases.json
    group: out(8개 밖) · mix(섞인 질문) · para(돌려 말한 표현) · rec/edge(run_eval 추천 문항)
           · scope(범위 밖 질문) · carry(앞 기준을 이어 쓰는 2턴 질문)
    user_needs: 정답 기준 집합 / other: 8개 밖 기준이 있어야 하는지 (null = 채점 안 함)
    query_type: 정답 질문 유형 (null = 채점 안 함)

채점: 한 번 실행이 맞으려면 user_needs 집합이 같고, other 있음/없음이 같고, query_type이 같아야 함
"""

import argparse
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LANGSMITH_TRACING", "false")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

CASES_PATH = ROOT / "eval" / "intake_cases.json"


def run_workflow_case(case: dict) -> dict:
    from graph.nodes import intake_node
    state: dict = {"messages": [], "rewrite_count": 0}
    out = {}
    for i, turn in enumerate(case["turns"]):
        if i:
            state["messages"].append(AIMessage(content="(이전 답변)"))
        state["messages"].append(HumanMessage(content=turn))
        out = intake_node(state)
        state.update({k: v for k, v in out.items() if k != "messages"})
    return {
        "user": out.get("user_needs", []),
        "other": out.get("other_needs", []),
        "type": out.get("query_type"),
        "carried": out.get("needs_carried", False),
    }


def score_run(case: dict, run: dict) -> bool:
    if set(run["user"]) != set(case["user_needs"]):
        return False
    if case.get("other") is not None and bool(run["other"]) != case["other"]:
        return False
    if case.get("query_type") and run.get("type") != case["query_type"]:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--path", default="workflow", choices=["workflow", "agent"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = json.load(open(CASES_PATH, encoding="utf-8"))
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in keep]

    if args.path == "agent":
        from eval.agent_runner import run_agent_intake as runner
    else:
        runner = run_workflow_case

    results = []
    t0 = time.time()
    for c in cases:
        runs = [runner(c) for _ in range(args.repeat)]
        oks = [score_run(c, r) for r in runs]
        sig = [json.dumps([sorted(r["user"]), bool(r["other"]), r.get("type")], ensure_ascii=False) for r in runs]
        results.append({**c, "runs": runs, "ok": oks, "unstable": len(set(sig)) > 1})
        mark = "".join("✅" if o else "❌" for o in oks)
        print(f"{mark} {c['id']:9s} {[(r['user'], r['other'], r.get('type')) for r in runs]}", flush=True)

    by = defaultdict(lambda: [0, 0])
    for r in results:
        by[r["group"]][0] += sum(r["ok"])
        by[r["group"]][1] += len(r["ok"])
    print("\n묶음별 (맞은 실행 수 / 전체 실행 수)")
    for g in ["out", "mix", "para", "rec", "edge", "scope", "carry"]:
        if g in by:
            print(f"  {g:6s} {by[g][0]}/{by[g][1]}")
    tot = [sum(v[0] for v in by.values()), sum(v[1] for v in by.values())]
    print(f"  합계   {tot[0]}/{tot[1]}")
    print(f"  2회 실행 결과가 서로 다른 문항: {sum(r['unstable'] for r in results)}개")
    print(f"  걸린 시간: {time.time() - t0:.0f}초")

    out = args.out or str(ROOT / "eval" / f"intake_result_{args.path}.json")
    json.dump({"by_group": dict(by), "results": results}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    print(f"결과 저장 → {out}")


if __name__ == "__main__":
    main()
