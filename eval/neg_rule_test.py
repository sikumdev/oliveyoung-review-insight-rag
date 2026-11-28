"""
eval/neg_rule_test.py
부정 규칙 시험 (11-28, 문서 세션 요청 2(a)) — DB에 쓰지 않음, 결과는 파일로만
  ※ 시험 안 함: 11-28 21:06 첫 호출에서 OpenAI 크레딧 소진(insufficient_quota)으로 멈춤, 결과 파일 없음.
    크레딧을 충전한 뒤 쓰려고 남겨 둠. 라벨은 4차(11b932d)에서 굳힘
  표본: 4차 부정 표본 140건 (기준 7개 × 20, criteria7_r4_samples.json의 negative)
  정답: 읽은 이(코딩 세션의 하위 에이전트)의 판단 (criteria7_r4_read_neg.json)
        맞음 → negative, 실은 긍정 → positive, 다른 뜻 · 언급 없음 → none
  모델: gpt-4o (graph/llm.JUDGE_MODEL), 프롬프트 = 4차와 같음 + NONE_RULE (data/relabel_v2.py)
  4차 라벨은 표본 전부 negative라 4차가 맞힌 수 = '맞음' 수(108)
    python eval/neg_rule_test.py   → stage_logs/neg_rule_test.json
"""
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from langchain_openai import ChatOpenAI  # noqa: E402
from data.relabel_v2 import DESC, COMMON_RULE, NONE_RULE  # noqa: E402
from rag.instant import BatchJudgment  # noqa: E402
from graph.review_text import excerpt  # noqa: E402
from graph.llm import JUDGE_MODEL  # noqa: E402
from eval.relabel_compare import q  # noqa: E402

C7 = ["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음"]
MAP = {"맞음": "negative", "실은 긍정": "positive"}


def main():
    samples = json.load(open("eval/stage_logs/criteria7_r4_samples.json"))
    read = json.load(open("eval/stage_logs/criteria7_r4_read_neg.json"))
    texts = dict(q("SELECT id::text, content FROM reviews"))
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0, timeout=90, max_retries=2).with_structured_output(
        BatchJudgment, include_raw=True)
    usage = Counter()

    def one(a):
        w = tuple(json.loads(q("SELECT words FROM aspect_search_words WHERE aspect=%s", (f"v2:{a}",))[0][0]))
        rows = samples[a]["negative"]
        rd = {str(x["id"]): x["label"] for x in read[a]}
        text = "\n".join(f"[{i}] {excerpt(texts[str(s['id'])], w)}" for i, s in enumerate(rows))
        for attempt in range(3):
            try:
                res = llm.invoke([
                    {"role": "system", "content":
                        f"선크림 리뷰마다 기준 '{a}'에 대해 판별하세요: {DESC[a]}\n"
                        "그 기준에 대해 좋다는 말이면 positive, 나쁘다는 말이면 negative, "
                        "그 기준 얘기가 아니거나 판단할 수 없으면 none. 모든 리뷰 번호에 하나씩.\n"
                        + COMMON_RULE + "\n" + NONE_RULE},
                    {"role": "human", "content": text}])
                break
            except Exception as e:
                if "insufficient_quota" in str(e):
                    raise
                time.sleep(5 * (attempt + 1))
        um = res["raw"].usage_metadata or {}
        usage["input"] += um.get("input_tokens", 0); usage["output"] += um.get("output_tokens", 0)
        got = {j.i: j.s for j in res["parsed"].items}
        return a, [{"id": str(s["id"]), "read": rd.get(str(s["id"]), ""), "truth": MAP.get(rd.get(str(s["id"]), ""), "none"),
                    "new": got.get(i, "none")} for i, s in enumerate(rows)]

    with ThreadPoolExecutor(max_workers=7) as ex:
        out = dict(ex.map(one, C7))
    per = {a: {"r4": sum(x["truth"] == "negative" for x in out[a]), "new": sum(x["new"] == x["truth"] for x in out[a])}
           for a in C7}
    allx = [x for a in C7 for x in out[a]]
    usd = usage["input"] / 1e6 * 2.5 + usage["output"] / 1e6 * 10
    res = {"n": len(allx), "r4_correct": sum(p["r4"] for p in per.values()), "new_correct": sum(p["new"] for p in per.values()),
           "per_criterion": per,
           "by_read": {k: dict(Counter(x["new"] for x in allx if x["read"] == k)) for k in Counter(x["read"] for x in allx)},
           "usage": dict(usage), "usd": round(usd, 4), "items": out}
    json.dump(res, open("eval/stage_logs/neg_rule_test.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
