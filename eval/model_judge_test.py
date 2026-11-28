"""
eval/model_judge_test.py
판별 모델 시험 (11-28, 문서 세션 요청) — DB에 쓰지 않음, 결과는 파일로만
  표본: 3차 표본 280건 (기준 7개 × 긍정 20 · 부정 20, criteria7_r3_samples.json)
  정답: 읽은 이(코딩 세션의 하위 에이전트)의 판단 (criteria7_r3_read_pos.json · _neg.json)
        긍정 표본: 맞음 → positive, 반대 → negative, 다른 뜻 · 언급 없음 → none
        부정 표본: 맞음 → negative, 실은 긍정 → positive, 다른 뜻 · 언급 없음 → none
  모델: gpt-4o-mini(지금 DB 라벨 = 3차 판별 결과), gpt-4o 2번, gpt-4.1-mini 1번
        프롬프트는 data/relabel_v2.py와 같음 (DESC + 공통 규칙, 리뷰는 excerpt, 20개씩)
    python eval/model_judge_test.py   → stage_logs/model_judge_test.json
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from langchain_openai import ChatOpenAI  # noqa: E402
from data.relabel_v2 import DESC, COMMON_RULE  # noqa: E402
from rag.instant import BatchJudgment  # noqa: E402
from graph.review_text import excerpt  # noqa: E402
from eval.relabel_compare import q  # noqa: E402

C7 = ["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음"]
MAP_POS = {"맞음": "positive", "반대": "negative"}
MAP_NEG = {"맞음": "negative", "실은 긍정": "positive"}


def load():
    samples = json.load(open("eval/stage_logs/criteria7_r3_samples.json"))
    rp = json.load(open("eval/stage_logs/criteria7_r3_read_pos.json"))
    rn = json.load(open("eval/stage_logs/criteria7_r3_read_neg.json"))
    texts = dict(q("SELECT id::text, content FROM reviews"))
    items = []
    for a in C7:
        w = tuple(json.loads(q("SELECT words FROM aspect_search_words WHERE aspect=%s", (f"v2:{a}",))[0][0]))
        pos_read = {str(x["id"]): x["label"] for x in rp[a]}
        neg_read = {str(x["id"]): x["label"] for x in rn[a]}
        for sent, read, mp in (("positive", pos_read, MAP_POS), ("negative", neg_read, MAP_NEG)):
            for s in samples[a][sent]:
                rid = str(s["id"])
                items.append({"aspect": a, "id": rid, "mini": sent, "truth": mp.get(read.get(rid, ""), "none"),
                              "read": read.get(rid, ""), "text": excerpt(texts[rid], w)})
    return items


def judge(model: str, items: list[dict]) -> tuple[dict, dict]:
    llm = ChatOpenAI(model=model, temperature=0, timeout=90, max_retries=2).with_structured_output(BatchJudgment, include_raw=True)
    usage = {"input": 0, "output": 0, "calls": 0}
    out = {}

    def one(batch):
        a = batch[0]["aspect"]
        text = "\n".join(f"[{i}] {r['text']}" for i, r in enumerate(batch))
        for attempt in range(3):
            try:
                res = llm.invoke([
                    {"role": "system", "content":
                        f"선크림 리뷰마다 기준 '{a}'에 대해 판별하세요: {DESC[a]}\n"
                        "그 기준에 대해 좋다는 말이면 positive, 나쁘다는 말이면 negative, "
                        "그 기준 얘기가 아니거나 판단할 수 없으면 none. 모든 리뷰 번호에 하나씩.\n" + COMMON_RULE},
                    {"role": "human", "content": text}])
                um = res["raw"].usage_metadata or {}
                got = {j.i: j.s for j in res["parsed"].items}
                return [(r["aspect"], r["id"], got.get(i, "none")) for i, r in enumerate(batch)], um
            except Exception:
                time.sleep(3 * (attempt + 1))
        return [(r["aspect"], r["id"], "none") for r in batch], {}

    batches = []
    for a in C7:
        for sent in ("positive", "negative"):
            batches.append([x for x in items if x["aspect"] == a and x["mini"] == sent])
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res, um in ex.map(one, batches):
            for a, rid, s in res:
                out[(a, rid)] = s
            usage["input"] += um.get("input_tokens", 0)
            usage["output"] += um.get("output_tokens", 0)
            usage["calls"] += 1
    return out, usage


def score(items, labels):
    per = {a: 0 for a in C7}
    for x in items:
        per[x["aspect"]] += labels[(x["aspect"], x["id"])] == x["truth"]
    return per, sum(per.values())


if __name__ == "__main__":
    items = load()
    res = {"n": len(items), "models": {}}
    mini = {(x["aspect"], x["id"]): x["mini"] for x in items}
    runs = {"gpt-4o-mini(DB 3차 라벨)": (mini, None)}
    for name, model in (("gpt-4o #1", "gpt-4o"), ("gpt-4o #2", "gpt-4o"), ("gpt-4.1-mini", "gpt-4.1-mini")):
        try:
            runs[name] = judge(model, items)
        except Exception as e:
            res["models"][name] = {"error": str(e)[:200]}
    for name, (lab, usage) in runs.items():
        per, tot = score(items, lab)
        res["models"][name] = {"per_criterion": per, "total": tot, "usage": usage}
    # mini가 틀린 것 중 gpt-4o #1이 바로잡은 수 / mini가 맞힌 것을 gpt-4o #1이 틀린 수
    g = runs.get("gpt-4o #1", (None,))[0]
    if g:
        wrong = [x for x in items if x["mini"] != x["truth"]]
        right = [x for x in items if x["mini"] == x["truth"]]
        res["fix"] = {"mini_wrong": len(wrong), "gpt4o_fixed": sum(g[(x["aspect"], x["id"])] == x["truth"] for x in wrong),
                      "mini_wrong_neg": sum(1 for x in wrong if x["mini"] == "negative"),
                      "gpt4o_fixed_neg": sum(g[(x["aspect"], x["id"])] == x["truth"] for x in wrong if x["mini"] == "negative"),
                      "mini_right": len(right), "gpt4o_broke": sum(g[(x["aspect"], x["id"])] != x["truth"] for x in right)}
        g2 = runs.get("gpt-4o #2", (None,))[0]
        if g2:
            res["gpt4o_same_twice"] = sum(g[k] == g2[k] for k in g)
        res["disagree_examples"] = [{"aspect": x["aspect"], "id": x["id"], "read": x["read"], "truth": x["truth"],
                                     "gpt-4o": g[(x["aspect"], x["id"])], "text": x["text"][:300]}
                                    for x in items if g[(x["aspect"], x["id"])] != x["truth"]][:40]
    json.dump(res, open("eval/stage_logs/model_judge_test.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "disagree_examples"}, ensure_ascii=False, indent=1))
