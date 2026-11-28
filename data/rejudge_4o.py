"""
data/rejudge_4o.py
4차 판별: 판별 모델을 gpt-4o(graph/llm.JUDGE_MODEL)로 바꿔 다시 판별 (2026-11-28 사용자 결정 (가), 승인 금액 약 $5, 한도 $7)

  대상
    - 미리 집계하는 기준 7개: review_aspects_v2의 3차 라벨이 있는 리뷰 전부 (단어 · 리뷰 집합은 그대로)
    - 내려간 지속력 · 눈시림: review_aspects_extra의 저장분 (source 'v2이관')
  프롬프트: 3차와 같음 (data/relabel_v2.py DESC + COMMON_RULE, excerpt, 20개씩)

  안전장치
    - 판별 결과는 먼저 파일(stage_logs/rejudge_4o_results.jsonl)에만 모음. 모든 기준이 끝나고 비용이 한도 안일 때만
      한 트랜잭션으로 DB에 씀 → 중간에 멈춰도 DB 라벨이 반쯤 바뀐 상태로 남지 않음 (다시 돌리면 파일에 있는 묶음은 건너뜀)
    - 크레딧 부족(insufficient_quota) · 결제 한도(billing hard limit)면 그 자리에서 멈춤
    - 429(요청 · 토큰 한도)는 기다렸다 다시 시도, 같은 묶음에서 3번 넘게 이어지면 멈춤
    - 실제 토큰으로 계산한 예상 총액이 $7을 넘으면 멈춤
  DB에 쓸 때 3차 라벨 백업: review_aspects_v2_round1에 '{기준}#3차' (지속력 · 눈시림은 '{기준}#extra3차')

    python data/rejudge_4o.py            # 판별 (파일까지)
    python data/rejudge_4o.py --apply    # 파일의 결과를 DB에 씀 (판별이 다 끝난 뒤)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from rag.retriever import get_conn  # noqa: E402
from data.relabel_v2 import DESC, COMMON_RULE  # noqa: E402
from rag.instant import BatchJudgment  # noqa: E402
from graph.review_text import excerpt  # noqa: E402
from graph.llm import JUDGE_MODEL  # noqa: E402

C7 = ["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음"]
EXTRA = {"지속력": "지속력", "눈시림": "눈시림없음"}     # extra aspect → DESC 키
PRICE = {"gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60)}   # $/1M (11-28 가격표)
LIMIT_USD = 7.0
OUT = "eval/stage_logs/rejudge_4o_results.jsonl"
BATCH, WORKERS = 20, 4


class Stop(Exception):
    pass


def q(sql, params=()):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else None
    finally:
        conn.close()


def targets():
    """[(저장 위치, aspect, desc 키, 검색 단어, [(review_id, goods_no)])]"""
    texts = dict(q("SELECT id::text, content FROM reviews"))
    out = []
    for a in C7:
        w = json.loads(q("SELECT words FROM aspect_search_words WHERE aspect=%s", (f"v2:{a}",))[0][0])
        rows = q("SELECT review_id, goods_no FROM review_aspects_v2 WHERE aspect=%s ORDER BY review_id", (a,))
        out.append(("v2", a, a, w, rows))
    for a, key in EXTRA.items():
        w = json.loads(q("SELECT words FROM aspect_search_words WHERE aspect=%s", (a,))[0][0])
        rows = q("SELECT review_id, goods_no FROM review_aspects_extra WHERE aspect=%s ORDER BY review_id", (a,))
        out.append(("extra", a, key, w, rows))
    return out, texts


def judge_all():
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0, timeout=90, max_retries=0).with_structured_output(BatchJudgment, include_raw=True)
    done = set()
    usage = {"input": 0, "output": 0, "calls": 0}
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            done.add((r["where"], r["aspect"], r["batch"]))
            usage["input"] += r["in"]; usage["output"] += r["out"]; usage["calls"] += 1
    tg, texts = targets()
    total_reviews = sum(len(t[4]) for t in tg)
    jobs = []
    for where, a, key, w, rows in tg:
        for b in range(0, len(rows), BATCH):
            if (where, a, b) not in done:
                jobs.append((where, a, key, tuple(w), rows[b:b + BATCH], b))
    print(f"대상 {total_reviews}건 · 남은 묶음 {len(jobs)} · 모델 {JUDGE_MODEL}", flush=True)
    pin, pout = PRICE[JUDGE_MODEL]
    fh = open(OUT, "a")
    state = {"stop": None, "reviews_done": sum(1 for _ in done) * BATCH}

    def one(job):
        if state["stop"]:
            return
        where, a, key, w, rows, b = job
        text = "\n".join(f"[{i}] {excerpt(texts[rid], w)}" for i, (rid, g) in enumerate(rows))
        rate_err = 0
        while True:
            try:
                res = llm.invoke([
                    {"role": "system", "content":
                        f"선크림 리뷰마다 기준 '{key}'에 대해 판별하세요: {DESC[key]}\n"
                        "그 기준에 대해 좋다는 말이면 positive, 나쁘다는 말이면 negative, "
                        "그 기준 얘기가 아니거나 판단할 수 없으면 none. 모든 리뷰 번호에 하나씩.\n" + COMMON_RULE},
                    {"role": "human", "content": text}])
                break
            except Exception as e:
                msg = str(e)
                if "insufficient_quota" in msg or "billing" in msg.lower() or "hard limit" in msg.lower():
                    state["stop"] = f"크레딧 · 결제 한도: {msg[:300]}"
                    return
                if "429" in msg or "rate" in msg.lower():
                    rate_err += 1
                    if rate_err > 3:
                        state["stop"] = f"429가 같은 묶음에서 3번 넘게 이어짐: {msg[:300]}"
                        return
                    time.sleep(15 * rate_err)
                    continue
                rate_err += 1
                if rate_err > 3:
                    state["stop"] = f"오류가 3번 넘게 이어짐: {msg[:300]}"
                    return
                time.sleep(5)
        um = res["raw"].usage_metadata or {}
        got = {j.i: j.s for j in res["parsed"].items}
        rec = {"where": where, "aspect": a, "batch": b, "in": um.get("input_tokens", 0), "out": um.get("output_tokens", 0),
               "labels": [[rid, g, got.get(i, "none")] for i, (rid, g) in enumerate(rows)]}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
        usage["input"] += rec["in"]; usage["output"] += rec["out"]; usage["calls"] += 1
        state["reviews_done"] += len(rows)
        spent = usage["input"] / 1e6 * pin + usage["output"] / 1e6 * pout
        projected = spent / max(state["reviews_done"], 1) * total_reviews
        if state["reviews_done"] > 400 and projected > LIMIT_USD:
            state["stop"] = f"예상 총액 ${projected:.2f}가 한도 ${LIMIT_USD}를 넘음 (지금까지 ${spent:.2f})"

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(one, jobs))
    fh.close()
    spent = usage["input"] / 1e6 * pin + usage["output"] / 1e6 * pout
    summary = {"model": JUDGE_MODEL, "reviews_total": total_reviews, "usage": usage, "usd": round(spent, 3),
               "stopped": state["stop"]}
    json.dump(summary, open("eval/stage_logs/rejudge_4o_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def apply():
    recs = [json.loads(line) for line in open(OUT)]
    tg, _ = targets()
    need = {(w, a): len(rows) for w, a, k, ww, rows in tg}
    have = {}
    for r in recs:
        have[(r["where"], r["aspect"])] = have.get((r["where"], r["aspect"]), 0) + len(r["labels"])
    missing = {k: (have.get(k, 0), n) for k, n in need.items() if have.get(k, 0) < n}
    if missing:
        raise SystemExit(f"판별이 덜 끝남 — DB에 쓰지 않음: {missing}")
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS review_aspects_v2_round1 (LIKE review_aspects_v2 INCLUDING ALL)")
            for a in C7:
                cur.execute("INSERT INTO review_aspects_v2_round1 (review_id, goods_no, aspect, sentiment, created_at) "
                            "SELECT review_id, goods_no, %s, sentiment, created_at FROM review_aspects_v2 WHERE aspect=%s "
                            "ON CONFLICT DO NOTHING", (f"{a}#3차", a))
            for a in EXTRA:
                cur.execute("INSERT INTO review_aspects_v2_round1 (review_id, goods_no, aspect, sentiment) "
                            "SELECT review_id, goods_no, %s, sentiment FROM review_aspects_extra WHERE aspect=%s "
                            "ON CONFLICT DO NOTHING", (f"{a}#extra3차", a))
            for r in recs:
                table = "review_aspects_v2" if r["where"] == "v2" else "review_aspects_extra"
                for rid, g, s in r["labels"]:
                    cur.execute(f"UPDATE {table} SET sentiment=%s WHERE review_id=%s AND aspect=%s", (s, rid, r["aspect"]))
            if True:
                cur.execute("UPDATE review_aspects_extra SET source='v2이관·4o' WHERE aspect = ANY(%s)", (list(EXTRA),))
        conn.commit()
    finally:
        conn.close()
    print("applied", len(recs))


if __name__ == "__main__":
    apply() if "--apply" in sys.argv else judge_all()
