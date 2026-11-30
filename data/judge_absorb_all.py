"""
data/judge_absorb_all.py
'흡수'를 30개 제품 전부 판별 (11-30 사용자 허락: 예상 $0.50 이하면 실행, 실행 중 $0.60을 넘을 것 같으면 멈춤)
  - 확인해 둔 흡수 묶음(aspect_search_words '흡수')으로 30개 제품 리뷰 필터 → JUDGE_MODEL로 20건씩 판별
    프롬프트는 rag/instant._judge_batch와 같음 (ASPECT_DESC + COMMON_RULE)
  - 이미 판별된 리뷰는 다시 하지 않음. 실패한 묶음은 저장하지 않음 (지금 규칙)
  - 한 묶음씩 차례로 (실제 토큰을 세려고) → 저장 → 누적 금액 · 예상 총액 확인
  - 크레딧 부족 · 결제 한도면 바로 멈춤. 429는 기다렸다 다시, 같은 묶음에서 3번 넘게 이어지면 멈춤
    python data/judge_absorb_all.py   → eval/stage_logs/judge_absorb_all.json
"""
import json
import sys
import time

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")
from langchain_core.callbacks import get_usage_metadata_callback  # noqa: E402
from rag.retriever import get_conn  # noqa: E402
from rag import instant as I  # noqa: E402
from graph.llm import JUDGE_MODEL  # noqa: E402

ASPECT = "흡수"
PRICE = {"gpt-4o": (2.50, 10.00)}
LIMIT = 0.60


def main():
    pin, pout = PRICE[JUDGE_MODEL]
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT goods_no FROM products")
        goods = [r[0] for r in cur.fetchall()]
    conn.close()
    rs = I.matching_reviews(ASPECT, goods)
    done = I._judged(ASPECT, [r["id"] for r in rs])
    todo = [r for r in rs if r["id"] not in done]
    batches = [todo[i:i + I.BATCH] for i in range(0, len(todo), I.BATCH)]
    log = {"aspect": ASPECT, "model": JUDGE_MODEL, "word_reviews": len(rs), "already": len(done), "todo": len(todo),
           "batches": len(batches), "input": 0, "output": 0, "usd": 0.0, "saved": 0, "failed": 0, "stopped": None}
    print(f"단어가 든 리뷰 {len(rs)} · 이미 {len(done)} · 새로 {len(todo)} ({len(batches)}묶음)", flush=True)
    for bi, b in enumerate(batches):
        rows, tries = None, 0
        while rows is None:
            try:
                with get_usage_metadata_callback() as cb:
                    rows = I._judge_batch(ASPECT, b)
                for v in cb.usage_metadata.values():
                    log["input"] += v.get("input_tokens", 0); log["output"] += v.get("output_tokens", 0)
            except Exception as e:
                msg = str(e)
                if "insufficient_quota" in msg or "billing" in msg.lower() or "credit" in msg.lower():
                    log["stopped"] = f"크레딧 · 결제 한도: {msg[:300]}"
                    break
                tries += 1
                if tries > 3:
                    if "429" in msg:
                        log["stopped"] = f"429가 같은 묶음에서 3번 넘게: {msg[:300]}"
                        break
                    log["failed"] += len(b)          # 저장하지 않음 (다음에 다시 판별)
                    rows = []
                    break
                time.sleep(10 * tries if "429" in msg else 2)
        if log["stopped"]:
            break
        if rows:
            gmap = {r["id"]: r["goods_no"] for r in b}
            conn = get_conn()
            try:
                with conn.cursor() as cur:
                    from psycopg2.extras import execute_values
                    execute_values(cur, """INSERT INTO review_aspects_extra (review_id, goods_no, aspect, sentiment, source)
                                           VALUES %s ON CONFLICT (review_id, aspect) DO NOTHING""",
                                   [(rid, gmap[rid], ASPECT, s, "즉석") for rid, s in rows])
                conn.commit()
            finally:
                conn.close()
            log["saved"] += len(rows)
        log["usd"] = log["input"] / 1e6 * pin + log["output"] / 1e6 * pout
        projected = log["usd"] / (bi + 1) * len(batches)
        print(f"  {bi + 1}/{len(batches)} · 누적 ${log['usd']:.4f} · 예상 총액 ${projected:.3f}", flush=True)
        if projected > LIMIT and bi >= 2:
            log["stopped"] = f"예상 총액 ${projected:.3f}가 한도 ${LIMIT}를 넘을 것 같아 {bi + 1}묶음 뒤에서 멈춤"
            break
    log["usd"] = round(log["usd"], 4)
    json.dump(log, open("eval/stage_logs/judge_absorb_all.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(log, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
