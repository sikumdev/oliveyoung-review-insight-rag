"""
eval/criteria_builder_eval.py
기준 만들기 도구 평가 (11-30) — 단어 묶음이 이미 있는 기준 8개를 "처음 보는 기준"으로 넣고 AI가 만든 묶음을 기존 묶음과 비교

  데이터셋 (DATASET): 보습 · 발림성 · 백탁 없음 · 산뜻함 (기준 7개, aspect_search_words 'v2:…') + 향 · 흡수 · 지속력 · 눈시림 (확인해 둔 기준)
  점수 (코드만, LLM 없음 — score()):
    recall      기존 묶음이 잡는 리뷰 중 AI 묶음도 잡은 비율 (재현율)
    extra       AI 묶음이 잡은 리뷰 중 기존 묶음이 안 잡는 비율 (더 잡은 비율 — 새 표현일 수도, 우연 일치일 수도)
    trap_words  코드 검사(graph/criteria.check_words)에 걸린 단어 수 (고치기 전 첫 묶음 기준 · 최종 기준 둘 다)
    fixes       고친 횟수
  주의: "코드 검사 통과 = 좋은 묶음"이 아님. 검사는 함정(한 글자 · 10% · 이름 조각 · 7개 단어 겹침)만 보고,
        빠뜨린 표현은 못 봄 → 재현율(recall)을 따로 점수로 봄
  실험은 저장하지 않음 (subgraph dry_run). 7개 단어 겹침 검사에서 그 기준 자신의 단어는 뺌 (target)

    python eval/criteria_builder_eval.py --estimate            # 돈 0: 프롬프트 토큰으로 예상 금액
    python eval/criteria_builder_eval.py --push-dataset        # 돈 0: LangSmith 데이터셋 만들기
    python eval/criteria_builder_eval.py --run 2 --yes         # 돈 듦: 앞 2개 기준으로 한 번 (허락받은 뒤에만)
    python eval/criteria_builder_eval.py --run 8 --yes --versions local,v2
"""
import argparse
import json
import sys

sys.path.insert(0, ".")

DATASET = [
    {"raw": "보습", "ref": "v2:보습", "seven": "보습"},
    {"raw": "발림성", "ref": "v2:발림성", "seven": "발림성"},
    {"raw": "백탁 없음", "ref": "v2:백탁없음", "seven": "백탁없음"},
    {"raw": "산뜻함", "ref": "v2:산뜻함", "seven": "산뜻함"},
    {"raw": "향", "ref": "향", "seven": ""},
    {"raw": "흡수", "ref": "흡수", "seven": ""},
    {"raw": "지속력", "ref": "지속력", "seven": ""},
    {"raw": "눈시림", "ref": "눈시림", "seven": ""},
]
DATASET_NAME = "olyoung-criteria-builder"
ONE_CHAR_RULE = True   # 11-30 한 글자 예외를 점수에 적용 (False = 실험 (b) 때 규칙으로 다시 점수)
PRICE = {"gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60)}   # $/1M (11-28 가격표)


def ref_words(ref: str) -> list[str]:
    from rag.retriever import get_conn
    c = get_conn().cursor()
    c.execute("SELECT words FROM aspect_search_words WHERE aspect = %s", (ref,))
    return json.loads(c.fetchone()[0])


def matched(words: list[str], exclude: list[str] | None = None, name: str = "", raw: str = "") -> set:
    """30개 제품 전체 리뷰 중 단어가 든 리뷰 번호 (공백을 지운 글, 제외 낱말을 지운 뒤)
    한 글자 단어는 기준 이름 자체일 때만 (11-30 한 글자 예외, 그 글자의 흔한 다른 낱말은 제외)"""
    from graph.criteria import _corpus, auto_exclude, allowed_one_char
    from graph.needs import compact
    exclude = auto_exclude(words, name, exclude or [], raw)
    ws = [compact(w) for w in words if len(compact(w)) >= 2 or allowed_one_char(compact(w), name, raw)]
    ex = sorted((compact(x) for x in exclude or [] if compact(x)), key=len, reverse=True)
    out = set()
    for i, (_, c) in enumerate(_corpus()):
        for e in ex:
            c = c.replace(e, " ")
        if any(w in c for w in ws):
            out.add(i)
    return out


def score(item: dict, result: dict) -> dict:
    """코드만 (LLM 없음)"""
    from graph.criteria import check_words
    ref = matched(ref_words(item["ref"]), name=item["raw"] if ONE_CHAR_RULE else "")
    d = result.get("draft") or {}
    words = (d.get("pos_words") or []) + (d.get("neg_words") or [])
    ai = matched(words, d.get("exclude"), name=(d.get("name") or item["raw"]) if ONE_CHAR_RULE else "",
                 raw=item["raw"] if ONE_CHAR_RULE else "")
    first = next((h for h in result.get("history", []) if h["step"] == "check"), {"flagged": []})
    final = check_words(d.get("pos_words") or [], d.get("neg_words") or [], d.get("exclude"), skip_seven=item["seven"],
                        name=(d.get("name") or item["raw"]) if ONE_CHAR_RULE else "", raw=item["raw"] if ONE_CHAR_RULE else "")
    return {"recall": round(len(ref & ai) / len(ref), 3) if ref else None,
            "extra": round(len(ai - ref) / len(ai), 3) if ai else None,
            "ref_reviews": len(ref), "ai_reviews": len(ai),
            "trap_words_first": len(first["flagged"]), "trap_words_final": len(final["flagged"]),
            "fixes": result.get("fixes", 0), "status": result.get("status")}


def estimate(n_items: int = 8, versions: int = 3) -> dict:
    """돈 0: 프롬프트를 실제로 채워 토큰을 셈 (출력 토큰 · 고치기 횟수는 가정)"""
    import tiktoken
    from graph.criteria_prompts import get_prompt, DRAFT_NAME, FIX_NAME
    from graph.criteria import existing_names
    from graph.llm import CRITERIA_MODEL
    enc = tiktoken.encoding_for_model("gpt-4o")
    dp, _ = get_prompt(DRAFT_NAME)
    fp, _ = get_prompt(FIX_NAME)
    d_in = len(enc.encode("".join(m.content for m in dp.format_messages(
        raw="지속력", question="닥터지 지속력 어때?", products="닥터지 그린 마일드 업 선 플러스", existing=", ".join(existing_names())))))
    probs = "\n".join(f"- '단어{i}' (칭찬 쪽): 전체 리뷰의 12%에 걸림 (10% 넘음) · 걸린 리뷰 700건 · 예: “" + "가" * 80 + "” / “" + "나" * 80 + "”"
                      for i in range(4))
    f_in = len(enc.encode("".join(m.content for m in fp.format_messages(
        name="지속력", pos_words=["오래가"] * 6, neg_words=["지워져"] * 6, exclude=[], total=5999, problems=probs))))
    d_out, f_out = 260, 120          # 가정: 구조화 출력 (이름 · 단어 12개 안팎 · 설명 3문장)
    fixes = 1.0                      # 가정: 기준당 평균 고치기 1번 (최대 2번)
    pin, pout = PRICE[CRITERIA_MODEL]
    per_item_in, per_item_out = d_in + fixes * f_in, d_out + fixes * f_out
    usd_item = per_item_in / 1e6 * pin + per_item_out / 1e6 * pout
    calls = n_items * versions * (1 + fixes)
    return {"model": CRITERIA_MODEL, "draft_in": d_in, "fix_in": f_in, "assume_out": {"draft": d_out, "fix": f_out},
            "assume_fixes": fixes, "per_item_usd": round(usd_item, 4), "items": n_items, "versions": versions,
            "calls": calls, "tokens_in": round(n_items * versions * per_item_in), "tokens_out": round(n_items * versions * per_item_out),
            "usd": round(usd_item * n_items * versions, 3), "usd_worst_2fix": round(
                ((d_in + 2 * f_in) / 1e6 * pin + (d_out + 2 * f_out) / 1e6 * pout) * n_items * versions, 3)}


def push_dataset():
    from langsmith import Client
    c = Client()
    if c.has_dataset(dataset_name=DATASET_NAME):
        ds = c.read_dataset(dataset_name=DATASET_NAME)
        return {"dataset": DATASET_NAME, "id": str(ds.id), "created": False}
    ds = c.create_dataset(DATASET_NAME, description="기준 만들기 도구: 단어 묶음이 이미 있는 기준 8개를 처음 보는 기준으로 (11-30)")
    for it in DATASET:
        c.create_example(inputs={"raw": it["raw"], "question": f"닥터지 {it['raw']} 어때?"},
                         outputs={"ref_aspect": it["ref"], "ref_words": ref_words(it["ref"]), "seven": it["seven"]},
                         dataset_id=ds.id)
    return {"dataset": DATASET_NAME, "id": str(ds.id), "created": True, "examples": len(DATASET)}


def run(n: int, limit_usd: float = 0.10):
    """돈 듦 — 허락받은 뒤에만 (--yes). 실제 토큰을 세고, 누적 금액이 limit_usd를 넘으면 멈춤
    크레딧 부족 · 429는 그 자리에서 멈춤 (예외를 그대로 올림)"""
    from langchain_core.callbacks import get_usage_metadata_callback
    from graph import criteria_builder as B
    from graph.llm import CRITERIA_MODEL
    pin, pout = PRICE[CRITERIA_MODEL]
    out, total = [], {"input": 0, "output": 0, "calls": 0, "usd": 0.0}
    for it in DATASET[:n]:
        with get_usage_metadata_callback() as cb:
            st = B.subgraph().invoke({"raw": it["raw"], "question": f"닥터지 {it['raw']} 어때?", "products": [],
                                      "dry_run": True, "target": it["seven"] or it["raw"]})
        u = {"input": sum(v.get("input_tokens", 0) for v in cb.usage_metadata.values()),
             "output": sum(v.get("output_tokens", 0) for v in cb.usage_metadata.values())}
        u["calls"] = 1 + st["result"].get("fixes", 0)
        u["usd"] = round(u["input"] / 1e6 * pin + u["output"] / 1e6 * pout, 5)
        for k in total:
            total[k] += u[k]
        res = st["result"]
        out.append({"raw": it["raw"], "usage": u, "result": res, "score": score(it, res)})
        print(it["raw"], u, out[-1]["score"], flush=True)
        if total["usd"] > limit_usd:
            print(f"누적 ${total['usd']:.4f}가 한도 ${limit_usd}를 넘어 멈춤", flush=True)
            break
    total["usd"] = round(total["usd"], 5)
    return {"model": CRITERIA_MODEL, "total": total, "items": out}


def run_ls(versions: list[str], raws: list[str], limit_usd: float = 0.20) -> dict:
    """
    돈 듦 — LangSmith 실험으로 (langsmith.evaluate). 버전마다 실험 하나: criteria-builder-{버전}-…
      데이터 = 데이터셋 olyoung-criteria-builder에서 raws만
      target = 서브그래프 dry_run (저장 안 함), 프롬프트 버전 = CRITERIA_PROMPT_TAG
      evaluator = score() (코드만) → recall · extra · trap_words_first · trap_words_final · fixes
      프로젝트는 환경 변수로 넣지 않음 (evaluate가 실험 프로젝트를 코드에서 정함 — .env의 에이전트 주소와 겹치지 않음)
      버전 하나가 끝날 때마다 실제 토큰으로 누적 금액을 보고, limit_usd를 넘으면 다음 버전을 돌리지 않음
    """
    import os
    from langsmith import Client, evaluate
    from langchain_core.callbacks import get_usage_metadata_callback
    from graph import criteria_builder as B
    from graph.llm import CRITERIA_MODEL
    pin, pout = PRICE[CRITERIA_MODEL]
    c = Client()
    exs = [e for e in c.list_examples(dataset_name=DATASET_NAME) if e.inputs["raw"] in raws]
    by_raw = {it["raw"]: it for it in DATASET}
    out = {"model": CRITERIA_MODEL, "versions": {}, "total": {"input": 0, "output": 0, "usd": 0.0}, "stopped": None}

    def target(inputs: dict) -> dict:
        it = by_raw[inputs["raw"]]
        with get_usage_metadata_callback() as cb:
            st = B.subgraph().invoke({"raw": it["raw"], "question": inputs.get("question", ""), "products": [],
                                      "dry_run": True, "target": it["seven"] or it["raw"]})
        u = {"input": sum(v.get("input_tokens", 0) for v in cb.usage_metadata.values()),
             "output": sum(v.get("output_tokens", 0) for v in cb.usage_metadata.values())}
        return {"result": st["result"], "usage": u}

    def evaluator(run, example) -> dict:
        it = by_raw[example.inputs["raw"]]
        sc = score(it, run.outputs["result"])
        return {"results": [{"key": k, "score": sc[k]} for k in ("recall", "extra", "trap_words_first", "trap_words_final", "fixes")
                            if sc[k] is not None]}

    for v in versions:
        os.environ["CRITERIA_PROMPT_TAG"] = v
        res = evaluate(target, data=exs, evaluators=[evaluator], experiment_prefix=f"criteria-builder-{v}",
                       metadata={"prompt_version": v, "model": CRITERIA_MODEL, "dry_run": True},
                       max_concurrency=2, client=c)
        rows = []
        for r in res:
            o = r["run"].outputs
            raw = r["example"].inputs["raw"]
            if not o or "result" not in o:     # 실행 오류 (크레딧 · 429 등) → 기록하고 멈춤
                err = str(getattr(r["run"], "error", "") or "")[:300]
                rows.append({"raw": raw, "error": err})
                out["stopped"] = f"{v} · {raw} 실행 오류: {err}"
                continue
            u = o["usage"]
            usd = u["input"] / 1e6 * pin + u["output"] / 1e6 * pout
            out["total"]["input"] += u["input"]; out["total"]["output"] += u["output"]; out["total"]["usd"] += usd
            rows.append({"raw": raw, "usage": u, "usd": round(usd, 5), "score": score(by_raw[raw], o["result"]),
                         "result": o["result"]})
        out["versions"][v] = {"experiment": res.experiment_name, "items": sorted(rows, key=lambda x: raws.index(x["raw"]))}
        print(v, res.experiment_name, f"누적 ${out['total']['usd']:.4f}", flush=True)
        if out["stopped"]:
            break
        if out["total"]["usd"] > limit_usd:
            out["stopped"] = f"누적 ${out['total']['usd']:.4f}가 한도 ${limit_usd}를 넘어 {v} 뒤에서 멈춤"
            break
    out["total"]["usd"] = round(out["total"]["usd"], 5)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--push-dataset", action="store_true")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.estimate:
        print(json.dumps({"2개 1버전": estimate(2, 1), "8개 3버전": estimate(8, 3)}, ensure_ascii=False, indent=1))
    if a.push_dataset:
        print(push_dataset())
    if a.run:
        if not a.yes:
            raise SystemExit("LLM 비용이 드는 실험이에요. 허락받은 뒤 --yes를 붙여 실행하세요.")
        res = run(a.run)
        json.dump(res, open("eval/stage_logs/criteria_builder_eval.json", "w"), ensure_ascii=False, indent=1, default=str)
