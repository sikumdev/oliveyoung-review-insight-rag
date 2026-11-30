"""
eval/cost_meter.py
돈 드는 확인을 돌릴 때 실제 토큰 · 금액을 모델별로 세는 감싸개 (11-30)
  - langchain get_usage_metadata_callback으로 모든 LLM 호출의 usage_metadata를 모음 (모델 이름별)
  - rag/instant의 ThreadPoolExecutor(판별 병렬)는 contextvars를 넘기지 않아 콜백이 빠지므로, 실행하는 동안
    문맥을 복사해 넘기는 실행기로 바꿔 끼움
  - 크레딧 부족 · 결제 한도 오류가 나오면 바로 멈추게 OpenAI 호출을 감쌈 (CreditStop)
    python eval/cost_meter.py <이름> -- <실행할 스크립트> [인자…]   → eval/stage_logs/cost_<이름>.json
"""
import contextvars
import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00), "text-embedding-3-small": (0.02, 0.0)}


class CtxExecutor(ThreadPoolExecutor):
    def submit(self, fn, /, *a, **k):
        ctx = contextvars.copy_context()
        return super().submit(ctx.run, fn, *a, **k)

    def map(self, fn, *its, **k):
        ctx = contextvars.copy_context()
        return super().map(lambda *x: ctx.copy().run(fn, *x), *its, **k)


class CreditStop(SystemExit):
    pass


def usd_of(usage: dict) -> tuple[float, dict]:
    total, per = 0.0, {}
    for model, u in usage.items():
        key = next((k for k in sorted(PRICE, key=len, reverse=True) if model.startswith(k)), None)
        pin, pout = PRICE.get(key, (2.50, 10.00))     # 모르는 모델은 비싼 쪽으로
        usd = u.get("input_tokens", 0) / 1e6 * pin + u.get("output_tokens", 0) / 1e6 * pout
        per[model] = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0), "usd": round(usd, 5)}
        total += usd
    return round(total, 5), per


def main():
    name = sys.argv[1]
    i = sys.argv.index("--")
    script, args = sys.argv[i + 1], sys.argv[i + 2:]
    from dotenv import load_dotenv
    load_dotenv(".env")
    import rag.instant as I
    I.ThreadPoolExecutor = CtxExecutor
    import openai
    orig = openai.resources.chat.completions.Completions.create

    def guarded(self, *a, **k):
        try:
            return orig(self, *a, **k)
        except Exception as e:
            m = str(e)
            if "insufficient_quota" in m or "credit_balance" in m or "billing" in m.lower():
                raise CreditStop(f"크레딧 · 결제 한도: {m[:300]}")
            raise
    openai.resources.chat.completions.Completions.create = guarded
    from langchain_core.callbacks import get_usage_metadata_callback
    err = None
    with get_usage_metadata_callback() as cb:
        sys.argv = [script] + args
        try:
            runpy.run_path(script, run_name="__main__")
        except CreditStop as e:
            err = str(e)
        except SystemExit as e:
            if e.code not in (0, None):
                err = f"exit {e.code}"
        except Exception as e:   # 11-30: 스크립트가 오류로 멈추면 금액이 저장되지 않았음 → 오류도 금액과 같이 남김
            import traceback
            err = f"{type(e).__name__}: {str(e)[:200]}"
            traceback.print_exc()
    total, per = usd_of(cb.usage_metadata)
    out = {"name": name, "script": script, "args": args, "usd": total, "per_model": per, "error": err}
    json.dump(out, open(f"eval/stage_logs/cost_{name}.json", "w"), ensure_ascii=False, indent=1)
    print("COST", json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
