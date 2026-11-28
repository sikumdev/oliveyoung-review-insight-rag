"""
eval/graph_runner.py
그래프를 대화처럼 끝까지 실행하는 공용 실행기 (회귀 테스트 · 워크플로 대 에이전트 측정에서 씀)

- turns: 사용자 말 목록. 그래프가 되묻기(interrupt)로 멈춰 있으면 다음 말을 답(Command(resume=...))으로 보냄
- 턴마다 기록: 최종 답변, 되묻기 문구, state 값, 걸린 시간, LLM 호출 수 · 토큰, 검색 호출 수
"""

import os
import time
import uuid
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("LANGSMITH_TRACING", "false")

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402


class CallCounter(BaseCallbackHandler):
    """LLM 호출 수 · 토큰 세기 (구조화 출력 · 일반 호출 모두)"""

    def __init__(self):
        self.llm_calls = 0
        self.tokens = 0

    def on_chat_model_start(self, serialized, messages, **kw):
        self.llm_calls += 1

    def on_llm_end(self, response, **kw):
        try:
            for gens in response.generations:
                for g in gens:
                    um = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                    self.tokens += um.get("total_tokens", 0)
        except Exception:
            pass


SEARCH_COUNT = {"n": 0}
LLM_COUNT = {"n": 0, "tokens": 0}


def _patch_llm_counter():
    """
    ChatOpenAI 호출 수를 모델 클래스에서 직접 센다 (스레드 안에서 부른 LLM도 잡힘)
    콜백은 ThreadPoolExecutor 안의 호출(이전 비교의 제품별 요약 등)에 전달되지 않아 적게 세어짐
    """
    from langchain_openai.chat_models.base import BaseChatOpenAI
    if getattr(BaseChatOpenAI, "_counted", False):
        return
    gen, stream = BaseChatOpenAI._generate, BaseChatOpenAI._stream

    def _generate(self, *a, **k):
        LLM_COUNT["n"] += 1
        r = gen(self, *a, **k)
        try:
            LLM_COUNT["tokens"] += (r.llm_output or {}).get("token_usage", {}).get("total_tokens", 0) or 0
        except Exception:
            pass
        return r

    def _stream(self, *a, **k):
        LLM_COUNT["n"] += 1
        yield from stream(self, *a, **k)
    BaseChatOpenAI._generate, BaseChatOpenAI._stream = _generate, _stream
    BaseChatOpenAI._counted = True


def _patch_search_counter():
    """
    DB 접속 수를 센다 (범위 밖 질문에서 검색 0회 확인용)
    retriever의 함수들은 호출할 때 모듈의 get_conn을 찾으므로 여기만 감싸면 모든 검색이 잡힘
    (통계 캐시는 처음 한 번만 읽으므로 warm_up() 뒤에는 검색만 남음)
    """
    import rag.retriever as R
    if getattr(R, "_counted", False):
        return
    orig = R.get_conn

    def counted():
        SEARCH_COUNT["n"] += 1
        return orig()
    R.get_conn = counted
    R._counted = True


def warm_up():
    from rag.retriever import get_embeddings, load_product_stats, load_review_summary, load_review_months
    get_embeddings(); load_product_stats(); load_review_summary(); load_review_months()


def last_ai_text(values: dict) -> str:
    for m in reversed(values.get("messages", [])):
        if getattr(m, "type", "") == "ai":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def run_turns(graph, turns: list[str], thread_id: str | None = None) -> list[dict]:
    """대화 실행 → 턴별 기록 목록"""
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    out = []
    n_ai_before = 0
    for text in turns:
        counter = CallCounter()
        cfg = {**config, "callbacks": [counter]}
        snap = graph.get_state(config)
        waiting = bool(snap.next) and any(t.interrupts for t in snap.tasks)
        SEARCH_COUNT["n"] = 0
        LLM_COUNT["n"] = 0
        LLM_COUNT["tokens"] = 0
        t0 = time.time()
        if waiting:
            graph.invoke(Command(resume=text), cfg)
        else:
            graph.invoke({"messages": [HumanMessage(content=text)]}, cfg)
        dt = time.time() - t0
        snap = graph.get_state(config)
        ask = ""
        for t in snap.tasks:
            for it in t.interrupts:
                v = it.value
                ask = v.get("question", "") if isinstance(v, dict) else str(v)
        values = snap.values
        if "answer_meta" in values or "blocks" in values:
            # 에이전트 그래프 (요청 C, 11-28): 워크플로와 같은 키로 읽게 맞춤
            #   되묻기 = answer_meta.kind == "ask"의 question (에이전트는 interrupt를 쓰지 않음)
            #   tool_result = 이번 턴 마지막 블록 (워크플로는 한 턴에 도구 결과가 하나)
            values = dict(values)
            meta = values.get("answer_meta") or {}
            if meta.get("kind") == "ask" and not ask:
                ask = meta.get("question", "")
            blocks = [b for b in values.get("blocks", []) if b.get("turn") == values.get("turn")]
            values["tool_result"] = ({"status": "ok", "data": blocks[-1]["data"], "markdown": blocks[-1]["markdown"],
                                      "notices": blocks[-1].get("notices", [])} if blocks else {})
            values["agent_blocks"] = blocks
        ais = [m for m in values.get("messages", []) if getattr(m, "type", "") == "ai"]
        answer = last_ai_text(values) if len(ais) > n_ai_before else ""
        n_ai_before = len(ais)
        out.append({
            "user": text,
            "answer": answer,
            "ask": ask,
            "values": values,
            "seconds": round(dt, 2),
            "llm_calls": max(counter.llm_calls, LLM_COUNT["n"]),
            "tokens": max(counter.tokens, LLM_COUNT["tokens"]),
            "searches": SEARCH_COUNT["n"],
        })
    return out


_patch_search_counter()
_patch_llm_counter()
