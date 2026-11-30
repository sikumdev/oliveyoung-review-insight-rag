"""
graph/llm.py
LLM 싱글톤 — 순환 임포트 방지를 위해 nodes.py에서 분리

사용:
    from graph.llm import get_llm
"""

from langchain_openai import ChatOpenAI

_llm: ChatOpenAI | None = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        # tags=["nostream"]: 노드 안의 LLM 호출(구조화 출력 JSON 등)이 Studio 대화창에
        # 토큰 스트림으로 노출되지 않게 함. 최종 답변은 state의 messages로 표시됨.
        # (2026-11: langgraph-api 0.19로 올린 뒤 내부 JSON이 대화창에 보여서 추가)
        _llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, tags=["nostream"], timeout=60, max_retries=2)
    return _llm


# 리뷰 판별(미리 집계 재분류 data/relabel_v2.py · 즉석 판별 rag/instant.py)에 쓰는 모델 — 한 곳에서 정함
#   11-28 사용자 결정 (가): 판별 정확도 시험(eval/stage_logs/model_judge_test.md)에서 gpt-4o 87% > gpt-4o-mini 82% → gpt-4o
#   답변 문장 · intake · 에이전트는 get_llm()의 gpt-4o-mini 그대로
JUDGE_MODEL = "gpt-4o"
_judge: ChatOpenAI | None = None


def get_judge_llm() -> ChatOpenAI:
    global _judge
    if _judge is None:
        _judge = ChatOpenAI(model=JUDGE_MODEL, temperature=0, tags=["nostream"], timeout=90, max_retries=2)
    return _judge


# 기준 만들기 도구(graph/criteria_builder.py)가 단어 묶음 · 판별 설명을 만들 때 쓰는 모델 — JUDGE_MODEL과 따로 바꿀 수 있게 (11-30)
CRITERIA_MODEL = "gpt-4o"
_criteria: ChatOpenAI | None = None


def get_criteria_llm() -> ChatOpenAI:
    global _criteria
    if _criteria is None:
        _criteria = ChatOpenAI(model=CRITERIA_MODEL, temperature=0, tags=["nostream"], timeout=90, max_retries=2)
    return _criteria
