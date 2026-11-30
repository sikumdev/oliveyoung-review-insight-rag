"""
graph/summary_prompts.py
제품 평가 요약 글 프롬프트 (요약 도구의 LLM 1번) — 버전 관리 · LangSmith (11-30)
  v1 = graph/prompts.SUMMARY_WRITE_SYSTEM · SUMMARY_WRITE_HUMAN 그대로 (11-30까지 운영)
  v2 = v1 + 코드가 센 기준별 칭찬 · 불만 숫자({numbers})를 주고, 숫자와 반대되는 말 금지 · 불만 30% 이상 기준은 아쉬운 점에 반드시
       (닥터지 백탁 칭찬 65% · 불만 35%인데 총평이 '백탁이 적고'라고 쓴 문제 — 사용자 결정 (가))
  코드는 get_prompt()로 LangSmith 'olyoung-summary-write:{태그}'를 받고, 못 받으면 저장소의 같은 글
"""
import hashlib
import os

from langchain_core.prompts import ChatPromptTemplate

NAME = "olyoung-summary-write"
DEFAULT_TAG = "v3"
NEG_MUST = 30          # 불만이 이 % 이상인 기준은 아쉬운 점에 반드시 (설계 값)

NUMBER_RULES = f"""- 아래 '기준별 칭찬 · 불만'은 코드가 센 숫자입니다. 이 숫자와 반대되는 말은 쓰지 않습니다
  (불만이 많은 기준을 '적다 · 없다 · 거의 없다'고 하지 않고, 칭찬이 적은 기준을 장점으로 내세우지 않음)
- 불만이 {NEG_MUST}% 이상인 기준은 cons(아쉬운 점)에 반드시 넣습니다 (그 기준을 말한 불만 리뷰 내용으로)
- 숫자(%, 건수)는 글에 쓰지 않습니다"""

NUMBERS_HUMAN = """
기준별 칭찬 · 불만 (코드가 셈, 그 기준을 말한 리뷰 중):
{numbers}"""


# v3 (11-30 사용자 결정): focus(물은 기준 한두 문장)에도 숫자 규칙 — v2에서 총평 · 아쉬운 점은 맞았지만 focus가
#   '백탁이 없어서'(불만 47%) · '약간 있지만'(불만 72%)처럼 숫자와 반대 · 줄여 말함 (eval/stage_logs/check_summary_vs_numbers.json)
FOCUS_RULE = f"""- focus(물은 기준 문장)는 코드가 센 그 기준의 칭찬 · 불만 숫자와 같은 방향으로 씁니다
  불만이 {NEG_MUST}% 이상이면 불만을 먼저 쓰고, '없다 · 거의 없다 · 약간'처럼 숫자와 반대되거나 줄여 말하는 표현은 쓰지 않습니다
  칭찬 · 불만이 비슷하면 둘 다 있다고 씁니다
  (형식 예: 칭찬 40% · 불만 60%인 기준 → "○○가 아쉽다는 리뷰가 더 많고, 괜찮다는 리뷰도 있어요")"""
FOCUS_DESC_V3 = ("물은 기준이 있으면: 그 기준에 대한 리뷰 반응 1~2문장. 코드가 센 그 기준의 칭찬 · 불만 숫자와 같은 방향으로 "
                 f"(불만 {NEG_MUST}% 이상이면 불만 먼저, '없다 · 거의 없다 · 약간'처럼 반대되거나 줄여 말하지 않음, 비슷하면 둘 다). 없으면 빈 문자열")


def result_model(version: str):
    """버전마다 구조화 출력 모델 (v3부터 focus 칸 설명이 다름 — v1 · v2는 graph/prompts.SummaryWriteResult 그대로)"""
    from pydantic import Field
    from graph.prompts import SummaryWriteResult
    if version in ("v1", "v2"):
        return SummaryWriteResult

    class SummaryWriteResultV3(SummaryWriteResult):
        focus: str = Field(default="", description=FOCUS_DESC_V3)
    return SummaryWriteResultV3


def texts(version: str) -> tuple[str, str]:
    from graph.prompts import SUMMARY_WRITE_SYSTEM, SUMMARY_WRITE_HUMAN
    if version == "v1":
        return SUMMARY_WRITE_SYSTEM, SUMMARY_WRITE_HUMAN
    if version == "v2":
        return SUMMARY_WRITE_SYSTEM + "\n" + NUMBER_RULES, SUMMARY_WRITE_HUMAN + NUMBERS_HUMAN
    if version == "v3":
        return SUMMARY_WRITE_SYSTEM + "\n" + NUMBER_RULES + "\n" + FOCUS_RULE, SUMMARY_WRITE_HUMAN + NUMBERS_HUMAN
    raise KeyError(version)


VERSION_NOTES = {"v1": "11-30까지 운영 글 (숫자 없음)",
                 "v2": "v1 + 기준별 칭찬 · 불만 숫자, 숫자와 반대되는 말 금지, 불만 30% 이상 기준은 아쉬운 점에 반드시 (11-30)",
                 "v3": "v2 + focus(물은 기준 문장)도 숫자와 같은 방향 · 불만 30% 이상이면 불만 먼저 · 반대 · 줄여 말하기 금지, focus 칸 설명도 (운영 기본, 11-30)"}


def local(version: str) -> ChatPromptTemplate:
    sys_t, hum_t = texts(version)
    return ChatPromptTemplate.from_messages([("system", sys_t), ("human", hum_t)])


def _sha(version: str) -> str:
    return hashlib.sha1("".join(m.prompt.template for m in local(version).messages).encode()).hexdigest()[:8]


_CACHE: dict = {}


def current_tag() -> str:
    return os.environ.get("SUMMARY_PROMPT_TAG", DEFAULT_TAG)


def get_prompt() -> tuple[ChatPromptTemplate, str]:
    """→ (프롬프트, prompt_ref). 태그 = SUMMARY_PROMPT_TAG(기본 DEFAULT_TAG)"""
    tag = os.environ.get("SUMMARY_PROMPT_TAG", DEFAULT_TAG)
    if tag in _CACHE:
        return _CACHE[tag]
    out = (local(tag), f"local:{NAME}:{tag}:{_sha(tag)}")
    try:
        from langsmith import Client
        c = Client()
        p = c.pull_prompt(f"{NAME}:{tag}")
        commit = c.pull_prompt_commit(f"{NAME}:{tag}").commit_hash[:8]
        out = (p, f"langsmith:{NAME}:{commit}")
    except Exception:
        pass
    _CACHE[tag] = out
    return out


def numbers_text(metrics: list[dict]) -> str:
    """요약에 보이는 기준들의 칭찬 · 불만 (숫자 있는 것만) — 프롬프트 {numbers}"""
    lines = []
    for m in metrics:
        if m.get("pct") is None:
            continue
        neg = m.get("neg_pct") if m.get("neg_pct") is not None else 100 - m["pct"]
        cnt = f" (칭찬 {m['pos_n']}건 · 불만 {m['neg_n']}건)" if m.get("pos_n") is not None else f" (언급 {m.get('mention')}건)"
        lines.append(f"- {m['label']}: 칭찬 {m['pct']}% · 불만 {neg}%{cnt}")
    return "\n".join(lines) or "(숫자 있는 기준 없음)"
