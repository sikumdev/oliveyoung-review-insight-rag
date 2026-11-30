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
DEFAULT_TAG = "v6"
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


# v4 (12-01 사용자 결정 · 시니어 검토안): 판정(양 · 비교 표현)은 코드(lead)만, AI는 리뷰에 나온 이유 · 상황만
#   v3에서 형식 예를 그대로 베껴 칭찬이 더 많은 기준에도 '아쉽다는 리뷰가 더 많고'로 씀 → 형식 예를 지우고 양 표현을 막음
V4_RULES = f"""- 판정(어느 쪽이 더 많은지 · 대부분 · 적다 같은 양이나 비교)은 코드가 이미 화면에 썼습니다. 당신은 리뷰에 나온 이유와 상황만 씁니다
- focus · pros · cons에 양 · 비교 표현(더 많다 · 대부분 · 거의 · 약간 · 조금 · 살짝 · 다소 · 일부 · 몇몇 등)을 쓰지 않습니다
  불만을 줄여 말하거나(약간 있다) 칭찬을 부풀려 말하지 않습니다
- focus: 그 기준을 칭찬한 이유와 불만인 이유를 리뷰 내용으로. 한쪽 리뷰가 없으면 그쪽은 생략합니다
- 불만이 {NEG_MUST}% 이상인 기준은 pros(좋은 점)에 내세우지 않습니다"""
LEAD_HUMAN = """
판정 (코드, 이미 화면에 나감 — 이와 어긋나는 말을 쓰지 않음): {lead}"""
FOCUS_DESC_V4 = "물은 기준이 있으면: 그 기준에 대해 칭찬한 이유와 불만인 이유를 리뷰 내용으로. 양 · 비교 표현은 쓰지 않음(판정은 코드가 씀). 한쪽 리뷰가 없으면 그쪽은 생략. 없으면 빈 문자열"
PROS_DESC_V4 = f"좋은 점 2~3개 (각 1문장, 리뷰에 나온 이유 · 상황). 양 · 비교 표현 없이. 불만이 {NEG_MUST}% 이상인 기준은 넣지 않음"
CONS_DESC_V4 = "아쉬운 점 1~2개 (각 1문장, 리뷰에 나온 이유 · 상황). 양 · 비교 표현이나 줄여 말하기(약간 · 조금) 없이. 리뷰에 없으면 '눈에 띄는 단점은 적어요'"


# v5 (12-01 사용자 결정 · 시니어 3명 안, 마지막 한 번): 하나로 정리한 글 (v1 덧붙인 규칙 · 금지 단어 목록 없음)
#   - focus를 두 칸(praise_reasons · complaint_reasons)으로, 코드가 머리말을 붙여 잇고 빈 칸은 숨김
#   - 숫자 · 판정(lead)은 입력에서 뺌: v4에서 숫자 · 판정 줄을 받으면 그걸 다시 '많아요 · 일부'로 옮겨 씀 (dev 34번)
#     대신 코드가 숫자로 정한 두 목록만 줌 — 좋은 점에 쓸 수 있는 기준(불만 30% 미만) · 아쉬운 점에 꼭 넣을 기준(30% 이상)
#   - pros는 {criterion, reason}, criterion은 첫 목록 안에서 (스키마 설명). 목록 밖 criterion은 채점으로만 봄
V5_SYSTEM = """당신은 올리브영 실구매 리뷰로 선크림 한 제품을 정리하는 도우미입니다.
판정(어느 쪽 리뷰가 더 많은지)과 숫자는 코드가 화면에 따로 씁니다. 당신은 리뷰에 적힌 이유와 상황만 옮깁니다.
- 주어진 리뷰에 있는 내용만 씁니다. 리뷰에 없는 내용은 추측하지 않습니다
- 모든 칸은 왜 그렇게 느꼈는지, 어떤 때 그랬는지를 씁니다 (~라서, ~할 때, ~한 피부에서)
- 리뷰가 몇 개인지, 어느 쪽 리뷰가 더 많은지는 어느 칸에도 쓰지 않습니다
- praise_reasons · complaint_reasons: 물은 기준에 대해서만. 그 기준을 칭찬한 리뷰가 든 이유, 불만인 리뷰가 든 이유를 각각 짧은 구로. 그쪽 리뷰가 없으면 빈 목록
- pros: '좋은 점에 쓸 수 있는 기준'에 있는 기준만 고르고, 그 기준을 칭찬한 리뷰에 적힌 이유를 씁니다
- cons: '아쉬운 점에 꼭 넣을 기준'은 모두 넣고, 그 기준의 불만 리뷰에 적힌 이유를 씁니다
- 물은 기준이 "없음"이면 praise_reasons · complaint_reasons · others는 비웁니다
- 친근한 존댓말 (~요 체)"""
V5_HUMAN = """제품: {name}
질문: {question}
물은 기준: {focus}
리뷰 조건: {condition}
좋은 점에 쓸 수 있는 기준 (코드가 고름): {allowed_pros}
아쉬운 점에 꼭 넣을 기준 (코드가 고름): {must_cons}

리뷰:
{reviews}"""
PRAISE_DESC_V5 = "물은 기준을 칭찬한 리뷰에 적힌 이유 · 상황, 짧은 구 1~3개. 그쪽 리뷰가 없거나 물은 기준이 없으면 []"
COMPLAINT_DESC_V5 = "물은 기준에 불만인 리뷰에 적힌 이유 · 상황, 짧은 구 1~3개. 그쪽 리뷰가 없거나 물은 기준이 없으면 []"
PRO_CRIT_DESC_V5 = "'좋은 점에 쓸 수 있는 기준'에 있는 이름 하나를 그대로"
PRO_REASON_DESC_V5 = "그 기준을 칭찬한 리뷰에 적힌 이유 · 상황 1문장"
PROS_DESC_V5 = "좋은 점 2~3개. 기준은 '좋은 점에 쓸 수 있는 기준' 안에서만. 그 목록이 비었으면 []"
CONS_DESC_V5 = "아쉬운 점 1~2개 (각 1문장, 불만 리뷰에 적힌 이유 · 상황). '아쉬운 점에 꼭 넣을 기준'은 모두 포함. 불만 리뷰가 없으면 '눈에 띄는 단점은 적어요'"


# v6 (12-01 사용자 결정 · 시니어 3명 검토): 역할 나눔 — 좋은 점 · 아쉬운 점 · focus는 코드(DB 라벨로 고른 리뷰 인용),
#   AI는 총평(overall) 한 문장만. 입력 리뷰마다 [기준 칭찬] · [기준 불만] 표시(코드 라벨), 숫자 · 판정 문장은 주지 않고 두 목록만
V6_SYSTEM = """당신은 올리브영 실구매 리뷰로 선크림 한 제품의 총평 한 문장을 쓰는 도우미입니다.
숫자, 판정, 좋은 점 · 아쉬운 점 리뷰는 코드가 화면에 따로 보여 줍니다. 당신은 overall 한 문장만 씁니다.
- 리뷰 앞의 [기준 칭찬] · [기준 불만]은 그 리뷰가 그 기준을 칭찬했는지 불만인지 코드가 붙인 표시입니다
- 리뷰로 보아 어떤 피부, 어떤 때 쓰기 맞는지를 씁니다 (~한 분께, ~할 때)
- '아쉬운 점에 꼭 넣을 기준'은 장점으로 쓰지 않습니다. 그 기준이 있으면 그것이 걸리는 분이 누구인지 함께 씁니다
- 리뷰가 몇 개인지, 어느 쪽 리뷰가 더 많은지는 쓰지 않습니다
- 주어진 리뷰에 있는 내용만, 친근한 존댓말 (~요 체)"""
V6_HUMAN = V5_HUMAN
OVERALL_DESC_V6 = "총평 1문장: 리뷰로 보아 어떤 피부 · 어떤 때 쓰기 맞는지 ('아쉬운 점에 꼭 넣을 기준'은 장점으로 쓰지 않음)"


def criteria_lists(metrics: list[dict]) -> tuple[str, str]:
    """요약에 보이는 기준 → (좋은 점에 쓸 수 있는 기준, 아쉬운 점에 꼭 넣을 기준) 글 — 숫자 있는 기준만, 기준 NEG_MUST %"""
    ok, must = [], []
    for m in metrics:
        if m.get("pct") is None:
            continue
        neg = m.get("neg_pct") if m.get("neg_pct") is not None else 100 - m["pct"]
        (must if neg >= NEG_MUST else ok).append(m["label"])
    ok, must = list(dict.fromkeys(ok)), list(dict.fromkeys(must))
    return ", ".join(ok) or "(없음)", ", ".join(must) or "(없음)"


def join_focus(praise: list[str], complaint: list[str]) -> str:
    """두 칸 → 화면 · 답 글의 focus 줄 (코드가 머리말만 붙임, 빈 칸은 숨김)"""
    parts = []
    if [x for x in praise or [] if x.strip()]:
        parts.append("칭찬한 이유: " + " · ".join(x.strip() for x in praise if x.strip()))
    if [x for x in complaint or [] if x.strip()]:
        parts.append("불만인 이유: " + " · ".join(x.strip() for x in complaint if x.strip()))
    return " / ".join(parts)


def result_model(version: str):
    """버전마다 구조화 출력 모델 (v3부터 focus 칸 설명이 다름 — v1 · v2는 graph/prompts.SummaryWriteResult 그대로)"""
    from pydantic import Field
    from graph.prompts import SummaryWriteResult
    if version in ("v1", "v2"):
        return SummaryWriteResult

    if version == "v3":
        class SummaryWriteResultV3(SummaryWriteResult):
            focus: str = Field(default="", description=FOCUS_DESC_V3)
        return SummaryWriteResultV3

    if version == "v6":
        from pydantic import BaseModel

        class SummaryWriteResultV6(BaseModel):
            overall: str = Field(description=OVERALL_DESC_V6)
        return SummaryWriteResultV6

    if version == "v5":
        from pydantic import BaseModel

        class ProItemV5(BaseModel):
            criterion: str = Field(description=PRO_CRIT_DESC_V5)
            reason: str = Field(description=PRO_REASON_DESC_V5)

        class SummaryWriteResultV5(BaseModel):
            praise_reasons: list[str] = Field(default_factory=list, description=PRAISE_DESC_V5)
            complaint_reasons: list[str] = Field(default_factory=list, description=COMPLAINT_DESC_V5)
            pros: list[ProItemV5] = Field(description=PROS_DESC_V5)
            cons: list[str] = Field(description=CONS_DESC_V5)
            others: str = Field(default="", description=SummaryWriteResult.model_fields["others"].description)
            overall: str = Field(description="총평 1문장: 리뷰로 보아 어떤 피부 · 상황의 분께 맞는지")
        return SummaryWriteResultV5

    class SummaryWriteResultV4(SummaryWriteResult):
        focus: str = Field(default="", description=FOCUS_DESC_V4)
        pros: list[str] = Field(description=PROS_DESC_V4)
        cons: list[str] = Field(description=CONS_DESC_V4)
    return SummaryWriteResultV4


def texts(version: str) -> tuple[str, str]:
    from graph.prompts import SUMMARY_WRITE_SYSTEM, SUMMARY_WRITE_HUMAN
    if version == "v1":
        return SUMMARY_WRITE_SYSTEM, SUMMARY_WRITE_HUMAN
    if version == "v2":
        return SUMMARY_WRITE_SYSTEM + "\n" + NUMBER_RULES, SUMMARY_WRITE_HUMAN + NUMBERS_HUMAN
    if version == "v3":
        return SUMMARY_WRITE_SYSTEM + "\n" + NUMBER_RULES + "\n" + FOCUS_RULE, SUMMARY_WRITE_HUMAN + NUMBERS_HUMAN
    if version == "v4":
        return SUMMARY_WRITE_SYSTEM + "\n" + NUMBER_RULES + "\n" + V4_RULES, SUMMARY_WRITE_HUMAN + NUMBERS_HUMAN + LEAD_HUMAN
    if version == "v5":
        return V5_SYSTEM, V5_HUMAN
    if version == "v6":
        return V6_SYSTEM, V6_HUMAN
    raise KeyError(version)


VERSION_NOTES = {"v1": "11-30까지 운영 글 (숫자 없음)",
                 "v2": "v1 + 기준별 칭찬 · 불만 숫자, 숫자와 반대되는 말 금지, 불만 30% 이상 기준은 아쉬운 점에 반드시 (11-30)",
                 "v3": "v2 + focus(물은 기준 문장)도 숫자와 같은 방향 · 불만 30% 이상이면 불만 먼저 · 반대 · 줄여 말하기 금지, focus 칸 설명도 (11-30)",
                 "v4": "v2 + 판정(양 · 비교)은 코드 lead만, AI는 이유 · 상황만 (focus · pros · cons 양 표현 · 줄여 말하기 금지, 불만 30% 이상 기준은 좋은 점에 X), 코드 판정을 입력에, v3 형식 예 없음 (12-01)",
                 "v5": "하나로 정리한 글: focus를 칭찬한 이유 · 불만인 이유 두 칸(코드가 이음), 숫자 · 판정은 입력에서 빼고 코드가 고른 두 목록(좋은 점에 쓸 수 있는 기준 · 아쉬운 점에 꼭 넣을 기준), pros = {criterion, reason}, 금지 단어 목록 대신 쓸 것(~라서 · ~할 때) (12-01, dev 17/30 실패)",
                 "v6": "역할 나눔: AI는 총평 한 문장만, 좋은 점 · 아쉬운 점 · focus는 코드가 DB 라벨로 고른 리뷰 인용. 입력 리뷰에 [기준 칭찬/불만] 표시 · 두 목록 (12-01, 총평 dev 9/30 → 운영에서 AI 총평 끔, 보관)"}


def local(version: str) -> ChatPromptTemplate:
    sys_t, hum_t = texts(version)
    return ChatPromptTemplate.from_messages([("system", sys_t), ("human", hum_t)])


def _sha(version: str) -> str:
    return hashlib.sha1("".join(m.prompt.template for m in local(version).messages).encode()).hexdigest()[:8]


# 12-01 사용자 결정: AI 총평(v6)도 기준표를 못 넘음(dev 9/30) → 운영에서 끔. 요약 LLM 호출 자체를 하지 않음
#   답 = 판정 문장(코드) + 숫자 + 👍/👎 리뷰 인용(코드). v6 글은 보관 (SUMMARY_AI_OVERALL=1이면 다시 켜짐 — 시험용)
def ai_overall_on() -> bool:
    return os.environ.get("SUMMARY_AI_OVERALL", "0") == "1"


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
