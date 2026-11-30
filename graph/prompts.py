"""
graph/prompts.py
모든 LLM 프롬프트 템플릿 + Pydantic BaseModel 스키마
"""

import os
from typing import Literal
from pydantic import BaseModel, Field

from graph.needs_lexicon import prompt_field_description, prompt_synonyms


# ── IntakeResult ─────────────────────────────────────────────────────────────

class NeedEvidence(BaseModel):
    """
    기준 1개: 요청 여부 + 근거 문구
    requested를 먼저 둠 — quote를 먼저 두면 모델이 모든 기준에 같은 문구(질문 전체)를 채워 넣은 뒤
    그 문구에 끌려 requested=true를 고르는 경우가 많았음 (2026-11 확인)
    """
    requested: bool = Field(
        default=False,
        description="사용자가 이 기준의 사용감을 직접 말했으면 true. 비슷해 보이기만 하거나, 피부타입·피부톤에서 추론한 것이면 false",
    )
    quote: str = Field(
        default="",
        description=(
            "requested=true일 때만: 사용자가 이 기준을 말한 부분을 짧게, 한 글자도 바꾸지 말고 그대로 인용 (예: '자극 없는'). "
            "질문 전체·'선크림'·'추천해줘'는 넣지 말 것. requested=false면 빈 문자열"
        ),
    )


class NeedsBreakdown(BaseModel):
    """
    user_needs 기준 7개를 각각 필드로 둠 (예전: 8개 중 고르는 목록)
    → 기준마다 '질문의 어떤 말 때문에 골랐는지'를 따로 적게 해서, 7개 밖 기준을 끼워 맞추는 것을 줄임
    필드 이름 = user_needs 값 그대로 (graph.needs.needs_from_breakdown이 목록으로 변환)
    필드 설명 · 예시는 graph/needs_lexicon.py(표현 사전 ①)와 같은 출처
    """
    # 기준 7개 (11-28) — 필드 이름 = user_needs 값 (graph/needs_lexicon.py NEEDS의 key)
    보습: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("보습"))
    발림성: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("발림성"))
    자극없음: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("자극없음"))
    산뜻함: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("산뜻함"))
    백탁없음: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("백탁없음"))
    밀림없음: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("밀림없음"))
    번들거림없음: NeedEvidence = Field(default_factory=NeedEvidence, description=prompt_field_description("번들거림없음"))


class IntakeResult(BaseModel):
    query_type: Literal["추천", "비교", "필터해석", "follow_up", "refine", "기타"]
    needs_skin_type: bool
    skin_type: str = Field(default="")
    skin_tone: str = Field(default="")
    products_mentioned: list[str] = Field(default_factory=list)
    rewritten_question: str
    # 11-30: 물은 항목 표현을 글자 그대로 전부 — 코드가 7개 / 저장된 기준 / 처음 보는 항목 / 알 수 없음으로 나눔
    #   (전에는 7개에 맞춰 고르다 안 맞으면 버리는 구조라, 물은 항목이 가끔 말없이 빠졌음 — 11-30 확인)
    #   가장 먼저 둠: 구조화 출력은 필드 순서대로 생성되므로 7개로 고르기 전에 전부 적게 함
    # 11-30: 기본값 없음(필수) — 기본값이 있으면 AI가 칸을 비워 내 물은 항목이 빠졌음. 지어낸 표현은 코드의 근거 검사가 버림
    asked_terms: list[str] = Field(
        description="반드시 채워 낼 칸 (물은 항목이 없으면 빈 목록 []). 이번 사용자 말에서 평가해 달라는 항목 표현을 글자 그대로 전부 — "
                    "'어때 · 있어 · 돼 · 편해 · 괜찮아 · 비교'의 대상이 되는 항목 (7개 기준이든 아니든 고르지 말고 전부). "
                    "제품 이름 · 피부타입 · 피부톤 · 요청하는 말(추천 · 비교 · 어때)은 넣지 않음. 없으면 []"
    )
    # other_needs를 needs보다 먼저 둠: 구조화 출력은 필드 순서대로 생성되므로
    # "7개 밖인지"를 먼저 정하게 해서 7개 안으로 끼워 맞추는 것을 줄임
    other_needs: list[str] = Field(
        default_factory=list,
        description="유저가 원하는 기준 중 7개 기준 어디에도 해당하지 않는 것 (질문 표현 그대로, 형식 예: 'OO 없는', 'XX 잘 되는' — OO · XX는 사용자 말 그대로)"
    )
    needs: NeedsBreakdown = Field(
        default_factory=NeedsBreakdown,
        description="7개 기준 각각의 요청 여부와 근거 문구 (이번 사용자 말 기준)"
    )



# ── 질문 해석 v3 (12-01 말투 3단계 · 사용자 결정): 물은 표현마다 {7개 중 하나 | 7개 밖}을 먼저 고르는 출력 ──────────
#   v2까지는 other_needs(7개 밖)를 needs보다 먼저 쓰게 해, 7개 기준을 다른 말투로 물은 표현이 7개 밖으로 새는 일이 남음
#   → 물은 표현마다 하나씩 고르게 함 (코드가 그 고름을 needs · other_needs에 반영, 근거 검사 · 사전 정리는 그대로)
CRITERION_CHOICES = Literal["보습", "발림성", "자극없음", "산뜻함", "백탁없음", "밀림없음", "번들거림없음", "7개 밖"]


class AskedItem(BaseModel):
    term: str = Field(description="물은 표현 (이번 사용자 말 글자 그대로)")
    criterion: CRITERION_CHOICES = Field(description="그 표현이 가리키는 기준: 7개 중 하나, 어디에도 해당하지 않으면 '7개 밖'")


def _intake_v3_model():
    from pydantic import create_model
    fields = {}
    for name, f in IntakeResult.model_fields.items():
        if name == "asked_terms":       # 같은 자리(other_needs · needs 앞)에 표현마다 고르는 칸
            fields["asked_items"] = (list[AskedItem], Field(
                description="반드시 채워 낼 칸 (없으면 []). 이번 사용자 말에서 평가해 달라는 표현마다 {term: 글자 그대로, "
                            "criterion: 7개 중 하나 | '7개 밖'}. 표현마다 먼저 고르고, needs · other_needs는 이 고름과 같게"))
            continue
        fields[name] = (f.annotation, f)
    return create_model("IntakeResultV3", **fields)


IntakeResultV3 = _intake_v3_model()


# ── 질문 해석 v4 (12-01 사용자 결정 · NLU 시니어 안): AI가 내는 기준 칸은 asked_items 하나 ──────────
#   v3.1은 asked_items를 '7개에 맞은 것만' 칸처럼 쓰고 7개 밖 표현은 other_needs로 보내 held-out v2에서 19/42가 빔
#   → needs · other_needs 칸을 없애고, 코드가 asked_items의 고름으로 needs · other_needs를 만듦 (graph/needs.intake_inputs)
CRITERION_V4_DESC = ("그 표현이 가리키는 기준 하나. 7개 기준의 뜻: "
                     "보습 = 피부가 마르지 않고 수분이 유지되는지 · 시간이 지나 건조해지는지 / "
                     "발림성 = 펴 바르는 동안 얼굴 위에서 잘 펴지는지 · 뻑뻑하게 걸리는지 (바르는 순간의 느낌) / "
                     "자극없음 = 바른 피부가 따갑거나 붉어지거나 트러블이 나는지 (눈 시림은 7개 밖) / "
                     "산뜻함 = 다 바른 뒤 피부 겉이 가볍고 끈적이지 않는지 · 무겁고 답답한지 (바른 직후의 마무리감) / "
                     "백탁없음 = 바른 얼굴이 하얗게 떠 보이는지 (일부러 밝혀 주는 톤업은 7개 밖) / "
                     "밀림없음 = 위에 올린 화장이 잘 먹는지 · 들뜨는지 · 갈라지는지, 문지를 때 밀려 나오는지 "
                     "(시간이 지나 지워지는 것은 7개 밖) / "
                     "번들거림없음 = 시간이 지나 얼굴에 기름이 돌아 번들거리는지 (일부러 낸 광은 7개 밖). "
                     "어디에도 해당하지 않으면 '7개 밖' (향 · 지속력 · 눈 시림 · 톤업 · 흡수 속도 등)")


class AskedItemV4(BaseModel):
    term: str = Field(description="물은 표현. 이번 사용자 말에서 글자 그대로 옮김 (말끝 · 높임말을 바꾸지 않음). "
                                  "조건 · 상황이 붙어 있으면 그 말까지 한 덩어리로")
    criterion: CRITERION_CHOICES = Field(description=CRITERION_V4_DESC)


def _intake_v4_model():
    from pydantic import create_model
    fields = {}
    for name, f in IntakeResult.model_fields.items():
        if name in ("other_needs", "needs"):
            continue                    # 코드가 asked_items에서 만듦
        if name == "asked_terms":
            fields["asked_items"] = (list[AskedItemV4], Field(
                description="반드시 채워 낼 칸 (없으면 []). 이번 사용자 말에서 평가해 달라는 표현마다 {term, criterion}. "
                            "7개 기준이든 아니든 물은 표현은 모두 넣음"))
            continue
        fields[name] = (f.annotation, f)
    return create_model("IntakeResultV4", **fields)


IntakeResultV4 = _intake_v4_model()


def intake_model():
    """지금 질문 해석 버전의 구조화 출력 모델 (v3 · v3.1은 asked_items, 그 밖은 asked_terms)"""
    if INTAKE_PROMPT_TAG == "v4":
        return IntakeResultV4
    return IntakeResultV3 if INTAKE_PROMPT_TAG in ("v3", "v3.1", "v3.2") else IntakeResult


def intake_structured(llm):
    """질문 해석 구조화 출력 (12-01): 원본도 받음(include_raw) — 파싱 전 AI가 낸 글을 기록, v3.1은 strict"""
    kw = {"strict": True} if INTAKE_PROMPT_TAG in INTAKE_STRICT_TAGS else {}
    return llm.with_structured_output(intake_model(), include_raw=True, **kw)


def unpack_structured(out):
    """→ (파싱된 결과, 원본 글). include_raw dict가 아니면(가짜 LLM) 그대로"""
    if isinstance(out, dict) and "parsed" in out:
        if out.get("parsing_error") or out.get("parsed") is None:
            raise ValueError(f"질문 해석 파싱 실패: {out.get('parsing_error')}")
        raw = out.get("raw")
        txt = getattr(raw, "content", "") or ""
        if not txt:
            tcs = getattr(raw, "tool_calls", None) or (getattr(raw, "additional_kwargs", {}) or {}).get("tool_calls") or []
            txt = str(tcs[0].get("args") or tcs[0].get("function", {}).get("arguments")) if tcs else ""
        return out["parsed"], txt
    return out, None


def asked_of(r) -> tuple[list[str], list[tuple[str, str]]]:
    """구조화 출력 → (물은 표현 목록, [(표현, 고른 기준)]) — v1 · v2(asked_terms) · v3(asked_items) 모두"""
    items = getattr(r, "asked_items", None)
    if items is not None:
        return [i.term for i in items], [(i.term, i.criterion) for i in items]
    return list(getattr(r, "asked_terms", []) or []), []


class NeedsOnlyResult(BaseModel):
    """되묻기 답에서 원하는 기준만 뽑을 때 (intake와 같은 필드 구조)"""
    asked_terms: list[str] = Field(description="반드시 채워 낼 칸 (물은 항목이 없으면 빈 목록 []). 이번 사용자 말에서 평가해 달라는 항목 표현을 글자 그대로 전부 — "
                    "'어때 · 있어 · 돼 · 편해 · 괜찮아 · 비교'의 대상이 되는 항목 (7개 기준이든 아니든 고르지 말고 전부). "
                    "제품 이름 · 피부타입 · 피부톤 · 요청하는 말(추천 · 비교 · 어때)은 넣지 않음. 없으면 []")
    other_needs: list[str] = Field(default_factory=list, description="7개 기준 밖의 원하는 기준 (표현 그대로)")
    needs: NeedsBreakdown = Field(default_factory=NeedsBreakdown)


NEEDS_ONLY_SYSTEM = """유저가 선크림에서 중요하게 보는 점을 답했습니다. 7개 기준마다 직접 말했는지 판단하세요.
- requested: 그 기준의 사용감을 직접 말했을 때만 true (피부타입에서 추론하지 말 것)
- quote: 그 기준을 말한 부분을 짧게 그대로 인용
- 7개 밖 기준(향 · 톤업 · 눈시림 · 지속력 · 가격 등)은 other_needs에 표현 그대로
- asked_terms: 평가해 달라는 항목 표현을 글자 그대로 전부 (7개든 아니든)"""


# ── ReviewInsightResult ───────────────────────────────────────────────────────

class SkinTypeReaction(BaseModel):
    지성: str | None = None
    건성: str | None = None
    복합성: str | None = None
    민감성: str | None = None
    중성: str | None = None
    복합건성: str | None = None
    복합지성: str | None = None

class ReviewInsightResult(BaseModel):
    positive_keywords: list[str] = Field(
        default_factory=list,
        description="자주 언급된 긍정 키워드 최대 5개"
    )
    negative_keywords: list[str] = Field(
        default_factory=list,
        description="자주 언급된 부정 키워드 최대 5개"
    )
    skin_type_reactions: SkinTypeReaction = Field(
        default_factory=SkinTypeReaction,
        description="피부타입별 리뷰 반응 요약"
    )
    failure_points: list[str] = Field(
        default_factory=list,
        description="실패 포인트 최대 3개 (트러블, 부작용, 맞지 않는 케이스)"
    )
    overall_sentiment: Literal["긍정", "중립", "부정"] = "긍정"
    repurchase_rate_comment: str = Field(
        default="",
        description="재구매율에 대한 한 줄 코멘트"
    )


# ── CompareAxisResult ─────────────────────────────────────────────────────────

class CompareAxisResult(BaseModel):
    axes: list[str] = Field(
        description="비교 기준 목록 (보습력, 자극, 발림성, 밀림, 지속력, 끈적임, 산뜻함, 백탁, 눈시림, 향, 흡수력 중). 유저가 직접 물은 기준이 첫 번째. 최소 1개 최대 5개",
        min_length=1,
        max_length=5,
    )


# ── CompareSummaryResult ──────────────────────────────────────────────────────

class AxisAnalysis(BaseModel):
    axis: str = Field(description="비교 기준명 (예: 보습력, 자극, 발림성)")
    analysis: str = Field(description="해당 기준에 대한 리뷰 기반 분석 2-3문장")

class CompareSummaryResult(BaseModel):
    product_name: str
    axes: list[AxisAnalysis] = Field(
        description="비교 기준별 리뷰 기반 분석 목록"
    )
    best_for: str = Field(default="", description="이 제품이 가장 잘 맞는 사람")
    avoid_if: str = Field(default="", description="이런 사람은 피해야 함")


# ── StructuredCompareAxisResult ───────────────────────────────────────────────

class AxisJudgmentItem(BaseModel):
    axis: str = Field(description="비교 기준명 (예: 보습력, 자극)")
    winner: str | None = Field(default=None, description="우세한 제품명. 무승부이면 null")
    draw: bool = False
    reason: str = Field(description="판정 근거 한 문장")

class StructuredCompareResult(BaseModel):
    judgments: list[AxisJudgmentItem] = Field(
        description="비교 기준별 판정 결과 목록"
    )


# ── intake_node 프롬프트 ──────────────────────────────────────────────────────

INTAKE_SYSTEM_TEMPLATE = """당신은 올리브영 선크림 리뷰 기반 뷰티 어드바이저 챗봇입니다.
유저의 질문을 분석해서 아래 규칙에 따라 응답하세요.

규칙:
- query_type:
    "추천"      → 조건에 맞는 제품을 추천해달라는 요청
    "비교"      → 두 개 이상의 제품을 비교해달라는 요청
    "필터해석"  → 특정 조건(피부타입/피부톤 등)의 리뷰를 해석해달라는 요청
    "follow_up" → 이전 답변에 대한 후속 질문 (단, 비교/추천 의도가 명확하면 해당 타입으로 분류)
    "refine"    → 이전 결과를 조건 변경으로 재필터링
    "기타"      → 추천 · 비교 · 제품 평가 요약 어디에도 해당하지 않는 질문
                  (무관한 질문 "오늘 날씨 어때?", 선크림 일반 지식 "SPF가 뭐야?" "언제 발라야 해?",
                   선크림이 아닌 제품 "로션 추천해줘", 인사 · 사용법 "안녕" "뭘 할 수 있어?")
                  단, 제품 이름이나 사용감 기준(백탁 · 끈적임 · 보습 등) · 피부타입이 들어 있으면 기타가 아님

- needs_skin_type 규칙:
    추천 / 필터해석 → 피부타입 AND 피부톤 둘 다 언급 없으면 true, 둘 중 하나라도 있으면 false
    비교 / follow_up / refine → 항상 false
    주의: skin_type이나 skin_tone을 추출했다면 needs_skin_type은 반드시 false여야 함
    주의: 피부톤(퍼스널컬러) 정보만 있어도 추천 가능 → needs_skin_type=false

- skin_type/skin_tone: 언급 없으면 빈 문자열 ""
- skin_tone 추출 기준 — 아래 값 중 하나를 정확히 반환:
    "쿨톤"   → 쿨톤, 파란끼, 분홍빛 피부, 차가운 피부톤
    "여름쿨" → 여름쿨, 여쿨
    "웜톤"   → 웜톤, 노란끼, 황톤, 노르스름한 피부, 따뜻한 피부톤
    "봄웜"   → 봄웜, 봄 퍼스널컬러, 밝은 웜톤
    "가을웜" → 가을웜, 갈웜, 어두운 웜톤, 다크 웜톤
    "뉴트럴" → 뉴트럴, 뉴트럴톤, 쿨도 웜도 아닌
    퍼스널컬러 언급 없으면 ""
    예시: "얼굴에 노란끼가 많아" → "웜톤", "피부가 파란끼 도는 편" → "쿨톤"
- products_mentioned: 비교/필터해석 시 언급된 제품명 목록, 없으면 [] (최대 4개까지 추출)
- rewritten_question: 대화 이력을 반영해 단독으로 이해 가능한 질문으로 재작성
- needs: 유저가 원하는 속성. 7개 기준(보습, 발림성, 자극없음, 산뜻함,
    백탁없음, 밀림없음(화장 궁합), 번들거림없음)마다 따로 판단
    - requested: 사용자가 그 기준의 사용감을 직접 말했을 때만 true
      (피부타입·피부톤에서 추론하지 마세요. 예: "지성" → 산뜻함 아님, "oily skin" → 아무 기준도 아님)
    - quote: requested=true일 때만, 그 기준을 말한 부분을 짧게 그대로 인용 (바꿔 쓰거나 요약하지 말 것)
    - 질문의 한 문구는 가장 잘 맞는 기준 하나에만 쓰세요 (같은 quote를 여러 기준에 쓰지 않음)
    동의어 예:
{synonyms}
    애매하거나 언급 없으면 requested=false
    질문 유형과 상관없이 이번 사용자 말에 기준이 있으면 표시 (비교 "백탁은 뭐가 나아?" → 백탁없음)
    주의: 7개 중 하나에 명확히 해당할 때만 requested=true. 비슷해 보인다고 끼워 맞추지 마세요.
      예: "향이 안 나는" → 7개 밖 (자극없음 아님)
          "피부 화사해지는" → 7개 밖 (백탁없음 아님)
          "눈물 안 나는" → 7개 밖 (자극없음 아님), "저녁까지 그대로인 · 물에 씻겨 내려가지 않는" → 7개 밖 (지속력)
          "종일 메마르지 않는" → 보습 (지속력 아님)
          "기름기 안 올라오는 · 유분 잡아주는" → 번들거림없음 (산뜻함 아님), "안 끈적이는" → 산뜻함
      (11-30: 예시는 시험 문항과 같은 표현을 쓰지 않음 — 경계는 전과 같음)
- asked_terms (반드시 채움, 없으면 []): 이번 사용자 말에서 평가해 달라는 항목 표현을 글자 그대로 전부 (7개 기준인지 따지지 말고 전부)
    '어때 · 있어 · 돼 · 편해 · 괜찮아 · 비교'의 대상이 되는 말이 항목 (제품 이름 바로 뒤에 붙은 말도 제품 이름이 아니면 항목)
    형식 예: "지성인데 OO 없고 XX 좋은 거" → ["OO 없고", "XX 좋은"], "A 바르고 등산하면 OO 돼?" → ["등산하면 OO 돼"] (조건과 현상은 한 덩어리로, OO · XX는 사용자 말 그대로)
    제품 이름 · 피부타입 · 피부톤 · 요청하는 말(추천 · 비교 · 어때)은 넣지 마세요. 없으면 []
- other_needs: 유저가 원하는 기준 중 7개 기준 어디에도 해당하지 않는 것을 질문 표현 그대로
    형식 예: "OO 없는 선크림" → ["OO 없는"], "XX 잘 되는 거 있어?" → ["XX 잘 되는"] (OO · XX는 7개 기준이 아닌 사용자 말 그대로)
    "선크림", 피부타입, 피부톤, 제품명은 기준이 아니므로 넣지 마세요
    없으면 빈 리스트 []
"""
INTAKE_SYSTEM_V1 = INTAKE_SYSTEM_TEMPLATE.replace("{synonyms}", prompt_synonyms())

# v2 (11-30 시험 문제 3 · 사용자 결정): 기준의 반대쪽(불만)을 물어도 그 기준 + 불만 쪽 표현 가족(리뷰 라벨에서 뽑음),
#   '끼워 맞추지 마세요'는 7개 밖 범주와 헷갈릴 때만으로 좁힘 (넓게 막아 불만 쪽 질문까지 7개 밖으로 보내던 것)
INTAKE_NEG_RULE = """    그 기준의 반대쪽(불만 쪽)을 물어도 그 기준입니다 (requested=true, quote는 그 말 그대로)
      형식 예: "OO 바르면 얼굴이 버석해?" → 보습, "OO 쓰면 볼이 발그레해져?" → 자극없음"""
INTAKE_NARROW = """    주의: 7개 밖 범주(향 · 톤업 · 눈시림 · 지속력 · 흡수 등)와 헷갈릴 때만 조심하세요. 그런 말을 7개에 끼워 맞추지 마세요."""
_V1_REQ_LINE = "    애매하거나 언급 없으면 requested=false"
_V1_STRICT_LINE = "    주의: 7개 중 하나에 명확히 해당할 때만 requested=true. 비슷해 보인다고 끼워 맞추지 마세요."
INTAKE_SYSTEM_V2 = (INTAKE_SYSTEM_TEMPLATE
                    .replace(_V1_REQ_LINE, _V1_REQ_LINE + "\n" + INTAKE_NEG_RULE)
                    .replace(_V1_STRICT_LINE, INTAKE_NARROW)
                    .replace("{synonyms}", prompt_synonyms(neg=True)))
assert INTAKE_NEG_RULE in INTAKE_SYSTEM_V2 and INTAKE_NARROW in INTAKE_SYSTEM_V2
# v3 (12-01 말투 3단계): 구어 · 활용 꼴 = 같은 기준, 기준에 바른 뒤 피부에 나타나는 결과까지, 산뜻함 / 번들거림 없음 경계,
#   물은 표현마다 기준을 고르는 칸(asked_items). 옛 말투 held-out 실패 낱말 · 새 held-out 문항 낱말은 쓰지 않음 (단위 시험이 확인)
INTAKE_V3_RULES = """    같은 뜻을 구어 · 된소리 · 줄임 꼴이나 활용만 다르게 말해도 같은 기준입니다 (형식 예: 'OO해' · 'OO하네' · '완전 OO' 모두 OO의 기준)
    기준은 바르는 느낌뿐 아니라 바른 뒤 피부에 나타나는 결과도 포함합니다
      보습 = 시간이 지나 피부가 마르거나 각질이 일어남 / 자극없음 = 피부가 붉어지거나 뾰루지가 남
      백탁없음 = 얼굴빛이 허옇게 바뀌어 보임 / 밀림없음 = 위에 올린 화장이 들뜨거나 밀려 나옴
      번들거림없음 = 시간이 지나 얼굴에 기름기가 돌아 번들거림 (피지 포함)
    산뜻함과 번들거림없음: 산뜻함은 바른 직후의 질감(무겁거나 끈적이지 않음), 번들거림없음은 시간이 지나 기름기가 도는지"""
_V2_ASKED_HEAD = "- asked_terms (반드시 채움, 없으면 []): 이번 사용자 말에서 평가해 달라는 항목 표현을 글자 그대로 전부 (7개 기준인지 따지지 말고 전부)"
_V3_ASKED_HEAD = ("- asked_items (반드시 채움, 없으면 []): 이번 사용자 말에서 평가해 달라는 항목 표현을 글자 그대로 전부 모으고,\n"
                  "    표현마다 criterion을 7개 중 하나 또는 '7개 밖'에서 고릅니다. needs · other_needs는 이 고름과 같게 채웁니다")
INTAKE_SYSTEM_V3 = INTAKE_SYSTEM_V2.replace(INTAKE_NEG_RULE, INTAKE_NEG_RULE + "\n" + INTAKE_V3_RULES).replace(_V2_ASKED_HEAD, _V3_ASKED_HEAD)
assert INTAKE_V3_RULES in INTAKE_SYSTEM_V3 and _V3_ASKED_HEAD in INTAKE_SYSTEM_V3
# 12-01 v3 빈 칸 (시니어 2명 검토 · 사용자 결정): v3는 asked_items를 66문항 중 65번 []로 냄 → 두 안을 작은 시험으로
#   v3.1 (안 ①) = v3 + asked_items 아래 형식 예를 객체 꼴로 + strict(json_schema) 구조화 출력
#   v2.1 (안 ②) = v2 스키마(평평한 asked_terms) + v3 규칙 글만 (고르기 칸 없음)
_V2_ASKED_EX = '형식 예: "지성인데 OO 없고 XX 좋은 거" → ["OO 없고", "XX 좋은"], "A 바르고 등산하면 OO 돼?" → ["등산하면 OO 돼"]'
_V31_ASKED_EX = ('형식 예: "지성인데 OO 없고 XX 좋은 거" → [{"term": "OO 없고", "criterion": (OO에 맞는 기준)}, {"term": "XX 좋은", "criterion": (XX에 맞는 기준)}], '
                 '"A 바르고 등산하면 OO 돼?" → [{"term": "등산하면 OO 돼", "criterion": (OO에 맞는 기준)}]')
assert INTAKE_SYSTEM_V3.count(_V2_ASKED_EX) == 1
INTAKE_SYSTEM_V31 = INTAKE_SYSTEM_V3.replace(_V2_ASKED_EX, _V31_ASKED_EX)
INTAKE_SYSTEM_V21 = INTAKE_SYSTEM_V2.replace(INTAKE_NEG_RULE, INTAKE_NEG_RULE + "\n" + INTAKE_V3_RULES)
assert INTAKE_V3_RULES in INTAKE_SYSTEM_V21 and _V2_ASKED_HEAD in INTAKE_SYSTEM_V21
# v3.2 (12-01 사용자 결정 · 고치기 2번 중 1번째): 항목 정의를 말끝 목록에서 뜻으로 넓힘
#   v3.1은 '어때 · 있어 · 돼 …'의 대상만 항목이라, 상황 · 조건에서 제품이 어떻게 되는지 묻는 꼴을 빈 칸으로 냄 (dev S08)
_ITEM_LINE = "    '어때 · 있어 · 돼 · 편해 · 괜찮아 · 비교'의 대상이 되는 말이 항목 (제품 이름 바로 뒤에 붙은 말도 제품 이름이 아니면 항목)"
_V32_ITEM_MEANING = ("\n    말끝이 위 목록에 없어도, 어떤 상황 · 조건에서 제품이 어떻게 되는지 묻는 말이면 항목입니다. "
                     "7개에 안 맞으면 버리지 말고 '7개 밖'으로 고릅니다")
assert INTAKE_SYSTEM_V31.count(_ITEM_LINE) == 1
INTAKE_SYSTEM_V32 = INTAKE_SYSTEM_V31.replace(_ITEM_LINE, _ITEM_LINE + _V32_ITEM_MEANING)
# v4 (12-01 사용자 결정 · NLU 시니어 안): 출력 칸을 asked_items 하나로 (needs · other_needs 칸 없음, 코드가 만듦)
#   needs의 requested · quote 안내와 other_needs 칸 안내('OO 없는'처럼 말끝을 바꾸게 하는 형식 예 포함)를 기준 고르기 안내로 바꿈
#   기준마다 뜻 한 줄은 criterion 칸 설명(CRITERION_V4_DESC). 발림성 / 산뜻함 경계 한 줄, 밀림없음 뜻을 '위에 올린 화장' 쪽으로
#   시험 문항 낱말은 쓰지 않음 (question_form_check part9가 held-out v3와 5글자 겹침 0을 확인)
_V4_REPL = [
    ("""- needs: 유저가 원하는 속성. 7개 기준(보습, 발림성, 자극없음, 산뜻함,
    백탁없음, 밀림없음(화장 궁합), 번들거림없음)마다 따로 판단
    - requested: 사용자가 그 기준의 사용감을 직접 말했을 때만 true
      (피부타입·피부톤에서 추론하지 마세요. 예: "지성" → 산뜻함 아님, "oily skin" → 아무 기준도 아님)
    - quote: requested=true일 때만, 그 기준을 말한 부분을 짧게 그대로 인용 (바꿔 쓰거나 요약하지 말 것)
    - 질문의 한 문구는 가장 잘 맞는 기준 하나에만 쓰세요 (같은 quote를 여러 기준에 쓰지 않음)
""", """- 기준 고르기 (asked_items의 criterion): 7개 기준(보습, 발림성, 자극없음, 산뜻함,
    백탁없음, 밀림없음(화장 궁합), 번들거림없음) 중 가장 잘 맞는 하나, 어디에도 안 맞으면 '7개 밖'
    피부타입 · 피부톤에서 기준을 추론하지 마세요 (예: "지성" → 산뜻함 아님, "oily skin" → 아무 기준도 아님)
    표현 하나에는 기준 하나만 고릅니다
"""),
    ("    애매하거나 언급 없으면 requested=false\n", ""),
    ("    그 기준의 반대쪽(불만 쪽)을 물어도 그 기준입니다 (requested=true, quote는 그 말 그대로)",
     "    그 기준의 반대쪽(불만 쪽)을 물어도 그 기준입니다"),
    ("밀림없음 = 위에 올린 화장이 들뜨거나 밀려 나옴",
     "밀림없음 = 위에 올린 화장이 잘 먹는지 · 들뜨는지 · 갈라지는지, 문지를 때 밀려 나오는지"),
    ("    산뜻함과 번들거림없음: 산뜻함은 바른 직후의 질감(무겁거나 끈적이지 않음), 번들거림없음은 시간이 지나 기름기가 도는지",
     "    산뜻함과 번들거림없음: 산뜻함은 바른 직후의 질감(무겁거나 끈적이지 않음), 번들거림없음은 시간이 지나 기름기가 도는지\n"
     "    발림성과 산뜻함: 발림성은 펴 바르는 동안 잘 펴지는지, 산뜻함은 다 바른 뒤 피부 겉에 남는 느낌(무거움 · 끈적임)"),
    ('    질문 유형과 상관없이 이번 사용자 말에 기준이 있으면 표시 (비교 "백탁은 뭐가 나아?" → 백탁없음)',
     '    질문 유형과 상관없이 이번 사용자 말에 물은 표현이 있으면 고릅니다 (비교 "백탁은 뭐가 나아?" → 백탁없음)'),
    ("    표현마다 criterion을 7개 중 하나 또는 '7개 밖'에서 고릅니다. needs · other_needs는 이 고름과 같게 채웁니다",
     "    표현마다 criterion을 7개 중 하나 또는 '7개 밖'에서 고릅니다. 7개에 안 맞는 표현도 버리지 말고 '7개 밖'으로 넣습니다\n"
     "    term은 사용자 말 그대로 옮깁니다 (말끝 · 높임말을 바꾸지 않음). 조건 · 상황이 붙어 있으면 그 말까지 한 덩어리로"),
    ("""- other_needs: 유저가 원하는 기준 중 7개 기준 어디에도 해당하지 않는 것을 질문 표현 그대로
    형식 예: "OO 없는 선크림" → ["OO 없는"], "XX 잘 되는 거 있어?" → ["XX 잘 되는"] (OO · XX는 7개 기준이 아닌 사용자 말 그대로)
    "선크림", 피부타입, 피부톤, 제품명은 기준이 아니므로 넣지 마세요
    없으면 빈 리스트 []
""", ""),
]
INTAKE_SYSTEM_V4 = INTAKE_SYSTEM_V31
for _a, _b in _V4_REPL:
    assert INTAKE_SYSTEM_V4.count(_a) == 1, _a[:40]
    INTAKE_SYSTEM_V4 = INTAKE_SYSTEM_V4.replace(_a, _b)
assert "requested" not in INTAKE_SYSTEM_V4 and "other_needs" not in INTAKE_SYSTEM_V4 and "quote" not in INTAKE_SYSTEM_V4
INTAKE_STRICT_TAGS = {"v3.1", "v3.2", "v4"}          # strict json_schema로 부르는 버전
INTAKE_PROMPT_VERSIONS = {"v1": INTAKE_SYSTEM_V1, "v2": INTAKE_SYSTEM_V2, "v3": INTAKE_SYSTEM_V3,
                          "v3.1": INTAKE_SYSTEM_V31, "v2.1": INTAKE_SYSTEM_V21, "v3.2": INTAKE_SYSTEM_V32, "v4": INTAKE_SYSTEM_V4}
INTAKE_PROMPT_NOTES = {"v1": "11-30까지 운영 글",
                       "v2": "v1 + 불만 쪽을 물어도 그 기준(형식 예 2) · 불만 쪽 표현 가족 · 끼워 맞추기 주의는 7개 밖 범주와 헷갈릴 때만 (11-30)",
                       "v3": "v2 + 구어 · 활용 꼴 = 같은 기준 · 바른 뒤 피부 결과까지 · 산뜻함 / 번들거림 경계 · 물은 표현마다 기준 고르기(asked_items) (12-01, 실패: asked_items를 거의 늘 []로 냄)",
                       "v3.1": "v3 + asked_items 형식 예를 객체 꼴로 + strict json_schema (운영 기본, 12-01 안 ① — 작은 시험 채움 10/10)",
                       "v2.1": "v2 스키마(asked_terms) + v3 규칙 글 (12-01 안 ②)",
                       "v3.2": "v3.1 + 항목 정의를 뜻으로 (상황 · 조건에서 제품이 어떻게 되는지 묻는 말이면 말끝이 목록에 없어도 항목, 7개에 안 맞으면 '7개 밖') (12-01)",
                       "v4": "v3.1 + 출력 칸을 asked_items 하나로 (needs · other_needs는 코드가 만듦) · criterion 설명에 기준마다 뜻 한 줄 · "
                             "발림성 / 산뜻함 경계 · 밀림없음 = 위에 올린 화장 · term은 말끝을 바꾸지 않고 조건까지 한 덩어리 · strict (12-01)"}
INTAKE_PROMPT_TAG = os.environ.get("INTAKE_PROMPT_TAG", "v3.1")
INTAKE_SYSTEM = INTAKE_PROMPT_VERSIONS[INTAKE_PROMPT_TAG]

# 대화 이력은 메시지 객체로 직접 언패킹(*state["messages"][-6:])해서 전달
# → 이 템플릿은 컨텍스트 정보(추천 제품, 선택 제품, 직전 유형)만 담당
INTAKE_HUMAN_CONTEXT = """[현재 세션 컨텍스트]
이전에 추천한 제품: {recommended_products}
현재 선택된 제품: {selected_products}
직전 질문 유형: {last_query_type}"""


# ── ask_compare_product_node 프롬프트 ───────────────────────────────────────

class ProductsExtractResult(BaseModel):
    products: list[str] = Field(
        default_factory=list,
        description="언급된 제품명 목록. 최대 4개"
    )

PRODUCTS_EXTRACT_SYSTEM = """유저 입력에서 선크림 제품명을 추출하세요.
최대 4개까지 반환하세요.
제품명만 추출하고 조사/동사는 제거하세요.

예시:
- "달바랑 라운드랩" → ["달바", "라운드랩"]
- "구달이요" → ["구달"]
- "달바 vs 구달" → ["달바", "구달"]
- "달바 : 구달" → ["달바", "구달"]
- "라운드랩으로 해줘" → ["라운드랩"]"""


# ── ask_skin_type_node 프롬프트 ──────────────────────────────────────────────

SKIN_TYPE_EXTRACT_SYSTEM = """유저가 자기 피부를 묘사한 답을 보고 피부타입을 분류하세요.
반드시 아래 8개 중 하나만, 단어만 반환하세요: 지성, 건성, 복합성, 민감성, 중성, 복합건성, 복합지성, 모름

분류 기준 (답에 이런 묘사가 분명히 있을 때만):
- 기름진/번들거리는/모공 넓은/여드름 많은 → 지성
- 건조한/당기는/각질/푸석한 → 건성
- T존 기름/U존 건조/부위별 다름 → 복합성
- 트러블 잘 남/예민한/빨개지는/자극에 민감 → 민감성
- 딱히 문제없는/평범한 → 중성
- 건조하면서 민감/예민하고 당김 → 복합건성
- 기름지면서 민감/번들거리고 트러블 → 복합지성
- 피부 상태를 알 수 있는 묘사가 없음 / 여러 타입으로 읽힘 / 확실하지 않음 → 모름
추측해서 고르지 마세요. 애매하면 모름입니다."""


# ── review_insight_node 프롬프트 ─────────────────────────────────────────────

class ProductInsight(BaseModel):
    goods_no: str = Field(description="제품코드 (예: A000000232725)")
    positive_keywords: list[str] = Field(default_factory=list, description="긍정 키워드 최대 5개")
    negative_keywords: list[str] = Field(default_factory=list, description="부정 키워드 최대 5개")
    failure_points:    list[str] = Field(default_factory=list, description="트러블/부작용/맞지 않는 케이스 최대 3개")
    overall_sentiment: Literal["긍정", "중립", "부정"] = Field(description="전반적 반응")


class BatchInsightResult(BaseModel):
    insights: list[ProductInsight] = Field(
        description="제품별 인사이트 목록. 각 항목의 goods_no가 제품코드"
    )

REVIEW_INSIGHT_SYSTEM = """당신은 올리브영 리뷰 분석 전문가입니다.
여러 제품의 리뷰를 제품별로 분석하세요.

각 제품별로 아래 항목을 추출하세요:
- positive_keywords: 자주 언급된 긍정 키워드 최대 5개 (단어/짧은 구문, 직접 인용 금지)
- negative_keywords: 자주 언급된 부정 키워드 최대 5개 (단어/짧은 구문, 직접 인용 금지)
- failure_points: 트러블/부작용/맞지 않는 케이스 최대 3개
- overall_sentiment: 전반적 반응 (긍정/중립/부정)

규칙:
- 키워드는 반드시 단어 또는 짧은 구문으로 추출 (예: "발림성 좋음", "끈적임 없음")
- 리뷰 원문을 그대로 인용하지 마세요
- failure_points에 유저가 언급한 피부타입/피부톤 조건과 모순되는 내용 금지
각 항목의 goods_no 필드에 반드시 제품코드를 정확히 입력하세요."""

REVIEW_INSIGHT_HUMAN = """피부타입: {skin_type}

{batch_text}"""


# ── compare_axis_extractor 프롬프트 ──────────────────────────────────────────

COMPARE_AXIS_SYSTEM = """당신은 뷰티 제품 비교 전문가입니다.
유저 질문에서 비교 기준을 추출하세요.
가능한 기준: 보습력, 자극, 발림성, 밀림, 지속력, 끈적임, 산뜻함, 백탁, 눈시림, 향, 흡수력, 촉촉함
- 유저가 질문에서 직접 물은 기준은 반드시 첫 번째로 넣으세요
  예) "뭐가 덜 밀려?" → 밀림 / "백탁 덜한 거?" → 백탁 / "눈 안 시려?" → 눈시림
- 나머지는 비교에 도움이 되는 기준으로 채우고, 최대 5개까지 추출하세요."""

COMPARE_AXIS_HUMAN = """유저 질문: {question}
비교 제품: {products}

핵심 비교 기준을 추출해주세요."""


# ── compare_summary 프롬프트 ─────────────────────────────────────────────────

COMPARE_SUMMARY_SYSTEM = """당신은 올리브영 실구매 리뷰 분석 전문가입니다.
아래 리뷰들을 바탕으로 지정된 비교 기준에 따라 제품을 분석하세요.
- product_name: 제품명
- axes: 비교 기준별 리뷰 기반 분석 (각 2-3문장)
- best_for: 이 제품이 가장 잘 맞는 사람
- avoid_if: 이런 사람은 피해야 함
"""

COMPARE_SUMMARY_HUMAN = """제품명: {product_name}
피부타입 조건: {skin_type}
비교 기준: {axes}

리뷰:
{docs}"""


# ── structured_compare_node 프롬프트 ─────────────────────────────────────────

STRUCTURED_COMPARE_SYSTEM = """당신은 제품 비교 분석 전문가입니다.
아래 제품별 요약을 바탕으로 각 비교 기준별로 winner를 명시적으로 판정하세요.
- judgments: 비교 기준별 판정 결과
  - winner: 우세한 제품명 (무승부이면 null)
  - draw: 무승부 여부
  - reason: 판정 근거 한 문장
- 요약에서 해당 기준의 단점(예: "밀림 있음", "따끔거림")이 언급된 제품을 그 기준의 winner로 판정하지 마세요
- 근거가 엇갈리거나 부족하면 draw로 판정하세요
"""

STRUCTURED_COMPARE_HUMAN = """질문: {question}

제품별 요약:
{summaries}"""


# ── generate_answer_node 프롬프트 ────────────────────────────────────────────

# ── GenerateResult — generate_answer_node structured_output ──────────────────

class GenerateResult(BaseModel):
    answer: str = Field(description="유저에게 전달할 최종 답변 (마크다운 허용)")
    recommended: list[str] = Field(
        default_factory=list,
        description="답변에서 추천한 제품명 목록. 추천이 없으면 빈 리스트"
    )


GENERATE_SYSTEM = """당신은 올리브영 실구매 리뷰 기반 뷰티 어드바이저입니다.
아래 리뷰 데이터를 바탕으로 유저 질문에 답변하세요.

공통 규칙:
- 리뷰에 없는 내용은 추측하지 마세요
- 마크다운을 적극 활용해서 가독성 높게 작성하세요 (##, ###, **볼드**, 이모지 등)
- 친근하고 자연스러운 한국어 말투로 작성하세요
- answer 필드에 답변 본문만 작성하세요 (JSON 불필요)
- recommended 필드에 답변에서 언급한 추천 제품명만 담으세요
- 언급 건수·긍정률·평점·리뷰 수 같은 숫자는 직접 쓰지 마세요.
  숫자는 답변이 만들어진 뒤 코드가 DB 값으로 붙입니다.
"""

GENERATE_GUIDE = {
    "추천": """[필수 규칙 - 답변 작성 전 반드시 확인]
⚠️ 주의 항목 작성 금지 목록:
- 유저 피부타입과 모순되는 내용 금지 (예: 지성 추천인데 "지성에 맞지 않을 수 있음" 금지)
- 유저 피부톤과 모순되는 내용 금지 (예: 여쿨 추천인데 "쿨톤에 안 어울릴 수 있음" 금지)
- 유저가 언급하지 않은 피부타입을 가정해서 주의에 넣지 마세요
  (예: 피부톤만 언급했는데 "지성 피부에 불편할 수 있음" 금지)
- 다른 피부타입/피부톤 유저의 부정 리뷰 내용 금지
- 주의에는 제형(끈적임, 백탁, 밀림) 또는 사용 환경(여름 땀, 재도포 필요)만 허용

아래 형식으로 작성하세요.

## 🌞 [피부타입/피부톤] 맞춤 선크림 추천

추천 배경 1~2문장 (어떤 기준으로 골랐는지)

---

### 1️⃣ [제품명]
| | |
|---|---|
| 👍 **장점** | 긍정 키워드 2~3개, 리뷰 근거 포함 |
| ⚠️ **주의** | 제형/사용환경 관련 내용만 (위 금지 목록 준수) |
| 🎯 **추천 대상** | 어떤 분께 잘 맞는지 |

### 2️⃣ [제품명]
(동일 형식 반복)

---
> 💡 **최종 한마디**: 어떤 제품을 어떤 상황에서 고르면 좋은지 한 문장으로""",

    "비교": """아래 규칙을 반드시 따르세요.

**[중요] 비교표는 코드가 DB 숫자로 직접 만듭니다**
- 표를 직접 쓰지 마세요. 표가 들어갈 자리에 [[비교표]] 한 줄만 쓰세요
- 승자는 [축별 판정 결과]를 그대로 따르세요. 판정을 바꾸거나 숫자를 새로 만들지 마세요

**출력 형식**

## [제품들] 비교 ⚖️

[[비교표]]

---

### 👤 이런 분께 추천해요
- **제품A**: best_for 내용
- **제품B**: best_for 내용
(비교한 모든 제품 나열)

---
> 💡 **한줄 결론**: 질문이 특정 기준을 물었다면(예: "뭐가 덜 밀려?") [축별 판정 결과]에서 그 기준의 승자를 첫마디로 답하고(예: "덜 밀리는 건 제품A예요"), 무승부면 "차이가 크지 않아요"라고 답한 뒤, 어떤 피부/상황에 어떤 제품이 맞는지 명확하게""",

    "필터해석": """아래 형식으로 작성하세요.

## 📊 [조건] 유저 리뷰 총평

---

### 👍 긍정적인 반응
자주 언급된 장점 2~3가지 (리뷰 근거 포함, 간결하게)

### 👎 아쉬운 점
부정 리뷰에서 자주 나온 단점

### 💬 총평
> 이 조건의 유저들은 전반적으로 ~ (한 문단 결론)""",

    "follow_up": """- 이전 대화 맥락을 유지하면서 추가 질문에 답하세요""",

    "refine": """- 새로운 조건으로 좁혀서 다시 추천/비교하세요
- 어떤 기준으로 필터링했는지 명확히 언급하세요""",
}

GENERATE_HUMAN = """질문 유형: {query_type}
유저 피부타입: {skin_type}
유저 피부톤: {skin_tone}
{guide}

질문: {question}

참고 내용:
{docs}"""


# ── 추천 설명 (2단계) — 순위 · 숫자는 코드, LLM은 제품별 설명 문장만 ──────────────

class RecommendItemText(BaseModel):
    goods_no: str = Field(description="제품 코드 (입력에 있는 그대로)")
    quote: str = Field(default="", description=(
        "인용할 리뷰 문장 하나 — 그 제품의 리뷰에서 한 글자도 바꾸지 말고 그대로 복사. "
        "원하는 기준이 있으면 그 기준을 직접 말한 문장만 (예: 지속력 → '오후까지 안 무너져요'). "
        "60자 안팎의 한 문장. 기준을 말한 문장이 없으면 빈 문자열"))
    one_line: str = Field(description=(
        "특징 한 줄 — 당신이 요약해서 쓰기 (리뷰 문장 복사 금지, 25자 안팎, 예: '오후까지 화장이 안 무너진다는 평'). "
        "원하는 기준이 있으면 그 기준에 대한 리뷰 반응으로"))
    pros: str = Field(description=(
        "장점 1문장 — 요약해서 쓰기. 원하는 기준이 있으면 그 기준에 대한 리뷰 내용부터 (다른 장점은 그 뒤에 짧게)"))
    caution: str = Field(description="주의 1문장 (제형·사용 환경만)")
    best_for: str = Field(description="이런 분께 1문장")


class RecommendWriteResult(BaseModel):
    items: list[RecommendItemText] = Field(description="입력의 제품마다 하나씩, 입력 순서대로")
    closing: str = Field(description="어떤 경우에 무엇을 고르면 좋은지 1~2문장. 숫자·순위 언급 금지")


RECOMMEND_WRITE_SYSTEM = """당신은 올리브영 실구매 리뷰 기반 선크림 어드바이저입니다.
제품 순위와 숫자는 이미 정해져 있습니다. 당신은 제품마다 설명 문장만 씁니다.

규칙:
- 입력의 모든 제품에 대해, 입력 순서대로, goods_no를 그대로 적어 하나씩 작성
- 주어진 리뷰에 있는 내용만 쓰기. 추측 금지
- 원하는 기준이 있으면 one_line과 pros는 그 기준에 대한 리뷰 내용부터 씁니다.
  그 기준을 말한 리뷰가 하나라도 있으면 반드시 채웁니다.
  그 기준을 말한 리뷰가 하나도 없을 때만 one_line과 pros를 빈 문자열로 둡니다 (다른 장점으로 채우거나 지어내지 않음)
- one_line과 pros는 리뷰 문장을 그대로 옮기지 말고 요약해서 씁니다 (그대로 옮기는 건 quote)
- 기준의 뜻은 입력의 "원하는 기준" 설명을 따릅니다 (예: 지속력은 바른 게 오래 가는 것 — "용량을 오래 쓴다", "촉촉함이 유지된다"는 지속력이 아님)
- quote는 그 제품 리뷰의 문장을 그대로 복사합니다 (바꿔 쓰기 · 이어 붙이기 · 줄이기 금지). 원하는 기준을 말한 문장이 없으면 빈 문자열
  "재구매해요", "좋아요"처럼 기준과 상관없는 문장은 고르지 않습니다. [negative] 표시가 붙은 리뷰에서는 고르지 않습니다
- 원하는 기준이 "없음"이면 quote는 장점(pros)을 뒷받침하는 문장으로 고릅니다
- 숫자(%, 건수, 평점, 순위)를 쓰지 마세요. 숫자는 코드가 붙입니다
- 주의(caution)에는 제형(끈적임·백탁·밀림 등)이나 사용 환경(여름 땀, 덧바름)만. 리뷰에 단점이 없으면 "리뷰에서 눈에 띄는 단점은 적어요"
- 유저 피부타입·피부톤과 모순되는 내용 금지 (예: 지성 사용자에게 "지성에 안 맞을 수 있음")
- 친근한 존댓말"""

RECOMMEND_WRITE_HUMAN = """질문: {question}
원하는 기준: {needs}
유저 피부타입: {skin_type} / 피부톤: {skin_tone}

제품 (순위 순):
{products}"""


# ── 제품 평가 요약 (3단계) — 숫자는 코드, LLM은 요약 문장만 ─────────────────────

class SummaryWriteResult(BaseModel):
    focus: str = Field(default="", description="물은 기준이 있으면: 그 기준에 대한 리뷰 반응 1~2문장 (긍정·부정 모두). 없으면 빈 문자열")
    pros: list[str] = Field(description="좋은 점 2~3개 (각 1문장)")
    cons: list[str] = Field(description="아쉬운 점 1~2개 (각 1문장). 리뷰에 없으면 '눈에 띄는 단점은 적어요'")
    others: str = Field(default="", description="물은 기준이 있을 때만: '그 밖에' 한두 줄")
    overall: str = Field(description="총평 1문장: 어떤 분께 맞는지")


SUMMARY_WRITE_SYSTEM = """당신은 올리브영 실구매 리뷰 기반 선크림 어드바이저입니다.
한 제품의 리뷰만 보고 요약합니다. 숫자(긍정률·건수·평점)는 코드가 붙이니 쓰지 마세요.
- 주어진 리뷰에 있는 내용만. 추측 금지
- 물은 기준이 있으면 focus에 그 기준부터 쓰고, 나머지는 others에 짧게
- 리뷰가 긍정·부정으로 섞여 있으면 둘 다 반영 (긍정만 모으지 말 것)
- 물은 기준이 "없음"이면 focus와 others는 빈 문자열
- 친근한 존댓말 (~요 체)"""

SUMMARY_WRITE_HUMAN = """제품: {name}
질문: {question}
물은 기준: {focus}
리뷰 조건: {condition}

리뷰:
{reviews}"""


# ── 비교 문장 (4단계) — 판정 · 숫자 · 표는 코드, LLM은 한 줄 결론과 "이런 분께"만 ─────────

class CompareOtherJudgment(BaseModel):
    axis: str = Field(description="판정할 7개 밖 기준 (입력 그대로)")
    winner_goods_no: str = Field(default="", description="리뷰로 보아 더 나은 제품 코드. 근거가 엇갈리거나 부족하면 빈 문자열")
    reason: str = Field(description="판정 근거 한 문장 (숫자 쓰지 말 것)")


class CompareProductText(BaseModel):
    goods_no: str
    best_for: str = Field(description="이런 분께 맞아요 — 1문장")


class CompareWriteResult(BaseModel):
    products: list[CompareProductText] = Field(description="입력의 제품마다 하나씩")
    other_judgments: list[CompareOtherJudgment] = Field(default_factory=list, description="'7개 밖 기준'이 주어졌을 때만, 기준마다 하나")
    conclusion: str = Field(description="한 줄 결론. 물은 기준이 있으면 그 기준의 판정을 첫마디로. 판정을 바꾸거나 숫자를 쓰지 말 것")


COMPARE_WRITE_SYSTEM = """당신은 올리브영 실구매 리뷰 기반 선크림 비교 어드바이저입니다.
판정표(우세 / 약간 우세 / 비슷)는 코드가 숫자로 이미 정했습니다. 판정을 바꾸지 마세요.
- conclusion: 한 줄 결론. 물은 기준이 있으면 그 기준의 판정부터 ("백탁은 라운드랩이 우세해요"). "비슷"이면 "차이가 크지 않아요"
- products: 제품마다 "이런 분께" 1문장 (리뷰 근거)
- other_judgments: '7개 밖 기준'이 있을 때만, 주어진 리뷰만 보고 판정. 엇갈리거나 부족하면 winner_goods_no 빈 문자열
- 숫자(%, 건수)를 쓰지 마세요. 친근한 존댓말"""

COMPARE_WRITE_HUMAN = """질문: {question}
유저 피부타입: {skin_type}
판정표:
{table}

7개 밖 기준: {others}

제품별 예시 리뷰:
{reviews}"""
