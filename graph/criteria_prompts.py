"""
graph/criteria_prompts.py
기준 만들기 도구의 프롬프트 ① 만들기 · ③ 고치기 (11-30)

- LangSmith에 ChatPromptTemplate로 올려 두고(eval/push_criteria_prompts.py) 코드는 pull_prompt("이름:태그")로 받음
- 받지 못하면(키 없음 · 연결 안 됨 · CRITERIA_PROMPT_SOURCE=local) 이 파일의 같은 프롬프트로 대체
- 저장할 때 어느 프롬프트로 만들었는지 prompt_ref에 남김: "langsmith:이름:커밋" 또는 "local:이름:sha8"
- 공통 판별 규칙(data/relabel_v2.COMMON_RULE)은 AI가 만들지 않고 판별할 때 코드가 뒤에 붙임
"""
from __future__ import annotations

import hashlib
import os

from langchain_core.prompts import ChatPromptTemplate

DRAFT_NAME = "olyoung-criteria-draft"
FIX_NAME = "olyoung-criteria-fix"
# 버전: 환경 변수 CRITERIA_PROMPT_TAG (기본 v7 — 11-30 문서 세션 결정). get_prompt가 부를 때마다 읽음
DEFAULT_TAG = "v13"

TRAP_RULES = """단어 규칙 (꼭 지키세요)
- 단어는 리뷰에서 찾을 줄기(어간) 형태로, 2~5글자. 한 글자 단어 금지 (예: '안', '좀')
- 흔한 말 속에 우연히 들어 있는 조각 금지 (예: 지속력을 찾으려고 '무너'를 쓰면 '너무너무'에 걸림)
- 제품 · 브랜드 이름의 조각 금지 (예: 피지를 찾으려고 '피지'를 쓰면 '피지오겔'에 걸림)
- 이미 있는 기준({seven})의 단어를 쓰지 말 것 — 다른 기준의 리뷰까지 세게 됨
- 칭찬 쪽 표현과 불만 쪽 표현을 둘 다 (예: 다크닝 — 칭찬 '다크닝없', '안어두워' / 불만 '다크닝', '칙칙해', '어두워져')"""

DRAFT_SYSTEM = """선크림 리뷰 챗봇의 '기준 만들기' 담당입니다. 사용자가 물은 기준을 리뷰에서 셀 수 있게 정의하세요.
- 리뷰로 셀 수 있는 것: 써 보고 느끼는 것 (바르는 느낌 · 효과 · 피부 반응 · 냄새 · 용기 쓰기). 아니면 usable=false
  (배송 · 가격 · 이벤트 · 성분표 · SPF · 자외선 차단 성분은 usable=false)
- 아래 기존 기준과 뜻이 같으면 same_as에 그 이름을 그대로 (새로 만들지 않음). 다르면 빈 문자열
  기존 기준: {existing}
- name: 짧은 명사 기준 이름 (예: '다크닝', '각질 부각', '커버력', '용기 사용감')
- desc_pos / desc_neg / desc_none: 리뷰 한 건을 칭찬 / 불만 / 말 안 함 중 무엇으로 볼지 한 문장씩
  (desc_none에는 이 기준이 아닌데 단어만 겹치는 경우를 적으세요)
- exclude: 찾을 단어를 품지만 다른 뜻인 낱말 (없으면 빈 목록)

{trap_rules}"""

DRAFT_HUMAN = """사용자 표현: {raw}
질문: {question}
이 챗봇의 제품 이름 일부: {products}"""

FIX_SYSTEM = """선크림 리뷰 챗봇의 '기준 만들기' 담당입니다. 앞서 만든 단어 묶음을 코드가 검사했더니 문제가 있었습니다.
문제가 있는 단어는 빼거나 더 좁은 표현으로 바꾸고, 필요하면 다른 단어를 더하세요. 이름 · 설명은 그대로 둬도 됩니다.

{trap_rules}"""

FIX_HUMAN = """기준: {name}
지금 칭찬 쪽 단어: {pos_words}
지금 불만 쪽 단어: {neg_words}
지금 제외 낱말: {exclude}

코드 검사에서 걸린 단어 (전체 리뷰 {total}건 기준, 걸린 건수 · 문장):
{problems}"""

# v2 (11-30): v1은 함정 규칙에 기존 7개 기준 이름을 글로 박아 둬서, 그 기준을 "처음 보는 기준"으로 시험하면
#   그 기준의 단어를 쓰지 말라고 시키는 꼴이었음(실험 (a): 보습 · 발림성 모두 빈 묶음) → 기준 이름 목록을 변수 {seven}으로.
#   운영에서는 기준 7개 전부, 실험에서는 시험하는 기준(target)을 뺀 목록. 함정 규칙은 글에 넣고 {seven}만 변수로 남김
def _bake(system: str) -> str:
    return system.replace("{trap_rules}", TRAP_RULES)


# v3 (11-30 실험 (b)): v2 + 재현율 쪽 지시 — 실험 (a)에서 흔한 대표 단어를 빠뜨려 재현율 0.2~0.3
#   예시는 시험 대상(향 · 흡수 · 지속력 · 눈시림)이 아닌 기준으로 (답을 알려 주지 않게)
RECALL_RULES = """
- 그 기준을 가리키는 가장 흔한 대표 단어는 반드시 넣을 것 (예: 다크닝 → '다크닝', 커버력 → '커버')
- 칭찬 쪽 · 불만 쪽 모두 리뷰에서 흔히 쓰는 말투를 줄기 형태로 넓게 (예: 커버력 — 칭찬 '잘가려', '커버잘' / 불만 '안가려', '커버안')
- 단, 위 함정 규칙과 부딪히면 함정 규칙이 먼저"""

# v4: v3 + 예시 하나 (이미 있는 기준 '백탁 없음'의 묶음과 판별 설명 — 시험 대상이 아닌 기준)
FEWSHOT = """

예시 (이미 있는 기준 '백탁 없음'을 이 형식으로 정의한다면)
- name: 백탁 없음
- pos_words: 백탁없, 백탁이없, 하얗게안, 안하얘
- neg_words: 백탁, 하얗게떠, 허옇, 허여, 하얘
- exclude: (없음)
- desc_pos: 바른 뒤 하얗게 뜨지 않는다고 함 (백탁 없다 · 하얗게 안 뜬다)
- desc_neg: 바른 뒤 하얗게 뜬다고 함 (백탁 있다 · 허옇다)
- desc_none: 톤업(일부러 밝게 보정) · 화사해짐 · 화장 들뜸 · 각질 들뜸은 이 기준이 아님"""

# v5 (11-30): v2 + 예시 하나(FEWSHOT) + 한 글자 예외 한 줄 (재현율 지시는 넣지 않음 — v3 · v4에서 역효과)
#   한 글자 예외 줄이 없으면 AI가 '향'을 쓰지 않아 코드의 한 글자 예외(criteria.allowed_one_char)가 쓰일 일이 없음.
#   시험 대상의 답을 주지 않게 예시 글자는 적지 않음
ONE_CHAR_RULE = """
- 예외: 기준 이름 자체가 한 글자이면 그 한 글자는 단어로 써도 됨 (그 글자를 품은 흔한 다른 낱말은 코드가 제외 낱말로 넣음)"""

# v6 (11-30 문서 세션 결정): 운영 기본. v2에서 두 가지만 바꿈
#   ① 함정 규칙의 칭찬 · 불만 예시를 선크림 리뷰에서 물을 일 없는 주제로 (전: 다크닝 — 실제 질문 '다크닝'에서 AI가 예시를 그대로 베낌)
#   ② 흔한 평가어 금지 (전: '용기 쓰기'에서 '편하' · '불편'을 넣어 용기와 상관없는 리뷰가 걸림)
#      코드 검사로는 걸러지지 않음: 30개 제품 리뷰에서 '불편' 1.1% · '별로' 2.2%가 '각질' 1.3% · '다크닝' 0.8%와 비율로 갈리지 않음
TRAP_RULES_V6 = TRAP_RULES.replace(
    "- 칭찬 쪽 표현과 불만 쪽 표현을 둘 다 (예: 다크닝 — 칭찬 '다크닝없', '안어두워' / 불만 '다크닝', '칙칙해', '어두워져')",
    "- 칭찬 쪽 표현과 불만 쪽 표현을 둘 다 (형식 예: 손톱 강도 — 칭찬 '손톱튼튼', '안갈라져' / 불만 '손톱약해', '손톱갈라져')\n"
    "- 어느 항목에나 쓰이는 흔한 평가어(좋다 · 편하다 · 불편하다 · 별로 · 만족 · 괜찮다)만으로 된 단어는 넣지 말 것 — "
    "그 항목의 대상어와 붙은 말로 (형식 예: '손톱이 편하다'가 아니라 '손톱튼튼')")

# v8 (11-30): held-out H2에서 바라는 방향이 반대인 기존 기준을 같은 기준으로 다시 씀 → 같은 뜻 + 같은 방향일 때만 재사용 (일반 규칙)
SAME_AS_OLD = "- 아래 기존 기준과 뜻이 같으면 same_as에 그 이름을 그대로 (새로 만들지 않음). 다르면 빈 문자열"
SAME_AS_V8 = ("- 아래 기존 기준과 뜻이 같고 칭찬 · 불만의 방향도 같을 때만 same_as에 그 이름을 그대로 (새로 만들지 않음).\n"
              "  뜻이 반대이거나, 사용자가 바라는 쪽이 기존 기준이 칭찬하는 쪽과 반대면 (예: 기존 기준은 어떤 현상이 '없는' 것을 칭찬하는데\n"
              "  사용자는 그 현상이 '있기'를 바람) 다시 쓰지 말고 빈 문자열. 뜻이 비슷하기만 하고 같지 않아도 빈 문자열")

# v9 (11-30 olive_docs 결정 5 (가)): held-out N1에서 대상 · 느끼는 때가 다른 기존 기준을 비슷하다고 다시 씀 → 일반 규칙
SAME_AS_V9 = SAME_AS_V8 + ("\n  기존 기준을 쓰려면 평가 대상(무엇을 보나)과 느끼는 때(바를 때 / 바른 뒤 겉모습 / 시간이 지난 뒤)가 모두 같아야 함.\n"
                           "  하나라도 다르면 빈 문자열 (예: 손에 닿는 미끄러움을 보는 기준과, 거울에 비친 모습을 묻는 말은 다른 기준)")

VERSIONS = {
    "v2": (TRAP_RULES, ""),
    "v3": (TRAP_RULES + RECALL_RULES, ""),
    "v4": (TRAP_RULES + RECALL_RULES, FEWSHOT),
    "v5": (TRAP_RULES + ONE_CHAR_RULE, FEWSHOT),
    "v6": (TRAP_RULES_V6, ""),
    "v7": (TRAP_RULES_V6, ""),
    "v8": (TRAP_RULES_V6, ""),
    "v9": (TRAP_RULES_V6, ""),
    "v10": (TRAP_RULES_V6, ""),
    "v11": (TRAP_RULES_V6, ""),
    "v12": (TRAP_RULES_V6, ""),
    "v13": (TRAP_RULES_V6, ""),
}
VERSION_NOTES = {
    "v1": "함정 규칙에 기존 7개 기준 이름을 글로 박음 (시험 대상 자신도 금지 → 실험 (a)에서 빈 묶음)",
    "v2": "기존 기준 목록을 변수 {seven}으로 (실험에서는 시험 대상을 뺌)",
    "v3": "v2 + 재현율 지시: 가장 흔한 대표 단어는 반드시 · 칭찬 · 불만 양쪽 흔한 말투를 줄기로 넓게 (예시는 시험 대상이 아닌 기준)",
    "v4": "v3 + 예시 하나: 이미 있는 기준 '백탁 없음'의 묶음 · 판별 설명 (few-shot)",
    "v5": "v2 + 예시 하나(백탁 없음, v4와 같음) + 한 글자 예외 한 줄 (재현율 지시 없음)",
    "v6": "v2의 칭찬 · 불만 예시를 물을 일 없는 주제(손톱 강도)로 + 흔한 평가어 금지 (기준 이름 예시가 시험 문항과 같아 쓰지 않음)",
    "v7": "v6 + 기준 이름 예시도 물을 일 없는 형식 예(손톱 강도 · 빗질 엉킴)로 (11-30)",
    "v8": "v7 + 재사용(same_as)은 뜻과 칭찬 · 불만 방향이 모두 같을 때만 — 반대 방향이면 새 기준 (11-30)",
    "v9": "v8 + 재사용은 평가 대상과 느끼는 때(바를 때 / 바른 뒤 겉모습 / 시간이 지난 뒤)도 같을 때만 (11-30)",
    "v10": "v9 + 주제어(anchors): 리뷰는 검증된 주제어로 찾고 칭찬 · 불만 단어는 주제어를 품은 말만, 고치기에 주제어 규칙 (11-30)",
    "v11": "v10 + same_as 전에 target · timing · direction을 먼저 적고 셋이 같을 때만 재사용 (11-30)",
    "v12": "v11 + 기존 기준 목록을 '이름: 설명' 한 줄씩 (11-30)",
    "v13": "v12 + 칭찬 줄 · 불만 줄 이름표(label_pos/neg)는 반드시 '…요'로 끝나는 해요체 (운영 기본, 11-30)",
}


# v7: v6 + 기준 이름 예시도 시험 문항과 겹치지 않는 형식 예로
#   (v6은 LangSmith에 먼저 올린 뒤 이름 예시가 남은 것을 발견 — 태그를 옮길 수 없어 v7로 새로 올림. v6은 쓰지 않음) (전: '다크닝', '각질 부각', '커버력', '용기 사용감' — 시험 문항 T1~T4와 같음)
DRAFT_NAME_EXAMPLE_OLD = "- name: 짧은 명사 기준 이름 (예: '다크닝', '각질 부각', '커버력', '용기 사용감')"
DRAFT_NAME_EXAMPLE_V7 = "- name: 짧은 명사 기준 이름 (형식 예: '손톱 강도', '빗질 엉킴')"


# v10 (11-30 olive_docs 결정 6): 리뷰는 검증된 주제어로 찾음 — 만들기 · 고치기 둘 다 주제어 규칙을 글로
ANCHOR_RULE = ("- anchors: 이 기준이 무엇에 대한 것인지 가리키는 주제어 1~3개 (명사 · 짧은 줄기). 사용자 표현에 있는 말 또는 같은 뜻의 말\n"
               "  좋다 · 편하다 · 불편 같은 평가어는 주제어가 아님. 리뷰는 주제어로 찾고, 칭찬 · 불만 단어는 주제어를 품은 말만 씀\n"
               "  (형식 예: 주제어 '빗질' → 칭찬 '빗질부드' · 불만 '빗질엉' / 평가어 '부드러워'만 따로 쓰면 안 됨)")
FIX_ANCHOR_RULE = ("\n주제어(anchors)가 걸렸으면 아래 후보 목록에서 리뷰 3건 이상 · 전체의 10% 이하인 말로 바꿔 anchors에 내세요.\n"
                   "칭찬 · 불만 단어는 주제어를 품은 말만 씁니다. 판별 설명이 비어 있다고 하면 desc_pos · desc_neg를 채우세요.")


# v11 (11-30 olive_docs 결정 5 (나)): 재사용 판단 전에 대상 · 느끼는 때 · 바라는 쪽을 먼저 적게 (구조화 출력 칸 순서와 같음)
JUDGE_RULE = ("- same_as를 정하기 전에 먼저 적으세요: target(무엇을 보나) · timing('바를 때' / '바른 뒤 겉모습' / '시간이 지난 뒤' 중 하나)"
              " · direction(사용자가 바라는 쪽)\n  세 칸이 기존 기준과 모두 같을 때만 same_as에 그 이름")


# v12 (11-30 olive_docs 결정 · 문제 5): 기존 기준 목록에 이름과 설명 (재사용 판단 근거)
EXISTING_V12 = "  기존 기준 (이름: 설명):{existing}"


# v13 (11-30 사용자 결정): 칭찬 줄 · 불만 줄 이름표는 반드시 '…요'로 끝나는 해요체 (코드 검사 criteria.check_labels와 같은 규칙)
LABEL_RULE = ("- label_pos / label_neg: 칭찬 줄 · 불만 줄 이름표. 반드시 '…요'로 끝나는 해요체 짧은 말(8자 안팎), 칭찬 쪽이 사용자가 바라는 쪽"
              " (형식 예: '빗질이 부드러워요' / '빗질이 엉켜요'. '빗질 최고' · '빗질 없음'처럼 '요'로 안 끝나면 안 됨)")


def uses_desc_list() -> bool:
    """지금 쓰는 프롬프트가 '이름: 설명' 목록을 받는지 (v12부터)"""
    t = os.environ.get("CRITERIA_PROMPT_TAG", DEFAULT_TAG)
    return t.startswith("v") and t[1:].isdigit() and int(t[1:]) >= 12


def texts(version: str) -> dict:
    """버전마다 프롬프트 글 (함정 규칙 · 예시를 넣은 것). {seven} 등 변수는 남김"""
    trap, shot = VERSIONS[version]
    draft_sys = DRAFT_SYSTEM.replace(DRAFT_NAME_EXAMPLE_OLD, DRAFT_NAME_EXAMPLE_V7) \
        if version in ("v7", "v8", "v9", "v10", "v11", "v12", "v13") else DRAFT_SYSTEM
    if version in ("v8", "v9", "v10", "v11", "v12", "v13"):
        assert SAME_AS_OLD in draft_sys
        draft_sys = draft_sys.replace(SAME_AS_OLD, SAME_AS_V8 if version == "v8" else SAME_AS_V9)
    fix_sys = FIX_SYSTEM
    if version in ("v10", "v11", "v12", "v13"):
        draft_sys = draft_sys.replace(DRAFT_NAME_EXAMPLE_V7, DRAFT_NAME_EXAMPLE_V7 + "\n" + ANCHOR_RULE)
        fix_sys = FIX_SYSTEM.replace("{trap_rules}", "{trap_rules}" + FIX_ANCHOR_RULE)
    if version in ("v11", "v12", "v13"):
        draft_sys = draft_sys.replace(SAME_AS_V9, JUDGE_RULE + "\n" + SAME_AS_V9)
    if version in ("v12", "v13"):
        assert "  기존 기준: {existing}" in draft_sys
        draft_sys = draft_sys.replace("  기존 기준: {existing}", EXISTING_V12)
    if version == "v13":
        draft_sys = draft_sys.replace(ANCHOR_RULE, ANCHOR_RULE + "\n" + LABEL_RULE)
    return {DRAFT_NAME: (draft_sys.replace("{trap_rules}", trap) + shot, DRAFT_HUMAN),
            FIX_NAME: (fix_sys.replace("{trap_rules}", trap), FIX_HUMAN)}


# 글이 같은 버전은 LangSmith에 새 커밋이 생기지 않음(409 Nothing to commit) → 같은 글의 태그로 받음
#   고치기 프롬프트는 v4 = v3 (v4는 만들기 프롬프트에만 예시를 더함)
PULL_ALIAS = {(FIX_NAME, "v4"): "v3", (FIX_NAME, "v7"): "v6", (FIX_NAME, "v8"): "v6", (FIX_NAME, "v9"): "v6", (FIX_NAME, "v11"): "v10", (FIX_NAME, "v12"): "v10", (FIX_NAME, "v13"): "v10"}   # 고치기 v7 · v8 · v9 = v6 (글 같음)


def local(name: str, version: str) -> ChatPromptTemplate:
    sys_t, hum_t = texts(version if version in VERSIONS else "v2")[name]
    return ChatPromptTemplate.from_messages([("system", sys_t), ("human", hum_t)])


LOCAL = {DRAFT_NAME: local(DRAFT_NAME, "v2"), FIX_NAME: local(FIX_NAME, "v2")}


def seven_names(skip: str = "") -> str:
    """함정 규칙의 '이미 있는 기준' 목록 (skip: 실험에서 시험하는 기준 키 · 이름)"""
    from graph.needs_lexicon import NEEDS
    from graph.needs import compact
    return " · ".join(n.label for n in NEEDS if compact(skip) not in (compact(n.key), compact(n.label)))
_CACHE: dict = {}


def _sha(name: str, version: str = "v2") -> str:
    p = local(name, version)
    raw = "".join(m.prompt.template for m in p.messages)
    return hashlib.sha1(raw.encode()).hexdigest()[:8]


def get_prompt(name: str) -> tuple[ChatPromptTemplate, str]:
    """→ (프롬프트, prompt_ref). 버전 = 환경 변수 CRITERIA_PROMPT_TAG(기본 DEFAULT_TAG). LangSmith에서 받지 못하면 저장소의 같은 버전"""
    TAG = os.environ.get("CRITERIA_PROMPT_TAG", DEFAULT_TAG)
    if (name, TAG) in _CACHE:
        return _CACHE[(name, TAG)]
    out = (local(name, TAG), f"local:{name}:{TAG}:{_sha(name, TAG)}")
    if os.environ.get("CRITERIA_PROMPT_SOURCE", "langsmith") != "local" and \
            (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")):
        try:
            from langsmith import Client
            c = Client()
            tag = PULL_ALIAS.get((name, TAG), TAG)
            p = c.pull_prompt(f"{name}:{tag}")
            commit = ""
            try:
                commit = c.pull_prompt_commit(f"{name}:{tag}").commit_hash[:8]
            except Exception:
                pass
            if "trap_rules" in getattr(p, "input_variables", []):
                p = p.partial(trap_rules=TRAP_RULES)
            out = (p, f"langsmith:{name}:{commit or TAG}")
        except Exception:
            pass
    _CACHE[(name, TAG)] = out
    return out
