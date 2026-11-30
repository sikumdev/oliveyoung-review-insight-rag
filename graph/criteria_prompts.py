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
# 버전: 환경 변수 CRITERIA_PROMPT_TAG (기본 v2 — 운영 기본값은 문서 세션 확인 뒤에 바꿈). get_prompt가 부를 때마다 읽음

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

VERSIONS = {
    "v2": (TRAP_RULES, ""),
    "v3": (TRAP_RULES + RECALL_RULES, ""),
    "v4": (TRAP_RULES + RECALL_RULES, FEWSHOT),
    "v5": (TRAP_RULES + ONE_CHAR_RULE, FEWSHOT),
}
VERSION_NOTES = {
    "v1": "함정 규칙에 기존 7개 기준 이름을 글로 박음 (시험 대상 자신도 금지 → 실험 (a)에서 빈 묶음)",
    "v2": "기존 기준 목록을 변수 {seven}으로 (실험에서는 시험 대상을 뺌)",
    "v3": "v2 + 재현율 지시: 가장 흔한 대표 단어는 반드시 · 칭찬 · 불만 양쪽 흔한 말투를 줄기로 넓게 (예시는 시험 대상이 아닌 기준)",
    "v4": "v3 + 예시 하나: 이미 있는 기준 '백탁 없음'의 묶음 · 판별 설명 (few-shot)",
    "v5": "v2 + 예시 하나(백탁 없음, v4와 같음) + 한 글자 예외 한 줄 (재현율 지시 없음)",
}


def texts(version: str) -> dict:
    """버전마다 프롬프트 글 (함정 규칙 · 예시를 넣은 것). {seven} 등 변수는 남김"""
    trap, shot = VERSIONS[version]
    return {DRAFT_NAME: (DRAFT_SYSTEM.replace("{trap_rules}", trap) + shot, DRAFT_HUMAN),
            FIX_NAME: (FIX_SYSTEM.replace("{trap_rules}", trap), FIX_HUMAN)}


# 글이 같은 버전은 LangSmith에 새 커밋이 생기지 않음(409 Nothing to commit) → 같은 글의 태그로 받음
#   고치기 프롬프트는 v4 = v3 (v4는 만들기 프롬프트에만 예시를 더함)
PULL_ALIAS = {(FIX_NAME, "v4"): "v3"}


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
    """→ (프롬프트, prompt_ref). 버전 = 환경 변수 CRITERIA_PROMPT_TAG(기본 v2). LangSmith에서 받지 못하면 저장소의 같은 버전"""
    TAG = os.environ.get("CRITERIA_PROMPT_TAG", "v2")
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
