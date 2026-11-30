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
TAG = os.environ.get("CRITERIA_PROMPT_TAG", "v2")      # 실험에서 버전을 바꿀 때: CRITERIA_PROMPT_TAG=v2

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


LOCAL = {
    DRAFT_NAME: ChatPromptTemplate.from_messages([("system", _bake(DRAFT_SYSTEM)), ("human", DRAFT_HUMAN)]),
    FIX_NAME: ChatPromptTemplate.from_messages([("system", _bake(FIX_SYSTEM)), ("human", FIX_HUMAN)]),
}


def seven_names(skip: str = "") -> str:
    """함정 규칙의 '이미 있는 기준' 목록 (skip: 실험에서 시험하는 기준 키 · 이름)"""
    from graph.needs_lexicon import NEEDS
    from graph.needs import compact
    return " · ".join(n.label for n in NEEDS if compact(skip) not in (compact(n.key), compact(n.label)))
_CACHE: dict = {}


def _sha(name: str) -> str:
    p = LOCAL[name]
    raw = "".join(m.prompt.template for m in p.messages)
    return hashlib.sha1(raw.encode()).hexdigest()[:8]


def get_prompt(name: str) -> tuple[ChatPromptTemplate, str]:
    """→ (프롬프트, prompt_ref). LangSmith에서 받지 못하면 저장소의 같은 프롬프트"""
    if name in _CACHE:
        return _CACHE[name]
    out = (LOCAL[name], f"local:{name}:{_sha(name)}")
    if os.environ.get("CRITERIA_PROMPT_SOURCE", "langsmith") != "local" and \
            (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")):
        try:
            from langsmith import Client
            c = Client()
            p = c.pull_prompt(f"{name}:{TAG}")
            commit = ""
            try:
                commit = c.pull_prompt_commit(f"{name}:{TAG}").commit_hash[:8]
            except Exception:
                pass
            if "trap_rules" in getattr(p, "input_variables", []):
                p = p.partial(trap_rules=TRAP_RULES)
            out = (p, f"langsmith:{name}:{commit or TAG}")
        except Exception:
            pass
    _CACHE[name] = out
    return out
