"""
eval/push_criteria_prompts.py
기준 만들기 도구의 프롬프트 ① 만들기 · ③ 고치기를 LangSmith에 ChatPromptTemplate로 올림 (11-30, 돈 0)
  - 함정 규칙(TRAP_RULES)은 글에 넣어 올림 → 받는 쪽에서 채울 변수는 원래 입력만
  - 코드는 graph/criteria_prompts.get_prompt가 pull_prompt("이름:태그")로 받고, 실패하면 저장소의 같은 프롬프트로 대체
    python eval/push_criteria_prompts.py v2   → stage_logs/criteria_prompts_push_v2.json (v1 기록은 criteria_prompts_push.json)
"""
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langsmith import Client  # noqa: E402
from graph.criteria_prompts import (DRAFT_NAME, FIX_NAME, DRAFT_SYSTEM, DRAFT_HUMAN, FIX_SYSTEM, FIX_HUMAN,  # noqa: E402
                                    TRAP_RULES, _sha)


def baked(system: str, human: str) -> ChatPromptTemplate:
    """함정 규칙을 글에 넣음 (v2부터 '이미 있는 기준' 목록은 변수 {seven}으로 남음)"""
    return ChatPromptTemplate.from_messages([("system", system.replace("{trap_rules}", TRAP_RULES)), ("human", human)])


VERSION = sys.argv[1] if len(sys.argv) > 1 else "v2"


if __name__ == "__main__":
    c = Client()
    out = {}
    for name, p in ((DRAFT_NAME, baked(DRAFT_SYSTEM, DRAFT_HUMAN)), (FIX_NAME, baked(FIX_SYSTEM, FIX_HUMAN))):
        try:
            url = c.push_prompt(name, object=p, description="올리브영 선크림 챗봇 · 기준 만들기 도구 (11-30)",
                                is_public=False, commit_tags=[VERSION])
            out[name] = {"url": url.split("?")[0], "local_sha": _sha(name), "tag": VERSION}   # 조직 번호(쿼리)는 기록하지 않음
        except Exception as e:
            msg = str(e)
            out[name] = {"error": msg[:300], "local_sha": _sha(name)}
    json.dump(out, open(f"eval/stage_logs/criteria_prompts_push_{VERSION}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
