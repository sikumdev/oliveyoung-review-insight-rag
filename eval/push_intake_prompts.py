"""eval/push_intake_prompts.py — 질문 해석(intake) 시스템 프롬프트를 LangSmith에 기록 (돈 0). python eval/push_intake_prompts.py v2
  운영은 저장소 글(graph/prompts.INTAKE_PROMPT_VERSIONS) — LangSmith는 버전 기록용"""
import hashlib
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langsmith import Client  # noqa: E402
from graph.prompts import INTAKE_PROMPT_VERSIONS, INTAKE_PROMPT_NOTES  # noqa: E402

v = sys.argv[1] if len(sys.argv) > 1 else "v2"
text = INTAKE_PROMPT_VERSIONS[v]
p = ChatPromptTemplate.from_messages([("system", text.replace("{", "{{").replace("}", "}}"))])
sha = hashlib.sha1(text.encode()).hexdigest()[:8]
try:
    url = Client().push_prompt("olyoung-intake-system", object=p, description="올리브영 선크림 챗봇 · 질문 해석 시스템 프롬프트 (11-30)",
                               commit_description=f"{v}: {INTAKE_PROMPT_NOTES.get(v, '')}", is_public=False, commit_tags=[v.replace(".", "-")])   # LangSmith 태그엔 점을 못 씀 (v3.1 → v3-1)
    out = {"url": url.split("?")[0], "local_sha": sha, "tag": v.replace(".", "-")}
except Exception as e:
    out = {"error": str(e)[:300], "local_sha": sha}
json.dump(out, open(f"eval/stage_logs/intake_prompts_push_{v}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
