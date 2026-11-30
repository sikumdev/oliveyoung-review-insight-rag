"""eval/push_agent_prompts.py — 에이전트 시스템 프롬프트 + 도구 설명을 LangSmith에 기록 (돈 0). python eval/push_agent_prompts.py v2
  운영은 저장소 글(graph/agent_graph.AGENT_PROMPT_VERSIONS)을 씀 — LangSmith는 버전 기록 · 비교용"""
import hashlib
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langsmith import Client  # noqa: E402
from graph.agent_graph import AGENT_PROMPT_VERSIONS, AGENT_PROMPT_NOTES  # noqa: E402
from graph.agent_tools import AGENT_TOOLS  # noqa: E402

v = sys.argv[1] if len(sys.argv) > 1 else "v3"
tools_txt = "\n\n".join(f"[도구 {t.name}]\n{t.description}" for t in AGENT_TOOLS)
text = AGENT_PROMPT_VERSIONS[v] + ("\n\n=== 도구 설명 (기록용) ===\n" + tools_txt if v != "v1" else "")
p = ChatPromptTemplate.from_messages([("system", text.replace("{", "{{").replace("}", "}}"))])
sha = hashlib.sha1(text.encode()).hexdigest()[:8]
try:
    url = Client().push_prompt("olyoung-agent-system", object=p, description="올리브영 선크림 챗봇 · 에이전트 시스템 프롬프트 + 도구 설명 (11-30)",
                               commit_description=f"{v}: {AGENT_PROMPT_NOTES.get(v, '')}", is_public=False, commit_tags=[v])
    out = {"url": url.split("?")[0], "local_sha": sha, "tag": v}
except Exception as e:
    out = {"error": str(e)[:300], "local_sha": sha}
json.dump(out, open(f"eval/stage_logs/agent_prompts_push_{v}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
