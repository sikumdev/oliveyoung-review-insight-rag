"""eval/push_summary_prompts.py — 요약 글 프롬프트를 LangSmith에 올림 (돈 0). python eval/push_summary_prompts.py v2"""
import json
import sys

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv()
from langsmith import Client  # noqa: E402
from graph import summary_prompts as S  # noqa: E402

v = sys.argv[1] if len(sys.argv) > 1 else S.DEFAULT_TAG
out = {}
try:
    url = Client().push_prompt(S.NAME, object=S.local(v), description="올리브영 선크림 챗봇 · 제품 평가 요약 글 (11-30)",
                               commit_description=f"{v}: {S.VERSION_NOTES.get(v, '')}", is_public=False, commit_tags=[v])
    out = {"url": url.split("?")[0], "local_sha": S._sha(v), "tag": v}
except Exception as e:
    out = {"error": str(e)[:300], "local_sha": S._sha(v)}
json.dump(out, open(f"eval/stage_logs/summary_prompts_push_{v}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
