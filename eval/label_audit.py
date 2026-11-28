"""
eval/label_audit.py
긍정 라벨 점검 (11-28, 고치지 않고 재기만 함)
기준마다 긍정 라벨 리뷰를 무작위로 뽑아(지속력 50 · 나머지 20, seed 고정) 라벨 뜻대로인지 분류
  맞음      : 그 기준의 뜻(needs_lexicon 설명)을 좋게 말함
  다른 뜻   : 기준 단어는 나오지만 다른 뜻 (지속력: 용량을 오래 씀 · 촉촉함/보습이 유지됨 등)
  언급 없음 : 그 기준을 말하지 않음
분류는 LLM 없이 코딩 세션이 표본을 전부 읽어서 함. 결과는 stage_logs/label_audit.md에 남김
"""
import json, random, sys
sys.path.insert(0, ".")
from rag.retriever import get_conn
from graph.needs_lexicon import NEEDS

N = {"지속력": 50}
out = {}
conn = get_conn()
cur = conn.cursor()
for n in NEEDS:
    k = N.get(n.key, 20)
    cur.execute(f"SELECT id, content FROM reviews WHERE {n.stat} = 'positive' ORDER BY id")
    rows = cur.fetchall()
    random.Random(1128).shuffle(rows)
    out[n.key] = {"total_positive": len(rows), "desc": n.description,
                  "sample": [{"id": r[0], "text": " ".join(r[1].split())} for r in rows[:k]]}
conn.close()
json.dump(out, open("eval/stage_logs/label_audit_sample.json", "w"), ensure_ascii=False, indent=1)
print({k: (v["total_positive"], len(v["sample"])) for k, v in out.items()})
