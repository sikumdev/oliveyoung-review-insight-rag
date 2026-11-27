"""
eval/stream_check.py
11단계 확인: langgraph dev 서버(화면과 같은 API)로 질문을 보내 스트림 이벤트를 기록
  - 상태 문구 순서 (start/done) · 첫 상태까지 · 첫 블록까지 · 전체 시간
  - 같은 질문의 stream 최종 답변 = invoke 답변 (구조 비교: 블록 제목 · 표 판정 · 안내 줄)
실행: langgraph dev 를 켠 뒤  python eval/stream_check.py
"""
import json
import re
import sys
import time

import requests

API = "http://localhost:2024"
SCEN = [
    ("한 가지", "oliveyoung_chatbot", ["지성인데 백탁 없는 선크림 추천해줘"]),
    ("이어서", "oliveyoung_agent", ["지성인데 백탁 없는 거 추천해주고, 그중 1위랑 라운드랩 자작나무 수분 선크림 비교해줘"]),
    ("동시에", "oliveyoung_agent", ["닥터지 그린 마일드 업 선이랑 구달 어성초 선크림 각각 어떤지 알려줘"]),
    ("되묻기", "oliveyoung_chatbot", ["달바 선크림 어때?", "퍼플 톤업"]),
    ("범위 밖", "oliveyoung_agent", ["선크림은 언제 발라야 해?"]),
]


def stream(assistant, thread, text, resume=False):
    body = {"assistant_id": assistant, "stream_mode": ["custom", "messages", "updates"]}
    body["command" if resume else "input"] = {"resume": text} if resume else {"messages": [{"role": "user", "content": text}]}
    t0 = time.time()
    ev = []
    with requests.post(f"{API}/threads/{thread}/runs/stream", json=body, stream=True, timeout=600) as r:
        event = None
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event:
                try:
                    data = json.loads(line[5:])
                except Exception:
                    continue
                ev.append((round(time.time() - t0, 2), event, data))
    return ev, round(time.time() - t0, 2)


def final_text(thread):
    st = requests.get(f"{API}/threads/{thread}/state").json()
    msgs = st["values"].get("messages", [])
    ai = [m for m in msgs if m.get("type") == "ai" and not m.get("tool_calls")]
    return (ai[-1]["content"] if ai else ""), bool(st.get("next"))


def sig(md):
    heads = re.findall(r"^#{2,3} .{0,30}", md, re.M)
    rows = [l.split("|")[1].strip() + ":" + l.split("|")[-2].strip() for l in md.split("\n") if l.startswith("| ") and "판정" not in l]
    notes = re.findall(r"^> ℹ️ .{0,25}", md, re.M)
    return heads, rows, notes


def invoke_answer(assistant, turns):
    sys.path.insert(0, ".")
    from eval.graph_runner import run_turns
    from langgraph.checkpoint.memory import MemorySaver
    if assistant == "oliveyoung_agent":
        from graph.agent_graph import build_agent_graph as b
    else:
        from graph.main_graph import build_graph as b
    return run_turns(b(MemorySaver()), turns)[-1]["answer"]


def main():
    out = []
    for name, assistant, turns in SCEN:
        thread = requests.post(f"{API}/threads", json={}).json()["thread_id"]
        rows = []
        for i, t in enumerate(turns):
            waiting = requests.get(f"{API}/threads/{thread}/state").json().get("next")
            ev, total = stream(assistant, thread, t, resume=bool(waiting))
            statuses = [(ts, d["state"], d["text"]) for ts, e, d in ev if e == "custom" and d.get("type") == "status"]
            blocks = [ts for ts, e, d in ev if e == "custom" and d.get("type") == "block"]
            finals = [d for ts, e, d in ev if e == "custom" and d.get("type") == "final"]
            interrupts = [d for ts, e, d in ev if e == "updates" and isinstance(d, dict) and d.get("__interrupt__")]
            partial = sum(1 for ts, e, d in ev if e.startswith("messages"))
            rows.append({"turn": t, "status": statuses, "first_status": statuses[0][0] if statuses else None,
                         "first_block": blocks[0] if blocks else None, "total": total,
                         "final_kind": finals[-1]["kind"] if finals else ("ask(interrupt)" if interrupts else None),
                         "message_events": partial})
        md, _ = final_text(thread)
        inv = invoke_answer(assistant, turns)
        same = sig(md) == sig(inv)
        out.append({"scenario": name, "assistant": assistant, "turns": rows, "stream_equals_invoke": same})
        print(f"\n## {name} ({assistant}) — stream 최종 답변 = invoke 답변(구조): {same}")
        for r in rows:
            print(f"  [{r['turn']}] 첫 상태 {r['first_status']}s · 첫 블록 {r['first_block']}s · 전체 {r['total']}s · 마무리 {r['final_kind']} · messages 이벤트 {r['message_events']}개")
            for ts, st, tx in r["status"]:
                print(f"     {ts:6.2f}s {st:5s} {tx}")
    json.dump(out, open("eval/stream_check.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
