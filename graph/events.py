"""
graph/events.py
화면용 이벤트 (stream_mode="custom") — 워크플로 · 에이전트 공통 (11단계)

    {"type": "status", "id", "state": "start" | "done", "icon", "text"}   진행 상태 (코드 상수 + 실제 값, LLM이 쓰지 않음)
    {"type": "block", "id", "tool", "data", "markdown", "notices"}       완성된 답변 조각 (화면은 data로 카드를 그림)
    {"type": "final", "kind": "answer" | "ask" | "notool", "text", "suggest", "question", "choices"}

스트림 없이 invoke로 부르면 아무 일도 하지 않는다 (최종 메시지는 똑같음).
"""

import itertools

from langgraph.config import get_stream_writer

_ids = itertools.count(1)


def emit(event: dict) -> None:
    try:
        w = get_stream_writer()
    except Exception:
        return
    try:
        w(event)
    except Exception:
        pass


class step:
    """with step("📊", "30개 제품에 점수를 매기는 중…") as s: ...; s.done = "30개 제품 점수 계산 완료" """

    def __init__(self, icon: str, text: str, done: str = ""):
        self.icon, self.text, self.done, self.id = icon, text, done, f"s{next(_ids)}"

    def __enter__(self):
        emit({"type": "status", "id": self.id, "state": "start", "icon": self.icon, "text": self.text})
        return self

    def __exit__(self, *exc):
        emit({"type": "status", "id": self.id, "state": "done", "icon": self.icon,
              "text": self.done or self.text.replace("하는 중…", "완료").replace("중…", "완료")})
        return False


def start(icon: str, text: str) -> str:
    sid = f"s{next(_ids)}"
    emit({"type": "status", "id": sid, "state": "start", "icon": icon, "text": text})
    return sid


def done(sid: str, icon: str, text: str) -> None:
    emit({"type": "status", "id": sid, "state": "done", "icon": icon, "text": text})
