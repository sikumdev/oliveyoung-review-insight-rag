"""
graph/fmt.py
긍정률 표시를 한 함수로 (11-28) — 화면 카드와 본문 마크다운이 다르게 반올림하던 문제
  (코스알엑스 보습: 카드 Math.round 98% · 본문 int() 97%)
  → 서버가 pct()로 정수 %를 만들어 데이터에도 넣고(metric["pct"]), 화면은 그 값을 그대로 씀
"""
from decimal import Decimal, ROUND_HALF_UP


def pct(p) -> int | None:
    """0~1 비율 → 정수 % (사사오입: 0.975 → 98)"""
    if p is None:
        return None
    return int(Decimal(str(p * 100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
