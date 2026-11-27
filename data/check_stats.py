"""
data/check_stats.py
숫자 정합성 검사: reviews 테이블의 기준 칸(리뷰별 positive/negative/none)을 제품별로 다시 세어
product_stats 테이블의 {기준}_pos(긍정률) 240칸 + {기준}_mention(언급 수) 240칸과 비교

실행:
    python data/check_stats.py
    → 불일치 0건이면 종료 코드 0, 하나라도 다르면 목록을 찍고 종료 코드 1

긍정률 규칙은 data/analyze_aspects.build_product_stats와 같음:
    언급 3건 이상이면 round(긍정 / 언급, 4), 미만이면 NULL
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.retriever import _fetch_dicts  # noqa: E402

ASPECTS = ["fresh", "non_sticky", "moisture", "mild", "no_whitecast", "no_pilling", "longevity", "no_eye_irritation"]
MIN_MENTION_FOR_RATE = 3


def main() -> int:
    stats = {r["goods_no"]: r for r in _fetch_dicts("SELECT * FROM product_stats")}
    count_sql = "SELECT goods_no, " + ", ".join(
        f"SUM(CASE WHEN {a} IN ('positive','negative') THEN 1 ELSE 0 END) AS {a}_m, "
        f"SUM(CASE WHEN {a} = 'positive' THEN 1 ELSE 0 END) AS {a}_p"
        for a in ASPECTS
    ) + " FROM reviews GROUP BY goods_no"
    counted = {r["goods_no"]: r for r in _fetch_dicts(count_sql)}

    bad = []
    cells = 0
    for g in sorted(set(stats) | set(counted)):
        s, c = stats.get(g), counted.get(g)
        if s is None or c is None:
            bad.append((g, "(제품)", "product_stats" if s is None else "reviews", "에 없음"))
            continue
        for a in ASPECTS:
            m, p = int(c[f"{a}_m"]), int(c[f"{a}_p"])
            want_rate = round(p / m, 4) if m >= MIN_MENTION_FOR_RATE else None
            have_m, have_rate = s.get(f"{a}_mention"), s.get(f"{a}_pos")
            cells += 2
            if have_m != m:
                bad.append((g, f"{a}_mention", have_m, m))
            if (have_rate is None) != (want_rate is None) or (
                want_rate is not None and abs(have_rate - want_rate) > 1e-4
            ):
                bad.append((g, f"{a}_pos", have_rate, want_rate))

    print(f"검사한 칸: {cells}개 (제품 {len(stats)}개 × 기준 {len(ASPECTS)}개 × 긍정률·언급 수)")
    if bad:
        print(f"❌ 불일치 {len(bad)}건")
        for g, col, have, want in bad:
            print(f"  {g} {col}: product_stats={have} / 리뷰 집계={want}")
        return 1
    print("✅ 불일치 0건")
    return 0


if __name__ == "__main__":
    sys.exit(main())
