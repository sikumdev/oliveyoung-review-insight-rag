"""
data/switch_labels_v2.py
기준 7개 · 새 라벨(review_aspects_v2)로 전환 (2026-11-28, 사용자 승인: 복사본을 남기는 조건)

  1) 되돌릴 수 있게 복사본 (이미 있으면 그대로 — 처음 전환 전 값이 남게)
       reviews_labels_v1 : reviews의 예전 기준 8개 라벨 컬럼 (id + 8개)
       product_stats_v1  : 예전 product_stats 전체 (8개 기준)
  2) reviews 라벨 컬럼 = 새 라벨 (기준 7개). 새 기준 컬럼(spreadability · non_oily)을 더함
       판별하지 않았거나 none이면 'none'
       내려간 기준(non_sticky · longevity · no_eye_irritation) 컬럼은 손대지 않음 (앱에서 쓰지 않음, 예전 값)
  3) product_stats = 기준 7개로 새로 만듦. reviews 라벨 컬럼에서 다시 셈:
       언급 = positive + negative, 긍정률 = positive ÷ 언급 (소수 넷째 자리), 언급 3건 미만이면 긍정률 없음
       (data/analyze_aspects.build_product_stats와 같은 규칙). 손으로 넣는 값 없음. total_reviews는 예전 값 그대로
  기본 가중치(skin_type_weights)는 추천을 뺀 뒤 쓰지 않으므로 건드리지 않음

    python data/switch_labels_v2.py           # 전환
    python data/switch_labels_v2.py --revert  # 되돌리기: product_stats = product_stats_v1, reviews 라벨 = reviews_labels_v1
"""
import sys

sys.path.insert(0, ".")
from rag.retriever import get_conn  # noqa: E402

OLD_COLS = ["fresh", "non_sticky", "moisture", "mild", "no_whitecast", "no_pilling", "longevity", "no_eye_irritation"]
# 기준 7개: review_aspects_v2의 aspect → reviews · product_stats 컬럼
NEW = {"보습": "moisture", "발림성": "spreadability", "자극없음": "mild", "산뜻함": "fresh",
       "백탁없음": "no_whitecast", "밀림없음": "no_pilling", "번들거림없음": "non_oily"}


def exists(cur, name):
    cur.execute("SELECT to_regclass(%s)", (name,))
    return cur.fetchone()[0] is not None


def switch():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if not exists(cur, "reviews_labels_v1"):
                cur.execute(f"CREATE TABLE reviews_labels_v1 AS SELECT id, {', '.join(OLD_COLS)} FROM reviews")
            if not exists(cur, "product_stats_v1"):
                cur.execute("CREATE TABLE product_stats_v1 AS SELECT * FROM product_stats")
            for col in ("spreadability", "non_oily"):
                cur.execute(f"ALTER TABLE reviews ADD COLUMN IF NOT EXISTS {col} VARCHAR(10)")
            for key, col in NEW.items():
                cur.execute(f"UPDATE reviews SET {col} = 'none'")
                cur.execute(f"""UPDATE reviews r SET {col} = v.sentiment FROM review_aspects_v2 v
                                WHERE v.review_id = r.id::text AND v.aspect = %s AND v.sentiment IN ('positive', 'negative')""",
                            (key,))
            cur.execute("SELECT goods_no, total_reviews FROM product_stats_v1")
            totals = dict(cur.fetchall())
            cur.execute("DROP TABLE product_stats")
            cols = ", ".join(f"{c}_pos REAL, {c}_mention INTEGER" for c in NEW.values())
            cur.execute(f"CREATE TABLE product_stats (goods_no VARCHAR(20) PRIMARY KEY, total_reviews INTEGER, {cols}, "
                        "updated_at TIMESTAMP DEFAULT NOW())")
            sel = ", ".join(
                f"count(*) FILTER (WHERE {c} IN ('positive','negative')) AS {c}_m, count(*) FILTER (WHERE {c} = 'positive') AS {c}_p"
                for c in NEW.values())
            cur.execute(f"SELECT goods_no, {sel} FROM reviews GROUP BY goods_no")
            names = [d[0] for d in cur.description]
            for row in cur.fetchall():
                r = dict(zip(names, row))
                vals = [r["goods_no"], totals.get(r["goods_no"])]
                for c in NEW.values():
                    m, p = r[f"{c}_m"], r[f"{c}_p"]
                    vals += [round(p / m, 4) if m >= 3 else None, m]
                ph = ", ".join(["%s"] * len(vals))
                colnames = "goods_no, total_reviews, " + ", ".join(f"{c}_pos, {c}_mention" for c in NEW.values())
                cur.execute(f"INSERT INTO product_stats ({colnames}) VALUES ({ph})", vals)
        conn.commit()
    finally:
        conn.close()


def revert():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE reviews r SET " + ", ".join(f"{c} = b.{c}" for c in OLD_COLS)
                        + " FROM reviews_labels_v1 b WHERE b.id = r.id")
            cur.execute("DROP TABLE product_stats")
            cur.execute("CREATE TABLE product_stats AS SELECT * FROM product_stats_v1")
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    revert() if "--revert" in sys.argv else switch()
    print("done")
