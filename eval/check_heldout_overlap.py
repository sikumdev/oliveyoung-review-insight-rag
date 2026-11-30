"""eval/check_heldout_overlap.py — 새 held-out 문항 검사 (돈 0)
  - 제품 이름을 뺀 질문(공백 · 문장부호 무시)이 이전 시험(eval/*.json · eval/*.py 전체 글) · 프롬프트 · 사전 · 에이전트 코드(graph/*.py)와 6글자 겹침이 있는지
  - 금지어(이전 held-out 실패 낱말 · 기준 이름 · 사전 대표 말)가 있는지
    python eval/check_heldout_overlap.py <cases.json> [--exclude 파일]   (검사 대상 파일 자신은 빼고 비교)"""
import glob
import json
import sys

sys.path.insert(0, ".")
from graph.needs import compact, code_product_names  # noqa: E402

N = 6
BANNED = ["땅겨", "당겨", "개기름", "빨개", "얹히", "뭉개", "뒤집어", "때처럼", "말랑", "조이는", "꽉차", "바싹", "말라", "빡빡", "끌려",
          "미끄러지듯", "덩어리", "무난", "화끈", "달아올", "오돌토돌", "돋아", "컨디션", "달라붙", "깃털", "랩씌운", "숨막", "손끝", "분칠",
          "피부색그대로", "투명하게녹", "톡톡", "깔끔하게먹", "지우개가루", "매끈하게겹", "갈라져", "반들", "매트", "번쩍", "광나게", "피지",
          "냄새거슬", "풀냄새", "은은", "물놀이", "땀흘려", "안녹아", "늦게까지", "눈물", "시큰", "화사", "혈색", "금방스며", "겉돌", "쏙흡수",
          "보습", "발림성", "순함", "자극", "산뜻", "백탁", "밀림", "화장궁합", "번들", "지속력", "흡수", "톤업", "눈시림",
          "촉촉", "수분감", "잘발리", "부드럽게", "순한", "따갑", "트러블", "여드름", "끈적", "보송", "가벼운", "답답", "하얗게", "허옇게",
          "화잘먹", "뭉치", "들뜨", "끼임", "유분", "기름지"]


def strip_names(q: str) -> str:
    c = compact(q)
    for n in sorted(code_product_names(q), key=len, reverse=True):
        c = c.replace(compact(n), "")
    return c


def main():
    path = sys.argv[1]
    cases = json.load(open(path))["cases"]
    corpus = ""
    for f in sorted(glob.glob("eval/*.json") + glob.glob("eval/*.py") + glob.glob("graph/*.py") + glob.glob("rag/*.py")):
        if f.endswith(path.split("/")[-1]) or f.endswith("check_heldout_overlap.py") or f.endswith("gen_phrasing_v3.py"):
            continue
        corpus += compact(open(f, encoding="utf-8").read()) + "|"
    grams = {corpus[i:i + N] for i in range(len(corpus) - N + 1)}
    bad = []
    for c in cases:
        s = strip_names(c["q"])
        hits = sorted({s[i:i + N] for i in range(len(s) - N + 1)} & grams)
        ban = [b for b in BANNED if b in s]
        if hits or ban:
            bad.append({"id": c["id"], "q": c["q"], "6글자겹침": hits, "금지어": ban})
    # 문항끼리 6글자 겹침
    inner = []
    for i, a in enumerate(cases):
        sa = strip_names(a["q"])
        ga = {sa[k:k + N] for k in range(len(sa) - N + 1)}
        for b in cases[i + 1:]:
            sb = strip_names(b["q"])
            x = ga & {sb[k:k + N] for k in range(len(sb) - N + 1)}
            if x:
                inner.append((a["id"], b["id"], sorted(x)))
    print(json.dumps({"문항 수": len(cases), "걸린 문항": bad, "문항끼리 겹침": inner}, ensure_ascii=False, indent=1))
    return 0 if not bad and not inner else 1


if __name__ == "__main__":
    sys.exit(main())
