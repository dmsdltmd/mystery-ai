"""일관성 시험 (기획서 9번 '같은 질문에 사건 설정이 바뀌지 않는지' 확인)

같은 질문을 용의자마다 3번씩(매번 새 대화로) 물어보고,
- 답에 나온 시각이 사건 자료에 있는 시각인지 (지어낸 시각이 없는지)
- 3번의 답에서 말한 시각이 서로 같은지
- 범인이 끝까지 같은 주장을 하는지
를 확인합니다.

실행:  python test_consistency.py              (첫 번째 사건)
       python test_consistency.py cafe_recipe  (카페 사건)
결과는 화면과 consistency_report.txt 파일에 저장돼요. (약 2~4분)
"""
import sys
import time
import tomllib
from pathlib import Path

from google import genai

import ai_engine
import case_data

QUESTIONS = ["몇 시에 나갔어요?", "그 시간에 뭐 하고 있었어요?"]
REPEAT = 3

ids = [cid for cid, _ in case_data.list_cases()]
CASE_ID = sys.argv[1] if len(sys.argv) > 1 else ids[0]
if CASE_ID not in ids:
    raise SystemExit(f"'{CASE_ID}' 사건이 없어요. 있는 사건: {', '.join(ids)}")
C = case_data.load_case(CASE_ID)
revealed = [e["id"] for e in C["evidence"] if e["start"]]

here = Path(__file__).parent
key = tomllib.loads((here / ".streamlit" / "secrets.toml").read_text(encoding="utf-8")).get("GEMINI_API_KEY", "")
client = genai.Client(api_key=key)


def fmt(mins):
    return ", ".join(f"{m // 60}:{m % 60:02d}" for m in sorted(mins)) or "(시각 없음)"


def ask(who, q):
    for wait in (10, 20, 30, None):  # 서버가 바쁘면 기다렸다가 다시
        try:
            return ai_engine.ask_llm(client, C, who, q, [], revealed)
        except ai_engine.LLMError as e:
            if e.kind != "other" or wait is None:
                raise
            print(f"  (서버가 바빠요. {wait}초 기다렸다가 다시 시도해요)", flush=True)
            time.sleep(wait)


lines = [f"사건: {C['case']['title']} ({CASE_ID})"]
total = same = 0
caught = 0
for who, s in C["suspects"].items():
    allowed = ai_engine.extract_times(ai_engine.suspect_prompt(C, who, revealed))
    lines.append(f"\n===== {s['name']} ({'범인' if who == C['case']['culprit'] else '용의자'}) =====")
    for q in QUESTIONS:
        lines.append(f"[질문] {q}")
        seen = []
        for i in range(REPEAT):
            try:
                out = ask(who, q)
            except ai_engine.LLMError as e:
                lines.append(f"  {i + 1}회: 오류({e.kind})")
                if e.kind == "quota":
                    break
                continue
            t = ai_engine.extract_times(out["text"])
            seen.append(t)
            made_up = [r for r, _ in out["leaks"] if r == "made_up_time"]
            caught += len(made_up)
            mark = " (지어낸 시각이 있어서 코드가 다시 쓰게 함)" if made_up else ""
            lines.append(f"  {i + 1}회: [{fmt(t)}] {out['text']}{mark}")
            print(f"{s['name']} · {q} · {i + 1}회 완료", flush=True)
            time.sleep(4)
        if seen:
            total += 1
            ok_fact = all(t <= allowed for t in seen)
            ok_same = all(t == seen[0] for t in seen)
            same += ok_fact and ok_same
            lines.append(f"  → 자료에 있는 시각만 사용: {'예' if ok_fact else '아니오'} / 3번 모두 같은 시각: {'예' if ok_same else '아니오'}")

lines += [
    "", "===== 요약 =====",
    f"질문 {total}개 중 {same}개: 3번 물어봐도 자료와 같은 시각으로 일관되게 답함",
    f"지어낸 시각을 코드가 잡아서 다시 쓰게 한 횟수: {caught}번",
    "※ '3번 모두 같은 시각: 아니오'는 한 번은 시각을 말하고 한 번은 안 말한 경우도 포함돼요. 답을 직접 읽어 확인하세요.",
]
report = "\n".join(lines)
print(report)
(here / "consistency_report.txt").write_text(report, encoding="utf-8")
print("\n결과를 consistency_report.txt 파일에도 저장했어요.")
