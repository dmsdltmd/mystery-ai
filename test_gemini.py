import tomllib
from pathlib import Path

from google import genai

# 1) .streamlit/secrets.toml 에서 키 읽기
secrets_path = Path(__file__).parent / ".streamlit" / "secrets.toml"
if not secrets_path.exists():
    raise SystemExit(f"secrets.toml 파일이 없어요: {secrets_path}")
key = tomllib.loads(secrets_path.read_text(encoding="utf-8")).get("GEMINI_API_KEY", "")
if not key or "여기에" in key:
    raise SystemExit("secrets.toml 안의 GEMINI_API_KEY 에 키를 붙여 넣어 주세요.")

client = genai.Client(api_key=key)


def short(e):
    return f"{type(e).__name__}: {str(e)[:700]}"


# 2) 내 키로 쓸 수 있는 flash 계열 모델 목록 가져오기
try:
    names = []
    for m in client.models.list():
        name = m.name.replace("models/", "")
        actions = getattr(m, "supported_actions", None) or []
        if "flash" in name and "generateContent" in actions:
            names.append(name)
except Exception as e:
    raise SystemExit("모델 목록을 못 가져왔어요.\n" + short(e))

print("쓸 수 있는 flash 모델:")
for n in names:
    print(" -", n)

# 이미지·음성 같은 특수 모델은 빼고, 한도가 넉넉한 lite 모델부터 시험
bad = ("image", "tts", "live", "audio", "exp", "thinking", "embedding", "robotics", "computer")
candidates = [n for n in names if not any(b in n for b in bad)]
candidates.sort(key=lambda n: (0 if "lite" in n else 1, n))
candidates = candidates[:8]

# 3) 차례로 한 번씩 물어보고, 되는 모델을 찾기
worked = None
for model in candidates:
    print(f"\n[{model}] 시도 중...")
    try:
        resp = client.models.generate_content(model=model, contents="한 문장으로 인사해 줘.")
        print("  AI 답변:", resp.text)
        worked = model
        break
    except Exception as e:
        msg = str(e)
        if "limit: 0" in msg:
            print("  -> 이 모델은 무료 한도가 0이에요 (무료로 못 써요)")
        else:
            print("  -> 실패:", short(e)[:500])

print()
if worked:
    print("성공! 무료로 되는 모델:", worked)
    print("이 모델 이름을 알려 주세요.")
else:
    print("시도한 모델이 모두 실패했어요. 위 내용을 그대로 알려 주세요 (키는 알려 주지 마세요).")
