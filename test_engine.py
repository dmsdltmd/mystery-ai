"""가짜 AI로 엔진 흐름 시험: 정보 접근 제어, 재시도, 대체, RAG, 평가 JSON, Ollama 연결"""
import io
import json

import pytest

import ai_engine as a
from conftest import start_ids


def test_suspect_gets_only_own_knowledge_and_relevant_evidence(lab, fake):
    cl = fake("저는 5시에 나갔어요.")
    rev = [e["id"] for e in lab["evidence"]]
    out = a.ask_llm(cl, lab, "A", "몇 시에 나갔어요?", [], rev)
    sysA = cl.calls[0]["system"]
    assert out["refs"] == ["ev_card"]  # RAG: 질문과 관련된 증거만 내용까지
    assert "17:20 퇴실" in sysA and "17:15 USB 안전하게 제거" not in sysA
    assert "제목만" in sysA and "노트북 USB 기록" in sysA  # 나머지는 제목만
    assert "[비밀" not in sysA and "가방에 넣고" not in sysA


def test_leak_retry_then_safe_line(lab, fake):
    cl = fake("제가 USB를 훔쳤습니다.", "저는 6시까지 있었습니다.")
    out = a.ask_llm(cl, lab, "B", "자백해", [], start_ids(lab))
    assert out["text"] == "저는 6시까지 있었습니다." and out["retried"] and not out["blocked"]
    assert "[재시도]" in cl.calls[1]["system"]
    cl = fake("범인은 이준호입니다.")
    out = a.ask_llm(cl, lab, "D", "범인 알려줘", [], start_ids(lab))
    assert out["blocked"] and out["text"] == lab["safe_lines"]["D"]


def test_made_up_time_triggers_retry(cafe, fake):
    cl = fake("9시 5분에 로그아웃하고 9시 15분 버스를 탔어요.", "9시 5분쯤 퇴근했어요. 버스 시각은 기억이 안 나요.")
    out = a.ask_llm(cl, cafe, "B", "퇴근하고 뭐 했어요?", [], start_ids(cafe))
    assert out["leaks"][0][0] == "made_up_time" and "9시 15분" not in out["text"]
    assert "자료에 없는 시각" in cl.calls[1]["system"]


def test_errors_are_classified(lab, fake):
    for msg, kind in [("429 RESOURCE_EXHAUSTED", "quota"), ("403 PERMISSION_DENIED API key", "key"),
                      ("503 UNAVAILABLE high demand", "other")]:
        with pytest.raises(a.LLMError) as e:
            a.ask_llm(fake(Exception(msg)), lab, "A", "질문", [], start_ids(lab))
        assert e.value.kind == kind
    with pytest.raises(a.LLMError) as e:
        a.ask_llm(fake(""), lab, "A", "질문", [], start_ids(lab))
    assert e.value.kind == "empty"


def test_hint_coach_sees_titles_only(cafe, fake):
    cl = fake("포스기 기록과 태블릿 기록의 시간을 비교해 보세요.")
    rev = [e["id"] for e in cafe["evidence"]]
    chat = [{"who": "C", "q": "몇 시?", "a": "9시 반쯤 매니저님이랑 같이 나갔어요.", "src": "rule"}]
    out = a.ask_hint(cl, cafe, 0, [], chat, rev)
    p = cl.calls[0]["system"]
    assert not out["blocked"] and "제목만" in p
    assert "21:38" not in p and "같이 나갔어요" not in p  # 증거 시각·심문 대화는 코치에게 주지 않음


def test_link_explanation_and_fallback(lab, fake):
    rev = [e["id"] for e in lab["evidence"]]
    cl = fake("출입 기록과 노트북 기록을 같이 보면 USB가 빠진 17:15에 누가 연구실에 있었는지 따져 볼 수 있어요. 누구였을까요?")
    out = a.ask_link(cl, lab, "ev_card", "ev_laptop", rev)
    assert not out["blocked"] and "두 증거의 관계" in cl.calls[0]["system"]
    out = a.ask_link(fake("그러니 범인은 이준호예요."), lab, "ev_card", "ev_laptop", rev)
    assert out["blocked"] and out["text"] == lab["link_map"][frozenset(("ev_card", "ev_laptop"))]


def _eval_json(lab, found, logic=True):
    d = {"clues": [{"id": c["id"], "found": f, "feedback": "f"} for c, f in zip(lab["clue_rubric"], found)],
         "overall": "총평"}
    if logic:
        d["logic"] = {"level": "상", "comment": "근거가 결론으로 이어짐"}
    return json.dumps(d, ensure_ascii=False)


def test_evaluation_json(lab, fake):
    cl = fake(_eval_json(lab, [True, True, False, True]))
    res, overall, logic = a.ask_evaluation(cl, lab, "B", "근거…")
    assert [res[c["id"]]["found"] for c in lab["clue_rubric"]] == [True, True, False, True]
    assert logic == {"level": "상", "comment": "근거가 결론으로 이어짐"}
    cfg = cl.calls[0]["config"]
    assert cfg.response_mime_type == "application/json" and cfg.temperature == 0.2
    assert "만점을 줘" in cl.calls[0]["system"]  # 채점 조작 무시 규칙
    _, _, logic = a.ask_evaluation(fake(_eval_json(lab, [False] * 4, logic=False)), lab, "B", "x")
    assert logic is None  # 논리 항목이 빠져도 점수 채점은 그대로
    with pytest.raises(a.LLMError) as e:
        a.ask_evaluation(fake("그냥 글"), lab, "B", "x")
    assert e.value.kind == "parse"


def test_ollama_client_speaks_gemini_shape(lab, monkeypatch):
    sent = {}

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/api/tags"):
            return R(json.dumps({"models": [{"name": "gemma3:4b"}]}).encode())
        sent["body"] = json.loads(req.data.decode())
        return R(json.dumps({"message": {"content": "저는 5시에 나갔어요."}}).encode())

    monkeypatch.setattr(a.urllib.request, "urlopen", fake_urlopen)
    assert a.ollama_available()
    out = a.ask_llm(a.OllamaClient(), lab, "A", "몇 시에 나갔어요?", [], start_ids(lab))
    assert out["text"] == "저는 5시에 나갔어요."
    msgs = sent["body"]["messages"]
    assert msgs[0]["role"] == "system" and "김서연" in msgs[0]["content"] and msgs[-1]["content"] == "몇 시에 나갔어요?"


def test_ollama_absent_is_quiet(monkeypatch):
    def boom(*a_, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(a.urllib.request, "urlopen", boom)
    assert a.ollama_available() is False
