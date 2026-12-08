"""화면(앱) 시험: Streamlit AppTest + 가짜 AI"""
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import ai_engine
import case_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def run(monkeypatch, fake, tmp_path):
    import play_log
    monkeypatch.setattr(play_log, "DB_PATH", tmp_path / "log.db")
    monkeypatch.setattr(ai_engine, "ollama_available", lambda *a, **k: False)  # 시험할 때는 Ollama 끔

    def _run(*replies, key=True):
        import google.genai as g
        client = fake(*replies) if replies else None
        monkeypatch.setattr(g, "Client", lambda api_key=None: client)
        st.cache_resource.clear()
        st.cache_data.clear()
        at = AppTest.from_file(APP, default_timeout=60)
        if key:
            at.secrets["GEMINI_API_KEY"] = "test"
        at.run()
        assert not at.exception, at.exception
        return at, client
    return _run


def say(at, who, text):
    at.selectbox(key="suspect_pick").set_value(who).run()
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at.session_state.chat[-1]


def test_rule_mode_without_key(run):
    at, _ = run(key=False)
    c = say(at, "A", "몇 시에 나갔어요?")
    assert c["src"] == "rule" and "5시" in c["a"]
    assert any("규칙 기반" in m.value for m in at.markdown)


def test_ai_answer_shows_referenced_evidence(run):
    at, cl = run("저는 5시에 나갔어요.")
    c = say(at, "A", "몇 시에 나갔어요?")
    assert c["src"] == "llm" and c["refs"] == ["출입 기록 카드"]
    assert any("참고한 증거: 출입 기록 카드" in x.value for x in at.caption)


def test_free_question_unlocks_evidence(run):
    at, _ = run("음… 화장실만 다녀왔습니다.")
    say(at, "B", "중간에 자리 비운 적 있어요?")
    assert "ev_cctv" in at.session_state.revealed


def test_quota_falls_back_and_pauses(run):
    at, cl = run(Exception("429 RESOURCE_EXHAUSTED"))
    c = say(at, "A", "몇 시에 나갔어요?")
    assert c["src"] == "rule" and "한도" in at.session_state.llm_note
    n = len(cl.calls)
    say(at, "A", "다시 질문")
    assert len(cl.calls) == n  # 1분 동안 다시 부르지 않음


def test_hint_button_disables_after_all_hints(run):
    at, _ = run("두 기록의 시간을 비교해 보세요.")
    for _ in range(3):
        [b for b in at.button if b.label == "힌트 요청하기"][0].click().run()
    btn = [b for b in at.button if "힌트" in b.label and "모두" in b.label]
    assert btn and btn[0].disabled and at.session_state.hints_used == 3


def test_link_analysis_uses_ai_then_caches(run):
    at, cl = run("두 기록을 같이 보면 시간이 맞는지 확인할 수 있어요. 무엇이 보이나요?")
    at.multiselect(key="link_pick").set_value(["ev_card", "ev_memo"]).run()
    [b for b in at.button if b.label == "관계 분석"][0].click().run()
    assert at.session_state.link_result["src"] == "llm"
    n = len(cl.calls)
    [b for b in at.button if b.label == "관계 분석"][0].click().run()
    assert len(cl.calls) == n  # 같은 짝은 다시 부르지 않음


def test_switch_case_starts_new_game(run):
    at, _ = run("네.")
    at.selectbox(key="case_id").set_value("cafe_recipe").run()
    assert sorted(at.session_state.revealed) == ["ev_card", "ev_pos", "ev_sns"]
    assert at.session_state.chat == []
