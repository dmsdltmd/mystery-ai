"""pytest 공통 준비물. API 키 없이 '가짜 AI'로 시험해요.  실행: python -m pytest"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import case_data  # noqa: E402


@pytest.fixture
def lab():
    return case_data.load_case("lab_usb")


@pytest.fixture
def cafe():
    return case_data.load_case("cafe_recipe")


class _Resp:
    def __init__(self, text):
        self.text = text


class FakeClient:
    """Gemini 클라이언트 흉내. replies: 차례대로 돌려줄 답(문자열 또는 예외). 받은 프롬프트는 calls에 남는다."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"system": config.system_instruction, "contents": contents, "config": config})
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return _Resp(r)


@pytest.fixture
def fake():
    return FakeClient


def start_ids(case):
    return [e["id"] for e in case["evidence"] if e["start"]]
