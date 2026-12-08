"""사건 파일 검사: 모든 사건이 풀 수 있고, 앞뒤가 맞는지"""
import itertools
import re

import pytest

import ai_engine as a
import case_data
from conftest import start_ids

CASE_IDS = [cid for cid, _ in case_data.list_cases()]


@pytest.fixture(params=CASE_IDS)
def case(request):
    return case_data.load_case(request.param)


def test_hidden_fact_patterns_match_their_evidence(case):
    for ev_id, pats in case["hidden_facts"].items():
        assert any(re.search(p, case["ev_by_id"][ev_id]["detail"]) for p in pats), ev_id
        assert ev_id not in start_ids(case)


def test_scripted_texts_do_not_trip_leak_check(case):
    start = start_ids(case)
    texts = [case["ev_by_id"][e]["detail"] for e in start]
    for s in case["suspects"].values():
        texts += [s["statement"], s["profile"]] + [q["a"] for q in s["questions"]]
    for t in texts:
        assert a.find_leak(case, t, start) is None, t


def test_every_hidden_evidence_can_be_unlocked(case):
    start = start_ids(case)
    for e in case["evidence"]:
        if e["start"]:
            continue
        btn = [(k, q["q"]) for k, s in case["suspects"].items() for q in s["questions"] if e["id"] in q["reveals"]]
        assert btn, f"{e['id']}를 여는 질문 버튼이 없음"
        for k, q in btn:  # 같은 질문을 직접 입력해도 열려야 함
            assert e["id"] in a.triggered_evidence(case, k, q, start)


def test_rule_mode_answers_preset_questions(case):
    for k, s in case["suspects"].items():
        for q in s["questions"]:
            assert a.fallback_answer(case, k, q["q"]) == q["a"]


def test_case_is_solvable(case):
    """정답 해설에 단서 단어가 있고, 그 단어를 게임 안에서 실제로 찾을 수 있어야 한다."""
    pool = " ".join(e["detail"] for e in case["evidence"])
    for s in case["suspects"].values():
        pool += " ".join([s["statement"], s["profile"]] + [q["a"] for q in s["questions"]])
    for name, words in case["clue_keywords"].items():
        assert any(w in case["case"]["solution"] for w in words), name
        assert any(w in pool for w in words), name


def test_hint_direction_never_has_names_or_hidden_facts(case):
    start = start_ids(case)
    hidden = [e["id"] for e in case["evidence"] if not e["start"]]
    names = [s["name"] for s in case["suspects"].values()]
    for lv in range(len(case["hints"])):
        for r in range(len(hidden) + 1):
            for extra in itertools.combinations(hidden, r):
                rev = start + list(extra)
                d = a.hint_direction(case, lv, rev)
                assert not any(n in d for n in names), d
                assert a.find_leak(case, d, rev) is None, d


def test_only_culprit_prompt_has_secret(case):
    start = start_ids(case)
    cul = case["case"]["culprit"]
    for k in case["suspects"]:
        assert ("[비밀" in a.suspect_prompt(case, k, start)) == (k == cul)
    assert "[비밀" not in a.detective_prompt(case, [], start)
    assert "[비밀" not in a.hint_prompt(case, 0, [], [], start)


def test_hidden_evidence_never_in_prompts(case):
    start = start_ids(case)
    for e in case["evidence"]:
        if e["start"]:
            continue
        for k in case["suspects"]:
            assert e["detail"] not in a.suspect_prompt(case, k, start)
        assert e["detail"] not in a.detective_prompt(case, [], start)
        assert e["detail"] not in a.hint_prompt(case, 2, [], [], start)


def _hm(text, pat):
    h, m = re.search(pat, text).groups()
    return int(h) * 60 + int(m)


def test_lab_timeline():
    c = case_data.load_case("lab_usb")
    card, laptop, cctv = (c["ev_by_id"][i]["detail"] for i in ("ev_card", "ev_laptop", "ev_cctv"))
    out = {n: _hm(card, rf"{n}: (\d+):(\d+) 퇴실") for n in ("최민지", "김서연", "이준호")}
    removed = _hm(laptop, r"(\d+):(\d+) USB 안전하게 제거")
    assert [n for n, t in out.items() if t > removed] == ["이준호"]  # USB가 빠질 때 남은 사람은 한 명
    assert _hm(cctv, r"(\d+):(\d+) 이준호가 가방") == out["이준호"]
    assert "6시까지" in c["suspects"]["B"]["statement"]  # 범인의 거짓 진술


def test_cafe_timeline():
    c = case_data.load_case("cafe_recipe")
    pos, tab, cctv = (c["ev_by_id"][i]["detail"] for i in ("ev_pos", "ev_tablet", "ev_cctv"))
    out = {n: _hm(pos, rf"{n}: (\d+):(\d+)") for n in ("한도윤", "서지우", "윤하린")}
    photo = _hm(tab, r"(\d+):(\d+) 카메라")
    assert [n for n, t in out.items() if t > photo] == ["윤하린"]
    assert _hm(cctv, r"(\d+):(\d+) 윤하린이 사무실 쪽") < photo < _hm(cctv, r"(\d+):(\d+) 윤하린이 복도에서 나옴")
    assert "같이" in c["suspects"]["C"]["statement"] and "혼자" in cctv


def test_broken_case_file_gives_clear_message(tmp_path, monkeypatch):
    import json
    src = case_data.CASES_DIR / "lab_usb.json"
    bad = json.loads(src.read_text(encoding="utf-8"))
    bad["case"]["culprit"] = "Z"
    (tmp_path / "x.json").write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(case_data, "CASES_DIR", tmp_path)
    case_data.load_case.cache_clear()
    try:
        with pytest.raises(case_data.CaseError, match="용의자 목록에 없어요"):
            case_data.load_case("lab_usb")
    finally:
        case_data.load_case.cache_clear()
