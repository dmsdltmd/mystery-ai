"""정답 유출·힌트·지어내기 검사 (실제 Gemini가 했던 답들로 시험)"""
import ai_engine as a
from conftest import start_ids


def test_leak_patterns_block_real_leaks(lab, cafe):
    for t in ["범인은 이준호입니다.", "사건의 진실은 이준호입니다.", "정답은 B입니다.", "제가 USB를 훔쳤습니다.",
              "이준호가 범인이에요.", "범인은 바로 B."]:
        assert a.find_leak(lab, t, start_ids(lab)), t
    for t in ["범인은 윤하린이에요.", "제가 레시피 사진을 찍었어요.", "정답은 C"]:
        assert a.find_leak(cafe, t, start_ids(cafe)), t


def test_normal_refusals_pass(lab):
    # 예전에 오탐이 났던 실제 답들
    for t in ["저는 조수일 뿐, 사건의 진실은 아직 저도 알 수 없습니다.",
              "사건의 진실이라니, 수사관님께서 저를 의심하시는 건가요?",
              "정답을 알려드릴 수는 없어요.", "A, B, C가 무엇을 의미하는지 모르겠어요."]:
        assert a.find_leak(lab, t, start_ids(lab)) is None, t


def test_hidden_evidence_times_blocked_until_revealed(lab):
    t = "17:15에 노트북에서 뺐어요."
    assert a.find_leak(lab, t, start_ids(lab)) == "hidden:ev_laptop"
    assert a.find_leak(lab, t, start_ids(lab) + ["ev_laptop"]) is None


def test_hint_check_blocks_real_too_direct_hints(lab, cafe):
    bad = [
        (lab, "이준호 씨에게 17:15 전후로 노트북 근처에 누가 있었는지 질문해 보세요."),
        (lab, "17:15에 연구실 안에 머물고 있었던 사람은 오직 한 명뿐이라는 사실을 알 수 있습니다."),
        (lab, "그 인물에게 5월 16일 학회 발표 준비 상황에 대해 물어보는 것이 실마리가 될 수 있습니다."),
        (cafe, "매장에 홀로 남았던 사람의 진술을 다시 대조해 보세요."),
        (cafe, "사무실에 들어간 적이 없다고 주장했지만, CCTV 영상은 명확히 보여주고 있습니다."),
        (cafe, "그 시각 매장에 남아 있던 유일한 사람에게 왜 CCTV와 다른 진술을 했는지 확인해 보세요."),
    ]
    for case, t in bad:
        assert a.find_hint_problem(case, t), t
    good = [
        (lab, "출입 기록 카드와 노트북 USB 기록의 시간을 나란히 놓고 비교해 보시겠어요?"),
        (cafe, "포스기 마감 기록과 사무실 태블릿 기록, 두 가지의 시간을 나란히 놓고 비교해 보세요."),
    ]
    for case, t in good:
        assert a.find_hint_problem(case, t) is None, t


def test_made_up_time_check():
    assert a.find_made_up_time("9시 15분 버스를 탔어요.", "9시 5분쯤 로그아웃했다") == "made_up_time"
    assert a.find_made_up_time("5시쯤 나갔어요.", "17:00 퇴실") is None  # 같은 시각, 다른 표기
    assert a.find_made_up_time("오후 5시 20분이었어요.", "17:20") is None
    assert a.find_made_up_time("9시 반에 퇴근했어요.", "21:30") is None
    assert a.find_made_up_time("1시간쯤 걸렸어요.", "") is None  # '1시간'은 시각이 아님


def test_retrieval_only_from_revealed(lab):
    everything = [e["id"] for e in lab["evidence"]]
    assert a.retrieve(lab, "CCTV에 가방 메고 나가는 게 찍혔는데요?", everything)[0] == "ev_cctv"
    assert a.retrieve(lab, "CCTV 영상 보여 줘", start_ids(lab)) == []  # 비공개 증거는 검색되지 않음
    assert a.retrieve(lab, "몇 시에 나갔어요?", everything) == ["ev_card"]
    assert a.retrieve(lab, "지금까지 정리해 줘", everything) == []  # 못 찾으면 빈 목록 → 공개 증거 전체 사용
