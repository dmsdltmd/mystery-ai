import base64
import time
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Mystery AI: AI 탐정 사무소",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ASSETS = Path(__file__).parent / "assets"
PANEL_H = 600  # 위쪽 3개 칸의 높이(px)


def has(name):
    return (ASSETS / name).exists()


def path(name):
    return str(ASSETS / name)


def b64(name):
    return base64.b64encode((ASSETS / name).read_bytes()).decode()


def picture(item, default_icon):
    """사건 파일에 그림(img)이 있고 assets 폴더에 그 파일이 있으면 그림을, 없으면 아이콘(icon)을 보여 준다."""
    img = item.get("img")
    if img and has(img):
        st.image(path(img), width=52)
    else:
        icon = item.get("icon", default_icon)
        st.markdown(f"<div style='font-size:2rem;text-align:center'>{icon}</div>", unsafe_allow_html=True)


import ai_engine  # noqa: E402
import case_data  # noqa: E402
import play_log  # noqa: E402

# ============================================================
# 1. 사건 고르기 (cases 폴더의 .json 파일들)
# ============================================================
try:
    CASE_LIST = case_data.list_cases()
    CASE_TITLES = dict(CASE_LIST)
    if st.session_state.get("case_id") not in CASE_TITLES:
        st.session_state.case_id = CASE_LIST[0][0]
    C = case_data.load_case(st.session_state.case_id)  # 지금 하고 있는 사건 전체
except case_data.CaseError as e:
    st.error(f"사건 파일에 문제가 있어요.\n\n{e}")
    if "CASE_TITLES" in globals() and len(CASE_TITLES) > 1:  # 다른 사건으로 바꿀 수 있게
        st.selectbox("다른 사건 고르기", list(CASE_TITLES), format_func=lambda i: CASE_TITLES[i], key="case_id")
    st.stop()

# 아래 코드에서 쓰기 편하도록 이름을 붙여 둔다
CASE = C["case"]
SUSPECTS = C["suspects"]
EVIDENCE = C["evidence"]
EV_BY_ID = C["ev_by_id"]
LINKS = C["link_map"]
DEFAULT_LINK = C["default_link"]
HINTS = C["hints"]
CLUE_KEYWORDS = C["clue_keywords"]
CLUE_RUBRIC = C["clue_rubric"]
DETECTIVE_SAMPLES = C["detective_samples"]


def reset_game():
    """게임 상태를 지운다. (고른 사건은 그대로 둔다)"""
    for k in list(st.session_state.keys()):
        if k != "case_id":
            del st.session_state[k]



def keyword_judge(reason):
    """단어 채점 (AI를 못 쓸 때): 근거에 정해 둔 단어가 있으면 단서를 찾은 것으로 본다."""
    return {name: any(w in reason for w in words) for name, words in CLUE_KEYWORDS.items()}


def evaluate(culprit, reason):
    """AI가 단서별로 판정하고(실패하면 단어 채점), 점수 합산은 항상 이 코드가 한다."""
    judged, feedback, overall, logic, src = None, {}, "", None, "rule"
    got = call_ai(lambda cl: ai_engine.ask_evaluation(cl, C, culprit, reason))
    if got is not None:
        result, overall, logic = got
        judged = {c["name"]: result[c["id"]]["found"] for c in CLUE_RUBRIC}
        feedback = {c["name"]: result[c["id"]]["feedback"] for c in CLUE_RUBRIC}
        src = "llm"
    if judged is None:
        judged = keyword_judge(reason)

    found = [n for n, ok in judged.items() if ok]
    missed = [n for n, ok in judged.items() if not ok]
    correct = culprit == CASE["culprit"]
    score = 0
    if correct:  # 점수 규칙: 정답 40점 + 단서마다 15점 - 힌트마다 5점 (찍어서 맞히면 40점)
        score = max(40 + 15 * len(found) - 5 * st.session_state.hints_used, 0)
    return {
        "correct": correct, "found": found, "missed": missed, "score": score,
        "feedback": feedback, "overall": overall, "logic": logic, "src": src,
        "practice": st.session_state.truth_seen,  # 정답 해설을 본 뒤 낸 제출이면 연습 결과
    }


# ============================================================
# 2. 게임 상태 (처음 한 번만 만든다)
# ============================================================
if "revealed" not in st.session_state:
    st.session_state.revealed = [e["id"] for e in EVIDENCE if e["start"]]
    st.session_state.chat = []
    st.session_state.hints_used = 0
    st.session_state.result = None
    st.session_state.link_result = None
    st.session_state.pending = None  # 자유 질문 대기칸
    st.session_state.hint_texts = []  # 받은 힌트 ({"text", "src"})
    st.session_state.pending_hint = False
    st.session_state.free_count = 0  # 자유 질문 횟수
    st.session_state.llm_block_until = 0.0  # 한도 오류 뒤 잠시 쉬는 시간
    st.session_state.llm_note = ""  # 규칙 모드로 바뀐 이유
    st.session_state.stats = {"llm": 0, "rule": 0, "blocked": 0, "retried": 0}
    st.session_state.game_id = uuid.uuid4().hex[:8]  # 이 판의 번호 (기록용)
    st.session_state.attempts = 0  # 이 판에서 최종 추리를 제출한 횟수
    st.session_state.truth_seen = False  # '사건의 진실'을 봤는지 (본 뒤 제출은 연습 결과)
    st.session_state.provider = ""  # 마지막으로 답한 AI (Gemini / Ollama)
    st.session_state.link_cache = {}  # 증거 연결 설명 (같은 짝을 다시 물으면 AI를 다시 부르지 않음)

MAX_FREE_QUESTIONS = 30  # 한 판에서 AI에게 자유롭게 물을 수 있는 횟수 (무료 한도 보호)


@st.cache_resource(show_spinner=False)
def make_client(api_key):
    from google import genai

    return genai.Client(api_key=api_key)


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:  # secrets.toml 자체가 없을 때
        return default


def get_client():
    """secrets.toml에 키가 있으면 Gemini 클라이언트를, 없으면 None."""
    key = secret("GEMINI_API_KEY")
    if not key or "여기에" in key:
        return None
    return make_client(key)


OLLAMA_URL = secret("OLLAMA_URL", ai_engine.OLLAMA_URL)
OLLAMA_MODEL = secret("OLLAMA_MODEL", ai_engine.OLLAMA_MODEL)


@st.cache_data(ttl=60, show_spinner=False)
def ollama_ready(url, model):
    """Ollama가 켜져 있는지 1분마다 한 번만 확인한다."""
    return ai_engine.ollama_available(url, model)


def get_ollama():
    if ollama_ready(OLLAMA_URL, OLLAMA_MODEL):
        return ai_engine.OllamaClient(OLLAMA_URL, OLLAMA_MODEL)
    return None


def unlock(ev_ids):
    for ev_id in ev_ids:
        if ev_id not in st.session_state.revealed:
            st.session_state.revealed.append(ev_id)
            st.toast(f"🔓 새 증거가 공개됐어요: {EV_BY_ID[ev_id]['title']}")


def ask(who, i):
    """질문 버튼을 눌렀을 때: 준비된 답을 기록에 넣고, 새 증거가 있으면 공개한다."""
    item = SUSPECTS[who]["questions"][i]
    st.session_state.chat.append({"who": who, "q": item["q"], "a": item["a"], "src": "rule"})
    unlock(item["reveals"])


def queue_question(who, text):
    st.session_state.pending = {"who": who, "q": text.strip()}


def on_free_submit():
    text = (st.session_state.get("free_q") or "").strip()
    if text:
        queue_question(st.session_state.suspect_pick, text)


def ai_clients():
    """지금 쓸 수 있는 AI를 순서대로: Gemini(무료 API) → Ollama(로컬, 켜져 있을 때만)."""
    ss = st.session_state
    out, why = [], ""
    gemini = get_client()
    if gemini is None:
        why = "API 키가 없어요."
    elif ss.free_count >= MAX_FREE_QUESTIONS:
        why = f"Gemini 사용 {MAX_FREE_QUESTIONS}회를 모두 썼어요."
    elif time.time() < ss.llm_block_until:
        why = "Gemini 무료 한도가 차서 잠시 쉬는 중이에요."
    else:
        out.append(("Gemini", gemini))
    ollama = get_ollama()
    if ollama is not None:
        out.append(("Ollama", ollama))
    return out, why


def llm_failed(name, e):
    ss = st.session_state
    if name == "Gemini" and e.kind == "quota":
        ss.llm_block_until = time.time() + 60
        return "Gemini 무료 한도가 찼어요. (1분 뒤 다시 시도)"
    if e.kind == "key":
        return "API 키에 문제가 있어요. secrets.toml을 확인해 주세요."
    if e.kind == "parse":
        return "AI 채점 결과를 읽지 못했어요."
    return f"{name} 연결이 잠시 불안정해요."


def call_ai(fn):
    """fn(client)를 Gemini → Ollama 순서로 시도한다. 성공하면 결과, 모두 안 되면 None(규칙 기반으로 진행)."""
    ss = st.session_state
    clients, why = ai_clients()
    notes = [why] if why else []
    for name, client in clients:
        try:
            out = fn(client)
        except ai_engine.LLMError as e:
            notes.append(llm_failed(name, e))
            continue
        if name == "Gemini":
            ss.free_count += 1
        ss.provider = name
        ss.llm_note = "" if name == "Gemini" else " ".join(notes + ["로컬 Ollama 모델로 답했어요."])
        ss.stats["llm"] += 1
        if isinstance(out, dict):
            ss.stats["blocked"] += int(out.get("blocked", False))
            ss.stats["retried"] += int(out.get("retried", False))
        return out
    ss.provider = ""
    ss.llm_note = " ".join(notes + ["규칙 기반 모드로 계속해요."])
    return None


def respond(who, q):
    """자유 질문 하나를 처리한다: AI 호출 → (실패하면) 규칙 기반 대체 → 증거 해금."""
    ss = st.session_state
    q = q[: ai_engine.MAX_QUESTION_CHARS]
    answer, src, refs = None, "rule", None
    out = call_ai(lambda cl: ai_engine.ask_llm(cl, C, who, q, ss.chat, list(ss.revealed)))
    if out is not None:
        answer, src = out["text"], "llm"
        refs = [EV_BY_ID[i]["title"] for i in out["refs"]]  # RAG로 골라 넣은 증거 (빈 목록 = 공개 증거 전체)
    if answer is None:
        answer = ai_engine.fallback_answer(C, who, q)
        ss.stats["rule"] += 1
    ss.chat.append({"who": who, "q": q, "a": answer, "src": src, "refs": refs})
    if who != "D":
        unlock(ai_engine.triggered_evidence(C, who, q, ss.revealed))


def use_hint():
    """힌트 버튼: 횟수만 올리고, 내용은 화면을 그리기 전에 만든다(생각하는 중 표시를 위해)."""
    ss = st.session_state
    if ss.hints_used < len(HINTS):
        ss.hints_used += 1
        ss.hint_texts.append(None)
        ss.pending_hint = True


def make_hint():
    """AI가 지금까지의 진행에 맞는 힌트를 쓴다. 안 되면 작가가 정한 기본 힌트."""
    ss = st.session_state
    idx = ss.hints_used - 1
    text, src = HINTS[idx], "rule"
    prior = [h["text"] for h in ss.hint_texts[:idx] if h]
    out = call_ai(lambda cl: ai_engine.ask_hint(cl, C, idx, prior, ss.chat, list(ss.revealed)))
    if out is not None and not out["blocked"]:
        text, src = out["text"], "llm"
    ss.hint_texts[idx] = {"text": text, "src": src}
    ss.pending_hint = False


def explain_link(a, b):
    """증거 연결: 작가가 정한 관계를 근거로 AI가 '왜 중요한지' 설명한다. 안 되면 기본 문장."""
    ss = st.session_state
    key = "|".join(sorted((a, b)))
    if key in ss.link_cache:
        return ss.link_cache[key]
    text, src = LINKS.get(frozenset((a, b)), DEFAULT_LINK), "rule"
    out = call_ai(lambda cl: ai_engine.ask_link(cl, C, a, b, list(ss.revealed)))
    if out is not None and not out["blocked"]:
        text, src = out["text"], "llm"
    ss.link_cache[key] = {"text": text, "src": src}
    return ss.link_cache[key]


# ============================================================
# 3. 꾸미기(CSS)
# ============================================================
st.markdown(
    """
<style>
.block-container {padding-top: 5rem; padding-bottom: 1.5rem; max-width: 1700px;}
.hdr {display:flex; justify-content:space-between; align-items:center; border:1px solid #22304a;
      border-radius:14px; padding:20px 26px; margin-bottom:14px; background-color:#0b1220;
      background-size:cover; background-position:right center;}
.hdr-title {font-size:2.1rem; font-weight:700; color:#ffffff;}
.hdr-sub {font-size:1.1rem; color:#9db0d0; margin-left:10px;}
.hdr-desc {color:#c9d4ea; margin-top:4px; font-size:.95rem;}
.hdr-badge {border:1px solid #2f5bea; border-radius:10px; padding:8px 16px; text-align:center;
            background:rgba(11,18,32,.8); color:#e6ebf5; line-height:1.35;}
.panel-title {font-size:1.15rem; font-weight:700; margin-bottom:.3rem;}
.muted {color:#9db0d0; font-size:.85rem;}
.tag {display:inline-block; border-radius:6px; padding:1px 8px; font-size:.72rem; font-weight:600; margin-left:6px;}
.tag-imp {background:#1d3b78; color:#9cc1ff;}
.tag-norm {background:#12382f; color:#7be0b8;}
.steps {display:flex; margin-top:.8rem;}
.step {flex:1; text-align:center; position:relative;}
.step::before {content:""; position:absolute; top:7px; left:-50%; width:100%; height:3px; background:#3a4660;}
.step:first-child::before {display:none;}
.step.done::before {background:#4f8cff;}
.dot {width:15px; height:15px; border-radius:50%; background:#3a4660; margin:0 auto; position:relative; z-index:1;}
.step.done .dot {background:#4f8cff;}
.lbl {font-size:.78rem; color:#9db0d0; margin-top:6px;}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# 4. 화면
# ============================================================
# ---------- 왼쪽 사이드바 ----------
with st.sidebar:
    st.markdown("### 🔎 Mystery AI")
    st.selectbox(
        "사건 선택",
        list(CASE_TITLES),
        format_func=lambda i: CASE_TITLES[i],
        key="case_id",
        on_change=reset_game,  # 사건을 바꾸면 새 게임으로 시작
    )
    if has("detective.png"):
        st.image(path("detective.png"), width=90)
    st.caption("“모든 단서는 반드시 의미가 있다.”")
    if st.button("처음부터 다시"):
        reset_game()
        st.rerun()

    with st.expander("📊 플레이 기록"):
        try:
            sm = play_log.summary(CASE["title"])
            if not sm["plays"]:
                st.caption("아직 기록이 없어요. 최종 추리를 제출하면 저장돼요.")
            else:
                st.caption("※ 지금 사건에서, 각 판의 '첫 제출'만 모아서 계산해요.")
                c1, c2 = st.columns(2)
                c1.metric("플레이", f"{sm['plays']}판")
                c2.metric("평균 점수", f"{sm['avg_score']:.0f}점")
                c1.metric("정답률", f"{sm['correct_rate'] * 100:.0f}%")
                c2.metric("평균 힌트", f"{sm['avg_hints']:.1f}개")
                st.markdown("**단서별로 찾은 비율**")
                for c in CLUE_RUBRIC:
                    n = sm["clue_counts"].get(c["name"], 0)
                    st.caption(f"{c['name']}: {n}/{sm['plays']}판")
                st.markdown("**최근 기록**")
                # 사이드바 폭에 맞게 꼭 필요한 칸만 (시각·정답·점수·힌트·채점)
                rows = [
                    {
                        "시각": r["created_at"][5:16].replace("-", "/"),
                        "정답": "O" if r["correct"] else "X",
                        "점수": r["score"],
                        "힌트": r["hints_used"],
                        "채점": "AI" if r["grader"] == "llm" else "단어",
                    }
                    for r in play_log.recent(10, CASE["title"])
                ]
                st.dataframe(rows, hide_index=True, width="stretch")
        except Exception as e:  # noqa: BLE001
            st.caption(f"기록을 읽지 못했어요: {type(e).__name__}")

# ---------- 맨 위 배너 ----------
if st.session_state.provider == "Ollama":
    ai_label = "Ollama (로컬)"
elif get_client() is None and get_ollama() is None:
    ai_label = "규칙 기반"
elif st.session_state.llm_note and not st.session_state.provider:
    ai_label = "규칙 기반 (임시)"
elif get_client() is None:
    ai_label = "Ollama (로컬)"
else:
    ai_label = "Gemini 연결"
if has("banner.jpg"):
    bg = (
        "linear-gradient(90deg, #0b1220 0%, #0b1220 32%, rgba(11,18,32,0) 85%), "
        f"url(data:image/jpeg;base64,{b64('banner.jpg')})"
    )
else:
    bg = "none"
st.markdown(
    f'<div class="hdr" style="background-image:{bg};">'
    '<div><span class="hdr-title">🔎 Mystery AI</span><span class="hdr-sub">AI 탐정 사무소</span>'
    '<div class="hdr-desc">증거를 조사하고, AI와 대화하며, 범인을 찾아보세요.</div></div>'
    '<div style="display:flex;gap:10px;">'
    f'<div class="hdr-badge">🤖 AI 모드<br><b>{ai_label}</b></div>'
    f'<div class="hdr-badge">💡 힌트 사용<br><b>{st.session_state.hints_used} / {len(HINTS)}</b></div>'
    "</div></div>",
    unsafe_allow_html=True,
)

if st.session_state.pending_hint:
    with st.spinner("추리 코치가 힌트를 고르는 중..."):
        make_hint()

# 자유 질문이 대기 중이면 화면을 그리기 전에 처리한다 (증거 해금이 바로 화면에 반영되도록)
if st.session_state.pending:
    _p = st.session_state.pending
    st.session_state.pending = None
    with st.spinner("AI가 생각하는 중..."):
        respond(_p["who"], _p["q"])

col1, col2, col3 = st.columns([1.05, 1, 1.1], gap="medium")

# ---------- 칸 1: 사건 파일 ----------
with col1:
    with st.container(height=PANEL_H, border=True):
        st.markdown('<div class="panel-title">📁 사건 파일</div>', unsafe_allow_html=True)
        tab = st.radio(
            "사건 파일 탭",
            ["사건 개요", "용의자", "진술서"],
            horizontal=True,
            label_visibility="collapsed",
            key="case_tab",
        )

        if tab == "사건 개요":
            st.markdown(f"#### 「{CASE['title']}」")
            st.write(CASE["summary"])
            st.markdown("**주요 정보**")
            for key, value in CASE["info"].items():
                st.write(f"- **{key}**: {value}")
            st.markdown("**용의자 목록**")
            for key, s in SUSPECTS.items():
                c_img, c_txt = st.columns([1, 5])
                with c_img:
                    picture(s, "🧑")
                with c_txt:
                    st.markdown(f"**{key}. {s['name']}** ({s['role']})")
                    st.caption(f"“{s['statement']}”")

        elif tab == "용의자":
            for key, s in SUSPECTS.items():
                c_img, c_txt = st.columns([1, 5])
                with c_img:
                    picture(s, "🧑")
                with c_txt:
                    st.markdown(f"**{key}. {s['name']}** ({s['role']})")
                    st.write(s["profile"])

        else:  # 진술서
            for key, s in SUSPECTS.items():
                st.markdown(f"**{key}. {s['name']}** ({s['role']})")
                st.info(f"“{s['statement']}”")
                answered = [c for c in st.session_state.chat if c["who"] == key]
                for c in answered:
                    st.write(f"- **Q.** {c['q']}  \n  **A.** {c['a']}")

# ---------- 칸 2: 증거물 + 증거 연결 ----------
with col2:
    with st.container(height=PANEL_H, border=True):
        revealed = st.session_state.revealed
        st.markdown(
            f'<div class="panel-title">📦 증거물 <span class="muted">{len(revealed)} / {len(EVIDENCE)} 공개</span></div>',
            unsafe_allow_html=True,
        )
        for ev in EVIDENCE:
            c_img, c_txt, c_btn = st.columns([1, 2.6, 1.2], vertical_alignment="center")
            if ev["id"] in revealed:
                with c_img:
                    picture(ev, "🔎")
                with c_txt:
                    tag = (
                        '<span class="tag tag-imp">중요</span>'
                        if ev["important"]
                        else '<span class="tag tag-norm">일반</span>'
                    )
                    st.markdown(
                        f"**{ev['title']}** {tag}<br><span class='muted'>{ev['short']}</span>",
                        unsafe_allow_html=True,
                    )
                with c_btn:
                    with st.popover("상세", width="stretch"):
                        st.markdown(f"**{ev['title']}**")
                        st.write(ev["detail"])
            else:
                with c_img:
                    st.markdown("<div style='font-size:2rem;text-align:center'>🔒</div>", unsafe_allow_html=True)
                with c_txt:
                    st.markdown(
                        "**비공개 증거**<br><span class='muted'>용의자를 심문하면 공개될 수 있어요</span>",
                        unsafe_allow_html=True,
                    )

        st.divider()
        st.markdown('<div class="panel-title">🔗 증거 연결</div>', unsafe_allow_html=True)
        st.caption("공개된 증거 2개를 골라 어떤 관계가 있는지 분석해 보세요.")
        picks = st.multiselect(
            "증거 선택",
            [e["id"] for e in EVIDENCE if e["id"] in revealed],
            format_func=lambda i: EV_BY_ID[i]["title"],
            max_selections=2,
            label_visibility="collapsed",
            placeholder="증거 2개 선택하기",
            key="link_pick",
        )
        if st.button("관계 분석", disabled=len(picks) != 2):
            with st.spinner("증거 분석관이 살펴보는 중..."):
                res = explain_link(*picks)
            st.session_state.link_result = {"key": frozenset(picks), **res}
        lr = st.session_state.link_result
        if lr and lr["key"] == frozenset(picks):
            st.info(lr["text"])
            st.caption("🤖 AI가 쓴 설명 (작가가 정한 관계를 근거로)" if lr.get("src") == "llm" else "📘 기본 설명")

# ---------- 칸 3: AI 탐정과 대화 ----------
with col3:
    with st.container(height=PANEL_H, border=True):
        st.markdown('<div class="panel-title">🤖 AI 탐정과 대화하기</div>', unsafe_allow_html=True)
        def who_label(k):
            if k == "D":
                return "🕵️ AI 탐정 (조언)"
            return f"{k}. {SUSPECTS[k]['name']} ({SUSPECTS[k]['role']}) 심문"

        who = st.selectbox(
            "대화 상대",
            ["D"] + list(SUSPECTS.keys()),
            format_func=who_label,
            key="suspect_pick",
        )

        # 대화 기록 칸: 아래 빈 공간까지 채운다 (AI 탐정은 질문 버튼이 2개라 더 높게)
        # (아래에 'ℹ️ 안내' 줄이 나올 때는 그만큼 줄인다)
        hist_h = (255 if who == "D" else 205) - (32 if st.session_state.llm_note else 0)
        with st.container(height=hist_h, border=True):
            if not st.session_state.chat:
                st.caption("아래 질문을 누르거나 직접 입력해 보세요.")
            for c in st.session_state.chat:
                name = "AI 탐정" if c["who"] == "D" else SUSPECTS[c["who"]]["name"]
                with st.chat_message("user"):
                    st.write(f"[{name}에게] {c['q']}")
                with st.chat_message("assistant"):
                    st.write(f"**{name}**: {c['a']}")
                    if c.get("src") == "llm" and c.get("refs") is not None:
                        refs = ", ".join(c["refs"]) if c["refs"] else "공개된 증거 전체"
                        st.caption(f"📎 참고한 증거: {refs}")
        if st.session_state.llm_note:
            st.caption(f"ℹ️ {st.session_state.llm_note}")
        if who == "D":
            for i, text in enumerate(DETECTIVE_SAMPLES):
                st.button(
                    text,
                    key=f"q_D_{i}",
                    on_click=queue_question,
                    args=("D", text),
                    width="stretch",
                )
        else:
            for i, item in enumerate(SUSPECTS[who]["questions"]):
                st.button(
                    item["q"],
                    key=f"q_{who}_{i}",
                    on_click=ask,
                    args=(who, i),
                    width="stretch",
                )
        st.chat_input(
            "직접 질문하기 (예: 그 시간에 뭘 하고 있었어요?)",
            key="free_q",
            on_submit=on_free_submit,
            max_chars=ai_engine.MAX_QUESTION_CHARS,
        )

# ---------- 아래쪽 3칸 ----------
b1, b2, b3 = st.columns([1.05, 1, 1.1], gap="medium")

with b1:
    with st.container(border=True):
        st.markdown('<div class="panel-title">💡 추리 코치</div>', unsafe_allow_html=True)
        st.caption("현재 단서를 바탕으로 다음 힌트를 받아보세요. (힌트 1개당 5점 감점)")
        all_used = st.session_state.hints_used >= len(HINTS)
        st.button(
            "힌트를 모두 사용했어요" if all_used else "힌트 요청하기",
            on_click=use_hint, width="stretch", disabled=all_used,
        )
        for i in range(st.session_state.hints_used):
            h = st.session_state.hint_texts[i]
            st.info(f"힌트 {i + 1}: {h['text'] if h else HINTS[i]}")
            if h:
                st.caption("🤖 AI가 쓴 힌트" if h["src"] == "llm" else "📘 기본 힌트 (AI를 쓰지 못했거나 검사에 걸렸어요)")


def save_log(culprit, result):
    """제출 결과를 SQLite에 한 줄 저장한다. 저장에 실패해도 게임은 계속된다."""
    ss = st.session_state
    ss.attempts += 1
    try:
        play_log.save_play({
            "game_id": ss.game_id,
            "case_title": CASE["title"],
            "attempt": ss.attempts,
            "culprit_pick": culprit,
            "correct": int(result["correct"]),
            "score": result["score"],
            "clues_found": len(result["found"]),
            "clues_found_names": "|".join(result["found"]),
            "hints_used": ss.hints_used,
            "questions": len(ss.chat),
            "llm_calls": ss.stats["llm"],
            "leak_blocked": ss.stats["blocked"],
            "leak_retried": ss.stats["retried"],
            "grader": result.get("src", "rule"),
            "practice": int(result.get("practice", False)),
            "logic": (result.get("logic") or {}).get("level", ""),
        })
    except Exception as e:  # noqa: BLE001
        st.caption(f"⚠️ 기록 저장에 실패했어요 (게임은 계속돼요): {type(e).__name__}")


@st.dialog("최종 추리 제출", width="large", on_dismiss="rerun")  # 닫으면 화면 전체를 새로 그려 기록·진행 상황 반영
def submit_dialog():
    culprit = st.radio(
        "범인은 누구일까요?",
        list(SUSPECTS.keys()),
        format_func=lambda k: f"{k}. {SUSPECTS[k]['name']} ({SUSPECTS[k]['role']})",
        index=None,
        key="final_culprit",
    )
    reason = st.text_area("그렇게 생각한 이유(근거)를 써 주세요.", height=140, key="final_reason")
    if st.button("제출하기", type="primary"):
        if culprit is None or not reason.strip():
            st.warning("범인과 근거를 모두 입력해 주세요.")
        else:
            with st.spinner("추리를 채점하는 중..."):
                st.session_state.result = evaluate(culprit, reason)
            save_log(culprit, st.session_state.result)

    result = st.session_state.result
    if result:
        st.divider()
        if result["correct"]:
            st.success("정답이에요! 범인을 찾았어요. 🎉")
        else:
            st.error("아쉽지만 범인이 아니에요. 증거를 다시 살펴보세요.")
        st.metric("점수", f"{result['score']} / 100")
        if result.get("practice"):
            st.caption("📝 사건의 진실을 본 뒤 낸 연습 결과예요. (플레이 기록 요약에는 각 판의 첫 제출만 들어가요)")
        fb = result.get("feedback", {})
        if result["found"]:
            st.write("**근거에 포함된 단서**")
            for name in result["found"]:
                st.write(f"- ✅ {name}" + (f"  \n  {fb[name]}" if fb.get(name) else ""))
        if result["missed"]:
            st.write("**놓친 단서**")
            for name in result["missed"]:
                st.write(f"- ❌ {name}" + (f"  \n  {fb[name]}" if fb.get(name) else ""))
        if result.get("logic"):
            st.write(f"**논리 타당성: {result['logic']['level']}** — {result['logic']['comment']}")
        if result.get("overall"):
            st.info(result["overall"])
        if result.get("src") == "llm":
            st.caption("🤖 AI가 근거를 읽고 단서를 판정했어요. 점수 계산은 정해진 규칙(정답 40 + 단서당 15 − 힌트당 5)으로 해요.")
        else:
            st.caption("📘 단어 채점 (AI를 쓰지 못해서 근거에 들어 있는 단어로 판정했어요)")
        if st.session_state.truth_seen:
            st.markdown("**사건의 진실**")
            st.markdown(CASE["solution"])
        elif st.button("사건의 진실 보기"):
            st.session_state.truth_seen = True
            st.rerun(scope="fragment")


with b2:
    with st.container(border=True):
        st.markdown('<div class="panel-title">📍 최종 추리 제출</div>', unsafe_allow_html=True)
        st.caption("범인과 추리 근거를 제출해 주세요.")
        if st.button("추리 제출하기", type="primary", width="stretch"):
            submit_dialog()
        res = st.session_state.result
        if res:
            label = "정답" if res["correct"] else "오답"
            st.caption(f"최근 결과: {label} · {res['score']}점")

with b3:
    with st.container(border=True):
        st.markdown('<div class="panel-title">게임 진행 상황</div>', unsafe_allow_html=True)
        steps = [
            ("사건 조사", True),
            ("용의자 심문", any(c["who"] != "D" for c in st.session_state.chat)),
            ("힌트 사용", st.session_state.hints_used > 0),
            ("추리 제출", st.session_state.result is not None),
        ]
        html = '<div class="steps">'
        for label, done in steps:
            cls = "step done" if done else "step"
            html += f'<div class="{cls}"><div class="dot"></div><div class="lbl">{label}</div></div>'
        html += "</div>"
        st.markdown(html, unsafe_allow_html=True)
