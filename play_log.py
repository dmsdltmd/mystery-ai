"""플레이 기록 저장 (SQLite). 파이썬에 기본으로 들어 있어서 따로 설치할 것이 없어요.

기록 파일: 이 파일과 같은 폴더의 mystery_log.db
- 최종 추리를 '제출'할 때마다 한 줄씩 저장해요.
- attempt = 1 인 줄이 그 판의 '첫 제출'이에요. (다시 제출해서 오른 점수와 구분)
"""
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "mystery_log.db"

COLUMNS = [
    # (이름, SQL 타입)
    ("game_id", "TEXT"),        # 한 판을 구분하는 번호 ('처음부터 다시'를 누르면 바뀜)
    ("created_at", "TEXT"),     # 제출한 시각
    ("case_title", "TEXT"),     # 사건 이름
    ("attempt", "INTEGER"),     # 이 판에서 몇 번째 제출인지
    ("culprit_pick", "TEXT"),   # 고른 범인 (A/B/C)
    ("correct", "INTEGER"),     # 정답이면 1
    ("score", "INTEGER"),       # 점수
    ("clues_found", "INTEGER"), # 인정된 단서 개수
    ("clues_found_names", "TEXT"),
    ("hints_used", "INTEGER"),  # 사용한 힌트 수
    ("questions", "INTEGER"),   # 심문·질문 횟수 (버튼 + 직접 입력)
    ("llm_calls", "INTEGER"),   # AI를 실제로 부른 횟수
    ("leak_blocked", "INTEGER"),  # 유출 검사에 걸려 안전 문구로 바뀐 횟수
    ("leak_retried", "INTEGER"),  # 유출 검사에 걸려 다시 시킨 횟수
    ("grader", "TEXT"),         # 채점 방식: llm(AI) / rule(단어)
    ("practice", "INTEGER"),    # 사건의 진실을 본 뒤 낸 연습 제출이면 1
    ("logic", "TEXT"),          # AI가 본 논리 타당성 (상/중/하, 없으면 빈칸)
]


def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    cols = ", ".join(f"{name} {kind}" for name, kind in COLUMNS)
    with _connect() as con:
        con.execute(f"CREATE TABLE IF NOT EXISTS plays (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
        # 예전 버전에서 만든 기록 파일이면 새로 생긴 칸을 덧붙인다 (기존 기록은 그대로)
        have = {r["name"] for r in con.execute("PRAGMA table_info(plays)")}
        for name, kind in COLUMNS:
            if name not in have:
                con.execute(f"ALTER TABLE plays ADD COLUMN {name} {kind}")


def save_play(row):
    """row: COLUMNS의 이름을 키로 가진 dict (created_at은 비워 두면 지금 시각)."""
    init_db()
    row = dict(row)
    row.setdefault("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    names = [name for name, _ in COLUMNS]
    values = [row.get(name) for name in names]
    with _connect() as con:
        con.execute(
            f"INSERT INTO plays ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
            values,
        )


def recent(limit=10, case_title=None):
    """최근 기록. case_title을 주면 그 사건 기록만."""
    init_db()
    where, args = ("WHERE case_title = ?", [case_title]) if case_title else ("", [])
    with _connect() as con:
        rows = con.execute(
            "SELECT created_at, attempt, culprit_pick, correct, score, clues_found, hints_used, grader "
            f"FROM plays {where} ORDER BY id DESC LIMIT ?",
            (*args, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def summary(case_title=None):
    """첫 제출(attempt=1)만 모아서 요약한다. 다시 제출해서 오른 점수는 빼고 본다. case_title을 주면 그 사건만."""
    init_db()
    where, args = ("AND case_title = ?", [case_title]) if case_title else ("", [])
    with _connect() as con:
        r = con.execute(
            "SELECT COUNT(*) AS plays, AVG(score) AS avg_score, AVG(correct) AS correct_rate, "
            f"AVG(hints_used) AS avg_hints FROM plays WHERE attempt = 1 {where}",
            args,
        ).fetchone()
        names = [x["clues_found_names"] or "" for x in con.execute(
            f"SELECT clues_found_names FROM plays WHERE attempt = 1 {where}", args
        )]
    out = dict(r)
    out["clue_counts"] = {}
    for line in names:
        for n in filter(None, line.split("|")):
            out["clue_counts"][n] = out["clue_counts"].get(n, 0) + 1
    return out
