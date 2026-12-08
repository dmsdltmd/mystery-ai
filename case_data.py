"""사건 파일(cases 폴더의 .json)을 읽고 검사하는 곳.

사건을 새로 추가하려면 cases 폴더에 .json 파일을 하나 더 넣으면 돼요. (코드는 고치지 않아도 됨)
파일에 빠진 항목이나 잘못된 연결이 있으면, 게임을 켤 때 무엇이 틀렸는지 알려 줘요.

※ 사건 파일에는 정답(범인)이 들어 있어요. 게임 화면에는 최종 제출 뒤에만 나오고,
   AI(LLM)에게는 '그 인물이 알아야 하는 정보'만 따로 골라서 보냅니다. (ai_engine.py)
"""
import json
import re
from functools import lru_cache
from pathlib import Path

CASES_DIR = Path(__file__).parent / "cases"
if not CASES_DIR.is_dir():
    CASES_DIR = Path(__file__).parent

REQUIRED = [
    "id", "case", "suspects", "evidence", "links", "default_link", "hints",
    "clue_keywords", "clue_rubric", "eval_example", "brains", "triggers",
    "leak_patterns", "hidden_facts", "hint_banned", "hint_redactions", "place",
    "safe_lines", "generic_lines", "detective_samples",
]


class CaseError(Exception):
    """사건 파일에 문제가 있을 때"""


def list_cases():
    """[(사건 id, 사건 제목), ...]  사건 파일의 order 순서대로 (없으면 파일 이름 순서)."""
    found = []
    for p in sorted(CASES_DIR.glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            found.append((raw.get("order", 99), p.name, raw["id"], raw["case"]["title"]))
        except Exception as e:  # noqa: BLE001
            raise CaseError(f"{p.name} 파일을 읽지 못했어요: {type(e).__name__}: {e}") from None
    found.sort()
    out = [(cid, title) for _, _, cid, title in found]
    if not out:
        raise CaseError(f"사건 파일이 없어요. {CASES_DIR} 폴더에 .json 파일을 넣어 주세요.")
    ids = [i for i, _ in out]
    if len(ids) != len(set(ids)):
        raise CaseError("사건 파일들 사이에 같은 id가 있어요. id는 서로 달라야 해요.")
    return out


@lru_cache(maxsize=None)
def load_case(case_id):
    """사건 하나를 읽어서 검사한 뒤 돌려준다. (한 번 읽으면 기억해 둔다)"""
    for p in sorted(CASES_DIR.glob("*.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        if raw.get("id") == case_id:
            _check(raw, p.name)
            c = dict(raw)
            c["ev_by_id"] = {e["id"]: e for e in raw["evidence"]}
            c["link_map"] = {frozenset(l["pair"]): l["text"] for l in raw["links"]}
            return c
    raise CaseError(f"id가 '{case_id}'인 사건 파일이 없어요.")


def _check(c, fname):
    """사건 파일의 빠진 항목·잘못된 연결을 찾아서 알려 준다."""
    def fail(msg):
        raise CaseError(f"[{fname}] {msg}")

    missing = [k for k in REQUIRED if k not in c]
    if missing:
        fail(f"빠진 항목이 있어요: {', '.join(missing)}")

    sus = set(c["suspects"])
    ev_ids = [e["id"] for e in c["evidence"]]
    if len(ev_ids) != len(set(ev_ids)):
        fail("증거 id가 겹쳐요.")
    ev = set(ev_ids)
    if "D" in sus:
        fail("용의자 기호로 D는 쓸 수 없어요. (D는 AI 탐정 자리)")
    if c["case"]["culprit"] not in sus:
        fail(f"범인 '{c['case']['culprit']}'이 용의자 목록에 없어요.")
    if set(c["brains"]) != sus:
        fail("brains(인물별로 아는 것)와 suspects의 기호가 서로 달라요.")
    for k in list(sus) + ["D"]:
        if k not in c["safe_lines"] or k not in c["generic_lines"]:
            fail(f"safe_lines/generic_lines에 '{k}'가 없어요.")
    for k, s in c["suspects"].items():
        for q in s["questions"]:
            for e in q["reveals"]:
                if e not in ev:
                    fail(f"{k}의 질문 '{q['q']}'이 없는 증거 '{e}'를 공개하려 해요.")
    for t in c["triggers"]:
        if t["who"] not in sus or t["ev"] not in ev:
            fail(f"triggers에 잘못된 연결이 있어요: {t['who']} → {t['ev']}")
    for l in c["links"]:
        if len(l["pair"]) != 2 or not set(l["pair"]) <= ev:
            fail(f"links에 잘못된 증거 짝이 있어요: {l['pair']}")
    for key in ("hidden_facts", "hint_redactions"):
        for e in c[key]:
            if e not in ev:
                fail(f"{key}에 없는 증거 '{e}'가 있어요.")
    if [r["name"] for r in c["clue_rubric"]] != list(c["clue_keywords"]):
        fail("clue_rubric의 name과 clue_keywords의 이름(순서 포함)이 같아야 해요.")
    if not c["hints"]:
        fail("hints가 비어 있어요.")
    if not any(e.get("start") for e in c["evidence"]):
        fail("처음부터 공개되는 증거(start: true)가 하나는 있어야 해요.")
    # 정규식이 올바른지 미리 확인 (틀리면 게임 도중에 오류가 나기 때문)
    pats = list(c["leak_patterns"]) + list(c["hint_banned"]) + [t["pattern"] for t in c["triggers"]]
    pats += [p for ps in c["hidden_facts"].values() for p in ps]
    pats += [a for rs in c["hint_redactions"].values() for a, _ in rs]
    for p in pats:
        try:
            re.compile(p)
        except re.error as e:
            fail(f"정규식이 잘못됐어요: {p}  ({e})")
