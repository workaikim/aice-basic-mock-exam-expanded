import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from exams import by_round  # noqa: E402

ROUNDS = by_round()


def test_rounds_registered():
    assert 1 not in ROUNDS and 2 not in ROUNDS and set(range(3, 13)) <= set(ROUNDS)


def test_every_round_generates_and_matches_csv():
    for n, m in ROUNDS.items():
        df = m.gen()
        out = m.META["target"]
        assert df[out].isna().sum() == 0, n
        assert df.drop(columns=[out]).isna().any().sum() >= 2, n  # 결측 컬럼이 있어야 가공 문항이 성립
        assert [c for c, _ in m.META["columns"]] == list(df.columns), n
        assert m.gen().equals(df), n  # 시드 고정 → 재현 가능
        assert len(df) == json.loads((ROOT / "rounds" / f"round{n}" / "meta.json").read_text(encoding="utf-8"))["rows"], n


def test_questions_total_100():
    for n in ROUNDS:
        p = ROOT / "rounds" / f"round{n}" / "questions.json"
        qs = json.loads(p.read_text(encoding="utf-8"))["questions"]
        assert sum(q["points"] for q in qs) == 100, n
        for q in qs:
            if q["type"] == "choice":
                assert 1 <= q["answer"] <= len(q["choices"]), (n, q["id"])
