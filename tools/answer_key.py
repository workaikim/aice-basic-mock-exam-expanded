"""회차별 문항 정의(tools/exams/rNN.py) + 정답 자동 산출 → rounds/roundN/questions.json

정답은 모두 data.csv(pyops)와 ml.json/dl.json(사전계산)에서 계산한다. 손으로 적은 숫자 없음.
python -I tools/answer_key.py [회차번호 ...]
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from exams import by_round  # noqa: E402
from exams.base import load_ctx  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _py(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def build(n, m):
    qs = m.questions(load_ctx(n))
    rng = np.random.default_rng(1000 + n)
    for i, q in enumerate(qs):
        q["id"] = f"q{i + 1}"
        if q["type"] == "choice":
            correct = q["choices"][q["answer"] - 1]
            if not q.get("keep_order"):
                order = rng.permutation(len(q["choices"]))
                q["choices"] = [q["choices"][j] for j in order]
            q["answer"] = q["choices"].index(correct) + 1
            assert len(set(q["choices"])) == len(q["choices"]), (n, q["id"], "보기 중복")
        q["answer"] = _py(q["answer"])
        q.pop("keep_order", None)
    total = sum(q["points"] for q in qs)
    assert total == 100, (n, total)
    (ROOT / "rounds" / f"round{n}" / "questions.json").write_text(
        json.dumps({"round": n, "questions": qs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(n, m.INFO["label"], [(q["id"], q["answer"]) for q in qs])


def main(only=None):
    for n, m in by_round().items():
        if only and n not in only:
            continue
        build(n, m)


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
