"""모의고사 회차 목록. 모듈 이름 rNN → 회차 번호 NN (rounds/roundNN 아님, rounds/round{NN정수}).

각 회차 모듈은 INFO(label/group/source), META(title/task/target/file/scenario/columns),
TRAIN(process_ops/ml/dl[/dl_extra/ml_extra/sims]), gen() → DataFrame, questions(ctx) → 문항 리스트 를 가진다.
"""
import importlib
import pkgutil
import sys
import traceback

_names = sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name.startswith("r") and m.name[1:].isdigit())
_mods = {}
for _n in _names:
    try:
        _mods[int(_n[1:])] = importlib.import_module(f"{__name__}.{_n}")
    except Exception:  # 작성 중인 회차가 다른 회차 작업을 막지 않도록
        print(f"[경고] {_n} 불러오기 실패 — 건너뜀", file=sys.stderr)
        traceback.print_exc()


def by_round():
    return dict(sorted(_mods.items()))
