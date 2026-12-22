"""회차별 가상 데이터 생성기 (시드 고정, 재현 가능).

python -I tools/gen_data.py  →  rounds/roundN/{data.csv, meta.json, train.json}, rounds/index.json
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from exams import by_round  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main(only=None):
    index = []
    for n, m in by_round().items():
        meta = dict(m.META, round=n, label=m.INFO["label"], group=m.INFO["group"], source=m.INFO.get("source", ""))
        meta["columns"] = [{"name": a, "desc": b} for a, b in m.META["columns"]]
        d = ROOT / "rounds" / f"round{n}"
        if only is None or n in only:
            df = m.gen()
            d.mkdir(parents=True, exist_ok=True)
            df.to_csv(d / "data.csv", index=False, encoding="utf-8", lineterminator="\n")
            meta["rows"] = len(df)
            (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            (d / "train.json").write_text(json.dumps(m.TRAIN, ensure_ascii=False, indent=2), encoding="utf-8")
            print(n, m.INFO["label"], df.shape, {k: v for k, v in df.isna().sum().to_dict().items() if v})
        elif (d / "meta.json").exists():
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        else:
            continue
        index.append({"r": n, "label": meta["label"], "group": meta["group"], "title": meta["title"], "task": meta["task"],
                      "file": meta["file"], "rows": meta["rows"], "source": meta.get("source", "")})
    (ROOT / "rounds" / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
