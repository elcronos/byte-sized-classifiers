"""Score every program in models/ and refresh the "ours" rows of results/comparison.csv.

    python scripts/update_results.py
"""
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bytesize.data import load  # noqa: E402
from bytesize.evaluate import dataset_of, predict  # noqa: E402

FIELDS = "dataset,name,author,kind,bytes,bytes_count,accuracy,checked,source".split(",")


def main():
    table = ROOT / "results/comparison.csv"
    others = [r for r in csv.DictReader(table.open()) if r["kind"] != "ours"]
    rows = []
    for path in sorted(ROOT.glob("models/*/*.py")):
        dataset = dataset_of(path.relative_to(ROOT))
        X, y = load(dataset, "test")
        source = path.read_bytes()
        correct = int((predict(source, X) == y).sum())
        print(f"{len(source):5d} bytes  {correct / len(y):.2%}  {path.name}", flush=True)
        rows.append(dict(dataset=dataset, name=path.stem, author="this repo", kind="ours", bytes=len(source),
                         bytes_count="code + weights", accuracy=f"{100 * correct / len(y):.2f}",
                         checked="rerun", source=str(path.relative_to(ROOT))))
    rows = sorted(others + rows, key=lambda r: (r["dataset"] != "mnist", int(r["bytes"]), r["name"]))
    text = io.StringIO()
    writer = csv.DictWriter(text, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    table.write_text(text.getvalue())
    typed = [{**r, "bytes": int(r["bytes"]), "accuracy": float(r["accuracy"])} for r in rows]
    table.with_suffix(".json").write_text(json.dumps(typed, indent=1) + "\n")


if __name__ == "__main__":
    main()
