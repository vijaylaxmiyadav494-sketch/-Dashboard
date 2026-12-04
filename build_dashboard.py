"""Train the models and write a self-contained dashboard.html.

    python build_dashboard.py                       # bundled breast-cancer data
    python build_dashboard.py --csv creditcard.csv --target Class --name "Credit-card fraud"
"""
import argparse
import json
from pathlib import Path

from pipeline import run

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="CSV with numeric features and a binary target column")
    parser.add_argument("--target", help="target column name (required with --csv)")
    parser.add_argument("--name", help="display name for the dataset")
    parser.add_argument("--out", default="dashboard.html")
    args = parser.parse_args()
    if args.csv and not args.target:
        parser.error("--target is required with --csv")

    payload = run(args.csv, args.target, args.name)
    data_json = json.dumps(payload).replace("</", "<\\/")  # keep </script> out of the data
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("__DATA__", data_json)
    Path(args.out).write_text(html, encoding="utf-8")

    for m in payload["models"]:
        print(f"{m['name']:<22} ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
              f"CV F1 {m['cv_f1'][0]:.3f}±{m['cv_f1'][1]:.3f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
