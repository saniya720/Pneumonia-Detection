"""
Evaluate each backbone and the ensemble on chest_xray/test and write
static/model_metrics.json for the /performance charts.

Expects:
  <DATASET_ROOT>/test/NORMAL/*.jpeg
  <DATASET_ROOT>/test/PNEUMONIA/*.jpeg

Default DATASET_ROOT is ./chest_xray next to this script.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "static" / "model_metrics.json"
ALLOWED = {".png", ".jpg", ".jpeg"}

MODEL_ROWS: list[tuple[str, str]] = [
    ("densenet", "DenseNet121"),
    ("efficientnet", "EfficientNet"),
    ("vit", "ViT"),
    ("ensemble", "Ensemble"),
]


def iter_labeled_images(test_root: Path) -> list[tuple[Path, int]]:
    pairs: list[tuple[Path, int]] = []
    for label, sub in ((0, "NORMAL"), (1, "PNEUMONIA")):
        folder = test_root / sub
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED:
                pairs.append((p, label))
    return pairs


def pack_scores(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
    }


def main() -> int:
    dataset_root = Path(os.environ.get("DATASET_ROOT", BASE_DIR / "chest_xray")).resolve()
    test_root = dataset_root / "test"
    pairs = iter_labeled_images(test_root)
    if not pairs:
        print(f"No labeled test images under {test_root} (NORMAL / PNEUMONIA).", file=sys.stderr)
        print("Download the Kaggle chest-xray dataset and set DATASET_ROOT if needed.", file=sys.stderr)
        return 1

    print("Loading app models (first import may take a while)…")
    import app as pneumonia_app  # noqa: PLC0415 — after env so cwd is correct

    y_true: list[int] = []
    preds: dict[str, list[int]] = {k: [] for k, _ in MODEL_ROWS}

    for i, (path, y) in enumerate(pairs):
        tensor = pneumonia_app.preprocess_image(path)
        d = pneumonia_app.model_probability("densenet", tensor)
        e = pneumonia_app.model_probability("efficientnet", tensor)
        v = pneumonia_app.model_probability("vit", tensor)
        ens = float(pneumonia_app.models["ensemble"].predict_proba(np.array([[d, e, v]]))[0][1])

        y_true.append(y)
        preds["densenet"].append(1 if d >= 0.5 else 0)
        preds["efficientnet"].append(1 if e >= 0.5 else 0)
        preds["vit"].append(1 if v >= 0.5 else 0)
        preds["ensemble"].append(1 if ens >= 0.5 else 0)

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  {i + 1}/{len(pairs)} …")

    models_comparison: list[dict[str, str | float]] = []
    for key, display in MODEL_ROWS:
        row: dict[str, str | float] = {"id": key, "name": display, **pack_scores(y_true, preds[key])}
        models_comparison.append(row)

    ens_pred = preds["ensemble"]
    cm = confusion_matrix(y_true, ens_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    ensemble_block = pack_scores(y_true, ens_pred)
    ensemble_block["confusion"] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}

    payload = {
        "data_source": str(test_root),
        "n_samples": len(y_true),
        "subset_note": "",
        "ensemble": ensemble_block,
        "models_comparison": models_comparison,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    for row in models_comparison:
        print(f"  {row['name']}: accuracy={row['accuracy']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
