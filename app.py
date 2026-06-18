import json
import os
import statistics
import tempfile
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename
from PIL import Image
try:
    import joblib
    import torch
    import torch.nn as nn
    import timm
    from torchvision import models as tv_models
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Missing runtime dependency for model inference. "
        "Please run: pip install -r requirements.txt"
    ) from exc

from gradcam import compute_gradcam_overlay

try:
    from pdf_report import build_analysis_pdf
except ModuleNotFoundError as _pdf_exc:  # pragma: no cover
    build_analysis_pdf = None  # type: ignore[misc, assignment]


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)
METRICS_JSON_PATH = BASE_DIR / "static" / "model_metrics.json"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

IMG_SIZE = (224, 224)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODEL_PATHS = {
    "densenet": BASE_DIR / "models" / "densenet.pth",
    "efficientnet": BASE_DIR / "models" / "efficientnet.pth",
    "vit": BASE_DIR / "models" / "vit_pneumonia_model",
    "ensemble": BASE_DIR / "models" / "ensemble_model.pkl",
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_torch_archive(archive_dir: Path) -> Dict[str, torch.Tensor]:
    if not archive_dir.exists():
        raise FileNotFoundError(f"Model directory '{archive_dir}' was not found.")

    if archive_dir.is_file():
        state_dict = torch.load(archive_dir, map_location="cpu", weights_only=False)
        return state_dict if isinstance(state_dict, dict) else state_dict.state_dict()

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_STORED) as zip_file:
            for file_path in archive_dir.rglob("*"):
                if file_path.is_file():
                    arcname = Path(archive_dir.name) / file_path.relative_to(archive_dir)
                    zip_file.write(file_path, arcname.as_posix())

        state_dict = torch.load(tmp_path, map_location="cpu", weights_only=False)
        return state_dict if isinstance(state_dict, dict) else state_dict.state_dict()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def build_timm_model(state_dict: Dict[str, torch.Tensor], candidates: list[str], num_classes: int) -> torch.nn.Module:
    for model_name in candidates:
        model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        try:
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            model.to(DEVICE)
            return model
        except RuntimeError:
            continue
    raise RuntimeError(f"Could not match state dict to candidates: {', '.join(candidates)}")


def _final_classifier_weight_key(state_dict: Dict[str, torch.Tensor]) -> str:
    """Return state_dict key for the last Linear layer in torchvision `model.classifier`."""
    if "classifier.weight" in state_dict and isinstance(state_dict["classifier.weight"], torch.Tensor):
        return "classifier.weight"

    keyed: list[tuple[int, str]] = []
    for key, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            continue
        parts = key.split(".")
        if len(parts) < 3 or parts[0] != "classifier" or parts[-1] != "weight":
            continue
        middle = parts[1]
        if middle.isdigit():
            keyed.append((int(middle), key))

    if not keyed:
        raise KeyError(
            "Could not find classifier weight key in checkpoint "
            "(expected `classifier.weight` or `classifier.N.weight`)."
        )
    return max(keyed, key=lambda item: item[0])[1]


def resize_torchvision_classifier_head(model: torch.nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """
    Match final classification layer to fine-tuned checkpoints.
    torchvision ImageNet defaults use 1000 classes; pneumonia weights use 2 (or 1 logit).
    """
    weight_key = _final_classifier_weight_key(state_dict)
    num_classes = int(state_dict[weight_key].shape[0])
    clf = getattr(model, "classifier", None)

    if isinstance(clf, nn.Linear):
        in_features = clf.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return

    if isinstance(clf, nn.Sequential):
        lin_idx = None
        lin_mod: nn.Linear | None = None
        for i, layer in enumerate(clf):
            if isinstance(layer, nn.Linear):
                lin_idx = i
                lin_mod = layer
        if lin_idx is None or lin_mod is None:
            raise RuntimeError("Could not locate Linear layer in torchvision Sequential classifier.")

        clf[lin_idx] = nn.Linear(lin_mod.in_features, num_classes)
        model.classifier = clf
        return

    raise RuntimeError(f"Unsupported classifier type on torchvision model: {type(clf)}")


def build_torchvision_model(
    state_dict: Dict[str, torch.Tensor],
    builders: list[Tuple[str, Any]],
) -> torch.nn.Module:
    for model_name, builder in builders:
        model = builder(weights=None)
        try:
            resize_torchvision_classifier_head(model, state_dict)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            model.to(DEVICE)
            return model
        except RuntimeError:
            continue
    raise RuntimeError(
        "Could not match state dict to torchvision candidates: "
        + ", ".join(name for name, _ in builders)
    )


def load_models() -> Dict[str, Any]:
    densenet_state = load_torch_archive(MODEL_PATHS["densenet"])
    efficientnet_state = load_torch_archive(MODEL_PATHS["efficientnet"])
    vit_state = load_torch_archive(MODEL_PATHS["vit"])
    ensemble_model = joblib.load(MODEL_PATHS["ensemble"])

    models = {
        "densenet": build_torchvision_model(
            densenet_state,
            [("densenet121", tv_models.densenet121)],
        ),
        "efficientnet": build_torchvision_model(
            efficientnet_state,
            [
                ("efficientnet_b0", tv_models.efficientnet_b0),
                ("efficientnet_b1", tv_models.efficientnet_b1),
                ("efficientnet_b2", tv_models.efficientnet_b2),
                ("efficientnet_b3", tv_models.efficientnet_b3),
            ],
        ),
        "vit": build_timm_model(
            vit_state,
            ["vit_base_patch16_224", "deit_base_patch16_224"],
            num_classes=2,
        ),
        "ensemble": ensemble_model,
    }
    return models


models = load_models()

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")


def preprocess_image(image_path: Path) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    return torch.from_numpy(arr).to(DEVICE)


def model_probability(model_name: str, image_tensor: torch.Tensor) -> float:
    model = models[model_name]
    with torch.no_grad():
        logits = model(image_tensor)
        if model_name == "efficientnet":
            prob = torch.sigmoid(logits).squeeze().item()
        else:
            prob = torch.softmax(logits, dim=1)[0, 1].item()
    return float(prob)


def interpret_prediction(prob_pneumonia: float) -> Tuple[str, float, str]:
    """
    Map model output probability to label and severity description.
    - prob close to 1 -> pneumonia, high severity
    - prob close to 0 -> normal
    """
    severity_score = float(prob_pneumonia)
    if severity_score >= 0.9:
        severity_text = "Very severe"
    elif severity_score >= 0.7:
        severity_text = "Severe"
    elif severity_score >= 0.4:
        severity_text = "Moderate"
    else:
        severity_text = "Mild / Normal"

    label = "Pneumonia" if severity_score >= 0.5 else "Normal"
    return label, severity_score, severity_text


def clinical_ai_recommendation(prediction: str) -> Tuple[str, str]:
    """
    Non-diagnostic follow-up wording for the result page.
    Primary line is fixed; detail varies slightly by predicted class.
    """
    main = "Consult a radiologist for clinical confirmation."
    if prediction == "Pneumonia":
        detail = (
            "This output reflects automated pattern recognition only—not a substitute for a formal imaging read. "
            "Correlate with symptoms, examination, and laboratory data; escalate per local clinical protocol when appropriate."
        )
    else:
        detail = (
            "A lower-risk automated score does not exclude disease. "
            "If symptoms persist, worsen, or risk factors apply, seek timely clinical assessment."
        )
    return main, detail


def build_gradcam_rows(
    save_path: Path,
    image_tensor: torch.Tensor,
    image_stem: str,
) -> list[Dict[str, Any]]:
    """Grad-CAM overlays for each deep model (not the sklearn ensemble)."""
    rows: list[Dict[str, Any]] = []
    for key, label in (
        ("densenet", "DenseNet"),
        ("efficientnet", "EfficientNet"),
        ("vit", "Vision Transformer (ViT)"),
    ):
        out_name = f"{image_stem}_gradcam_{key}.png"
        out_file = UPLOAD_FOLDER / out_name
        result_path = compute_gradcam_overlay(
            models[key],
            key,
            image_tensor,
            save_path,
            out_file,
            DEVICE,
        )
        if result_path is not None:
            rows.append({"name": label, "filename": out_name})
    return rows


def build_model_rows(probs: Dict[str, float]) -> list[Dict[str, Any]]:
    return [
        {
            "name": "DenseNet",
            "probability": probs["densenet"],
            "label": "Pneumonia" if probs["densenet"] >= 0.5 else "Normal",
        },
        {
            "name": "EfficientNet",
            "probability": probs["efficientnet"],
            "label": "Pneumonia" if probs["efficientnet"] >= 0.5 else "Normal",
        },
        {
            "name": "Vision Transformer (ViT)",
            "probability": probs["vit"],
            "label": "Pneumonia" if probs["vit"] >= 0.5 else "Normal",
        },
        {
            "name": "Ensemble (Logistic Regression)",
            "probability": probs["ensemble"],
            "label": "Pneumonia" if probs["ensemble"] >= 0.5 else "Normal",
        },
    ]


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "image" not in request.files:
            flash("No image file part in the request.")
            return redirect(request.url)

        file = request.files["image"]
        patient_notes = request.form.get("notes", "").strip()

        if file.filename == "":
            flash("No selected file.")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            save_path = UPLOAD_FOLDER / filename
            file.save(save_path)
            image_filename = filename

            image_tensor = preprocess_image(save_path)
            densenet_prob = model_probability("densenet", image_tensor)
            efficientnet_prob = model_probability("efficientnet", image_tensor)
            vit_prob = model_probability("vit", image_tensor)
            ensemble_input = np.array([[densenet_prob, efficientnet_prob, vit_prob]])
            ensemble_prob = float(models["ensemble"].predict_proba(ensemble_input)[0][1])

            model_probs = {
                "densenet": densenet_prob,
                "efficientnet": efficientnet_prob,
                "vit": vit_prob,
                "ensemble": ensemble_prob,
            }

            prediction, severity_score, severity_text = interpret_prediction(ensemble_prob)
            rec_main, rec_detail = clinical_ai_recommendation(prediction)
            model_rows = build_model_rows(model_probs)
            image_stem = Path(filename).stem
            gradcam_rows = build_gradcam_rows(save_path, image_tensor, image_stem)

            session["result"] = {
                "prediction": prediction,
                "severity_score": severity_score,
                "severity_text": severity_text,
                "ai_recommendation_main": rec_main,
                "ai_recommendation_detail": rec_detail,
                "model_rows": model_rows,
                "patient_notes": patient_notes,
                "image_filename": image_filename,
                "gradcam_rows": gradcam_rows,
            }
            return redirect(url_for("result"))
        else:
            flash("File type not allowed. Please upload PNG or JPG.")
            return redirect(request.url)

    return render_template("index.html")


def _winner_row(rows: List[Dict[str, Any]], metric_key: str) -> Dict[str, Any]:
    """Highest metric; ties broken deterministically by model id."""
    return max(rows, key=lambda r: (float(r[metric_key]), str(r.get("id", ""))))


def _metric_spread(row: Dict[str, Any]) -> float:
    """Lower population stdev = metrics agree more (more balanced profile)."""
    vals = [float(row["accuracy"]), float(row["precision"]), float(row["recall"]), float(row["f1"])]
    if len(vals) < 2:
        return 0.0
    return float(statistics.pstdev(vals))


def _metric_highlights(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Best accuracy, best recall, and most balanced (lowest spread across the four scores)."""
    if not rows:
        return {}
    acc_row = _winner_row(rows, "accuracy")
    rec_row = _winner_row(rows, "recall")
    bal_row = min(rows, key=lambda r: (_metric_spread(r), str(r.get("id", ""))))
    return {
        "best_accuracy": {
            "name": str(acc_row["name"]),
            "id": str(acc_row["id"]),
            "value": float(acc_row["accuracy"]),
        },
        "best_recall": {
            "name": str(rec_row["name"]),
            "id": str(rec_row["id"]),
            "value": float(rec_row["recall"]),
        },
        "most_balanced": {
            "name": str(bal_row["name"]),
            "id": str(bal_row["id"]),
            "spread": _metric_spread(bal_row),
            "hint": "Tightest agreement across accuracy, precision, recall, and F1 (lowest std. dev.)",
        },
    }


def enrich_metrics_with_highlights(metrics: Dict[str, Any]) -> Dict[str, Any]:
    rows = metrics.get("models_comparison")
    if not rows:
        return metrics
    out = dict(metrics)
    out["highlights"] = _metric_highlights(rows)
    return out


@app.route("/performance")
def performance():
    metrics: Dict[str, Any] | None = None
    metrics_error: str | None = None
    if METRICS_JSON_PATH.exists():
        try:
            metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            metrics_error = "Could not read static/model_metrics.json."
    else:
        metrics_error = (
            "Missing static/model_metrics.json. Run python evaluate_test_set.py "
            "after adding the dataset, or restore the default metrics file."
        )
    if metrics is not None:
        metrics = enrich_metrics_with_highlights(metrics)
    return render_template("performance.html", metrics=metrics, metrics_error=metrics_error)


@app.route("/result")
def result():
    result_data = session.get("result")
    if result_data is None:
        return redirect(url_for("index"))
    result_data.setdefault(
        "ai_recommendation_main",
        "Consult a radiologist for clinical confirmation.",
    )
    result_data.setdefault(
        "ai_recommendation_detail",
        "This automated assessment is not a medical diagnosis. Follow local standards of care.",
    )
    return render_template("result.html", **result_data)


@app.route("/download-report")
def download_report():
    if build_analysis_pdf is None:
        flash("PDF export is unavailable (install reportlab: pip install reportlab).")
        return redirect(url_for("index"))
    result_data = session.get("result")
    if not result_data or not result_data.get("image_filename"):
        flash("No analysis to export. Run an analysis first, then download from the result page.")
        return redirect(url_for("index"))
    result_data.setdefault(
        "ai_recommendation_main",
        "Consult a radiologist for clinical confirmation.",
    )
    result_data.setdefault(
        "ai_recommendation_detail",
        "This automated assessment is not a medical diagnosis. Follow local standards of care.",
    )
    main_img = UPLOAD_FOLDER / str(result_data["image_filename"])
    if not main_img.is_file():
        flash("The uploaded image is no longer available; cannot build the PDF.")
        return redirect(url_for("index"))
    try:
        pdf_buf: BytesIO = build_analysis_pdf(result_data, UPLOAD_FOLDER)
    except Exception:
        flash("Could not generate the PDF. Please try again or run a new analysis.")
        return redirect(url_for("result"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    fname = f"pneumonia_analysis_report_{stamp}.pdf"
    return send_file(
        pdf_buf,
        as_attachment=True,
        download_name=fname,
        mimetype="application/pdf",
    )


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)

