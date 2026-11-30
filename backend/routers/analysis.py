import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.config import RESULTS_DIR, UPLOAD_DIR
from backend.schemas import CombinedAnalysisResponse, SingleAnalysisResponse
from backend.services.forensics_service import (
    run_combined_analysis,
    run_ela_analysis,
    run_frequency_analysis,
    run_noise_analysis,
    run_unet_segmentation,
)
from backend.services.validation import validate_image_file


router = APIRouter()

HISTORY_FILE = RESULTS_DIR / "analysis_history.json"

PROJECT_DIR = RESULTS_DIR.parent.parent
EVALUATION_FILE = (
    PROJECT_DIR / "outputs" / "phase5_experiments" / "experiment_comparison.csv"
)


def _read_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(record):
    history = _read_history()
    history.insert(0, record)

    temp_file = HISTORY_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    temp_file.replace(HISTORY_FILE)


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    content = await file.read()

    try:
        ext, (width, height) = validate_image_file(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    file_id = f"{uuid.uuid4().hex}{ext}"
    saved_path = UPLOAD_DIR / file_id
    saved_path.write_bytes(content)

    return {
        "file_id": file_id,
        "original_filename": file.filename,
        "width": width,
        "height": height,
        "size_bytes": len(content),
        "saved_path": str(
            saved_path.relative_to(UPLOAD_DIR.parent.parent)
        ),
    }


@router.post("/analyze/ela/{file_id}", response_model=SingleAnalysisResponse)
def analyze_ela(file_id: str):
    try:
        return run_ela_analysis(file_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AttributeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"ELA analysis failed: {exc}"
        ) from exc


@router.post("/analyze/noise/{file_id}", response_model=SingleAnalysisResponse)
def analyze_noise(file_id: str):
    try:
        return run_noise_analysis(file_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AttributeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Noise analysis failed: {exc}"
        ) from exc


@router.post("/analyze/frequency/{file_id}", response_model=SingleAnalysisResponse)
def analyze_frequency(file_id: str):
    try:
        return run_frequency_analysis(file_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AttributeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Frequency analysis failed: {exc}"
        ) from exc


@router.post("/analyze/unet/{file_id}", response_model=SingleAnalysisResponse)
def analyze_unet(file_id: str, threshold: float = 0.3):
    try:
        return run_unet_segmentation(file_id, threshold=threshold)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AttributeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"U-Net segmentation failed: {exc}"
        ) from exc


@router.post("/analyze/combined/{file_id}", response_model=CombinedAnalysisResponse)
def analyze_combined(file_id: str):
    try:
        result = run_combined_analysis(file_id)

        record = {
            "job_id": result["job_id"],
            "file_id": file_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "spatial_frequency": result.get("spatial_frequency"),
            "combined_heatmap": result.get("combined_heatmap"),
            "details": result.get("details", {}),
        }

        _save_history(record)
        return result

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Combined analysis failed: {exc}"
        ) from exc


@router.get("/history")
def get_analysis_history():
    return {
        "count": len(_read_history()),
        "items": _read_history(),
    }


@router.get("/evaluation/summary")
def get_evaluation_summary():
    if not EVALUATION_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "Evaluation CSV not found. Expected file: "
                f"{EVALUATION_FILE}"
            )
        )

    required_columns = {
        "image",
        "experiment",
        "precision",
        "recall",
        "f1_score",
        "iou",
    }

    grouped = {}

    try:
        with EVALUATION_FILE.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames or not required_columns.issubset(
                set(reader.fieldnames)
            ):
                raise HTTPException(
                    status_code=422,
                    detail="Evaluation CSV is missing required columns."
                )

            for row in reader:
                method = row["experiment"]

                if method not in grouped:
                    grouped[method] = {
                        "precision": [],
                        "recall": [],
                        "f1_score": [],
                        "iou": [],
                    }

                for metric in ("precision", "recall", "f1_score", "iou"):
                    try:
                        value = float(row[metric])
                        if value == value:
                            grouped[method][metric].append(value)
                    except (TypeError, ValueError):
                        continue

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read evaluation CSV: {exc}"
        ) from exc

    methods = []

    for method, metrics in grouped.items():
        count = max(
            (len(values) for values in metrics.values()),
            default=0
        )

        methods.append({
            "method": method,
            "image_count": count,
            "precision": (
                sum(metrics["precision"]) / len(metrics["precision"])
                if metrics["precision"] else 0
            ),
            "recall": (
                sum(metrics["recall"]) / len(metrics["recall"])
                if metrics["recall"] else 0
            ),
            "f1_score": (
                sum(metrics["f1_score"]) / len(metrics["f1_score"])
                if metrics["f1_score"] else 0
            ),
            "iou": (
                sum(metrics["iou"]) / len(metrics["iou"])
                if metrics["iou"] else 0
            ),
        })

    return {
        "source": "experiment_comparison.csv",
        "evaluation_type": "CASIA2 dataset pixel-level metrics",
        "methods": methods,
    }