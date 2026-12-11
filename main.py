"""
main.py: inference API for the Plant Disease App (owner: Solorio)

Endpoints:
    GET  /                 health check (also wakes a sleeping server)
    GET  /crops            the four crops, and whether each one's model is available
    POST /predict/{crop}   upload a leaf photo, get the top 3 classes with confidence

Models: models/<crop>.pth (weights saved by train.py) and models/<crop>_classes.json
(class names in label order). Each crop loads the first time it's asked for, then stays in memory.
Images go through data.get_eval_transform(), exactly like val/test. Runs on CPU.

Run locally:
    uvicorn main:app --reload
    then open http://127.0.0.1:8000/docs to try the endpoints

Settings you can change without editing code (environment variables):
    MODELS_DIR        folder with the .pth/.json files (default: models/ next to this file)
    ALLOWED_ORIGINS   comma-separated sites allowed to call the API (add the Vercel URL here)
"""

from __future__ import annotations

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision.models import resnet18

from data import get_eval_transform

CROPS = ("apple", "corn", "grape", "tomato")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parent / "models"))
MAX_UPLOAD_MB = 5
TOP_K = 3

# Below this confidence the answer is "not sure". 60% for now; set per crop once Vedant reports
# how confident each final model is on right vs wrong validation predictions.
THRESHOLDS = {"apple": 0.60, "corn": 0.60, "grape": 0.60, "tomato": 0.60}
NOT_SURE_MESSAGE = (
    "Not sure. The model isn't confident about this photo. "
    "Ask an expert, like your local UC Cooperative Extension office."
)

DEFAULT_ORIGINS = ["http://localhost:5500", "http://127.0.0.1:5500"]  # the local demo page
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]

Image.MAX_IMAGE_PIXELS = 40_000_000  # refuse absurdly large images (about 40 megapixels)
TRANSFORM = get_eval_transform()

app = FastAPI(title="Plant Disease App API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=DEFAULT_ORIGINS + ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- models

def _model_files(crop: str) -> tuple[Path, Path]:
    return MODELS_DIR / f"{crop}.pth", MODELS_DIR / f"{crop}_classes.json"


@lru_cache(maxsize=None)
def load_model(crop: str):
    """Rebuild ResNet18 with this crop's number of classes and load its trained weights.
    Raises FileNotFoundError if the model files aren't there (that result isn't cached)."""
    weights_path, classes_path = _model_files(crop)
    if not weights_path.exists() or not classes_path.exists():
        raise FileNotFoundError(f"No model files for {crop} in {MODELS_DIR}")
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, classes


def pretty_name(class_name: str) -> str:
    """'Corn_(maize)___Common_rust_' -> 'Common rust'; '..._healthy' -> 'Healthy'."""
    disease = class_name.split("___")[-1].replace("_", " ").strip()
    return disease[:1].upper() + disease[1:]


# ---------------------------------------------------------------- endpoints

@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/crops")
def list_crops():
    return {
        "crops": [
            {"name": crop, "available": all(p.exists() for p in _model_files(crop)),
             "threshold": THRESHOLDS[crop]}
            for crop in CROPS
        ]
    }


@app.post("/predict/{crop}")
def predict(crop: str, file: UploadFile = File(...)):
    crop = crop.lower()
    if crop not in CROPS:
        raise HTTPException(404, f"Unknown crop '{crop}'. Choose one of: {', '.join(CROPS)}.")

    limit = MAX_UPLOAD_MB * 1024 * 1024
    raw = file.file.read(limit + 1)
    if not raw:
        raise HTTPException(400, "The file is empty.")
    if len(raw) > limit:
        raise HTTPException(413, f"The file is too large. The limit is {MAX_UPLOAD_MB} MB.")

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()  # decode fully now, so broken files fail here
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(415, "That file isn't an image we can read. Try a JPG or PNG photo.")
    image = ImageOps.exif_transpose(image).convert("RGB")  # fix phone-photo rotation

    try:
        model, classes = load_model(crop)
    except FileNotFoundError:
        raise HTTPException(503, f"The {crop} model isn't available yet.")

    with torch.inference_mode():
        probs = torch.softmax(model(TRANSFORM(image).unsqueeze(0)), dim=1)[0]
    top = torch.topk(probs, k=min(TOP_K, len(classes)))
    predictions = [
        {"class": classes[i], "label": pretty_name(classes[i]), "confidence": round(p, 4)}
        for p, i in zip(top.values.tolist(), top.indices.tolist())
    ]
    sure = predictions[0]["confidence"] >= THRESHOLDS[crop]
    return {
        "crop": crop,
        "predictions": predictions,
        "sure": sure,
        "threshold": THRESHOLDS[crop],
        "message": None if sure else NOT_SURE_MESSAGE,
    }
