"""
Make placeholder model files so the API can run before the real models arrive.

    python scripts/make_placeholder_model.py corn

Writes models/<crop>.pth (random weights, same format train.py saves) and
models/<crop>_classes.json. Predictions are random, so expect "not sure" most of the time.
When the real files arrive, copy them over these; no code changes needed.
Skips a crop if its files already exist, so it never overwrites a real model.
"""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

CLASSES = {
    "apple": ["Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy"],
    "corn": [
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___healthy",
    ],
    "grape": [
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Grape___healthy",
    ],
    "tomato": [
        "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
        "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
    ],
}
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def make(crop: str) -> None:
    weights_path = MODELS_DIR / f"{crop}.pth"
    classes_path = MODELS_DIR / f"{crop}_classes.json"
    if weights_path.exists() or classes_path.exists():
        print(f"{crop}: model files already exist, leaving them alone")
        return
    classes = CLASSES[crop]
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    classes_path.write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    print(f"{crop}: wrote placeholder {weights_path.name} and {classes_path.name}")


if __name__ == "__main__":
    crops = sys.argv[1:] or ["corn"]
    for c in crops:
        if c not in CLASSES:
            sys.exit(f"Unknown crop '{c}'. Choose from: {', '.join(CLASSES)}")
        make(c)
