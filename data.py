"""
data.py: PlantVillage data pipeline (owner: Solorio)

Loads PlantVillage, filters to one crop using configs/<crop>.yaml, applies transforms and
augmentation, and returns train/val/test loaders plus the class names.

Output, so train.py can use it:

get_dataloaders(crop, batch_size=None) -> dict with:
    "train":        DataLoader   # augmented, shuffled
    "val":          DataLoader   # no augmentation, not shuffled
    "test":         DataLoader   # no augmentation, not shuffled
    "class_names":  list[str]    # ordered; index i is label i
    "class_counts": list[int]    # training images per class, same order

Notes (details that keep data.py and train.py in sync):
    - Each batch is (images, labels). images: float tensor [batch, 3, 224, 224],
      ImageNet-normalized (mean 0.485, 0.456, 0.406; std 0.229, 0.224, 0.225).
      labels: long tensor [batch].
    - Uses the official train/test split. Val is carved out of train, grouped by leaf_id,
      so photos of the same leaf stay on one side.
    - class_names are built with sorted() so label numbers never change between runs.
    - get_eval_transform() (resize + normalize, no augmentation) is exactly what val/test use,
      so the demo app can preprocess photos the same way.
    - batch_size=None means "use the batch_size in configs/<crop>.yaml".

Setup: PlantVillage on Hugging Face uses a loading script, which datasets 4.x no longer runs:
    pip install "datasets==3.6.0" "huggingface_hub<1.0"

Quick check (terminal or Colab):
    python data.py apple
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
CROPS = ("apple", "corn", "grape", "tomato")

HF_DATASET = "mohanty/PlantVillage"
# The loading script has one config, "default", which is the color version of the images.
# _check_color() confirms that, since the dataset also ships grayscale and segmented copies.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Used when a YAML file leaves a setting out.
DEFAULTS = {
    "img_size": 224,
    "resize_to": 256,
    "val_frac": 0.15,
    "seed": 42,
    "batch_size": 32,
    "num_workers": 2,
    "augment": {
        "crop_scale": [0.6, 1.0],
        "hflip": True,
        "vflip": True,
        "rotation_deg": 20,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.1,
        "hue": 0.0,
    },
}


# ---------------------------------------------------------------- configs

def load_config(crop: str) -> dict:
    """Read configs/<crop>.yaml and return it as a dict (train.py can use this too)."""
    crop = crop.lower()
    path = CONFIG_DIR / f"{crop}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No config for '{crop}' at {path}. Crops: {', '.join(CROPS)}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("crop", crop)
    return cfg


def _data_settings(cfg: dict) -> dict:
    """The config's data: section, with DEFAULTS filled in for anything missing."""
    given = cfg.get("data") or {}
    data = {**DEFAULTS, **given}
    data["augment"] = {**DEFAULTS["augment"], **(given.get("augment") or {})}
    return data


# ---------------------------------------------------------------- transforms

def get_eval_transform(img_size: int = 224, resize_to: int = 256):
    """Resize, center crop, normalize. No augmentation. Used for val, test and the demo app."""
    return transforms.Compose([
        transforms.Resize(resize_to),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_train_transform(data: dict):
    """Random rotation, crop, flips and mild color changes. Training images only."""
    aug = data["augment"]
    steps = []
    if aug["rotation_deg"]:
        steps.append(transforms.RandomRotation(aug["rotation_deg"]))
    steps.append(transforms.RandomResizedCrop(data["img_size"], scale=tuple(aug["crop_scale"])))
    if aug["hflip"]:
        steps.append(transforms.RandomHorizontalFlip())
    if aug["vflip"]:
        steps.append(transforms.RandomVerticalFlip())
    steps += [
        transforms.ColorJitter(aug["brightness"], aug["contrast"], aug["saturation"], aug["hue"]),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


# ---------------------------------------------------------------- loading

@lru_cache(maxsize=1)
def _load_plantvillage():
    """Load the color version of PlantVillage (downloads ~2.2 GB the first time, then uses the cache).
    Returns a DatasetDict with "train" and "test" splits."""
    try:
        import datasets
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError('Install it first: pip install "datasets==3.6.0" "huggingface_hub<1.0"') from e
    if int(datasets.__version__.split(".")[0]) >= 4:
        raise RuntimeError(
            f"datasets {datasets.__version__} can't run PlantVillage's loading script "
            "(support was removed in 4.0).\n"
            'Fix: pip install "datasets==3.6.0" "huggingface_hub<1.0"   '
            "(in Colab, then Runtime > Restart session)"
        )
    from huggingface_hub import hf_hub_download

    # The repo's loading script is called plant_village.py. load_dataset("mohanty/PlantVillage") looks
    # for PlantVillage.py instead, misses it, and reads splits/*.txt as plain text (no images or labels).
    # So we download the script and run it directly.
    script = hf_hub_download(HF_DATASET, "plant_village.py", repo_type="dataset")
    ds = load_dataset(script, trust_remote_code=True)
    _check_color(ds)
    return ds


def _check_color(ds) -> None:
    """Stop if the dataset didn't load through its script, or if any image isn't from the color
    version (paths look like raw/color/<class>/<file>)."""
    for split_name, split in ds.items():
        missing = {"image", "image_path", "label", "leaf_id"} - set(split.column_names)
        if missing:
            raise ValueError(
                f"PlantVillage loaded without its loading script: {split_name} has columns "
                f"{split.column_names}, missing {sorted(missing)}."
            )
        not_color = [p for p in split["image_path"] if "/color/" not in p]
        if not_color:
            raise ValueError(
                f"Expected only color images, but {len(not_color)} {split_name} paths aren't, "
                f"e.g. {not_color[0]}"
            )


def _crop_rows(split, crop: str):
    """Row numbers in this split that belong to the crop, with their class names and leaf ids.
    Class names look like 'Apple___Apple_scab' or 'Corn_(maize)___Common_rust_', so the crop is the
    part before '___' and we match on how it starts ('corn' matches 'Corn_(maize)')."""
    all_names = split.features["label"].names
    want = crop.lower()
    rows, names, leaves = [], [], []
    for i, (label, leaf) in enumerate(zip(split["label"], split["leaf_id"])):
        name = all_names[label]
        if name.split("___")[0].lower().startswith(want):
            rows.append(i)
            names.append(name)
            leaves.append(str(leaf))
    if not rows:
        crops_found = sorted({n.split("___")[0] for n in all_names})
        raise ValueError(f"No images for crop '{crop}'. Crops in the dataset: {crops_found}")
    return rows, names, leaves


def _split_val(names, leaves, val_frac: float, seed: int):
    """Pick validation rows out of the training rows.
    Grouped by leaf_id: all photos of one leaf end up on the same side.
    Stratified by class: every class shows up in val, even small ones."""
    n_splits = max(2, round(1 / val_frac))  # 0.15 -> 7 folds -> about 14% in val
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_idx, val_idx = next(sgkf.split(np.zeros(len(names)), names, groups=leaves))
    return fit_idx, val_idx


class LeafDataset(Dataset):
    """Rows of a Hugging Face split, returned as (image tensor, label)."""

    def __init__(self, split, rows, labels, leaf_ids, transform):
        self.images = split.select_columns(["image"])  # only decode the image column
        self.rows = list(rows)
        self.labels = list(labels)
        self.leaf_ids = list(leaf_ids)  # kept for checks, not used in training
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = self.images[self.rows[i]]["image"].convert("RGB")
        return self.transform(img), self.labels[i]


# ---------------------------------------------------------------- main entry point

def get_dataloaders(crop: str, batch_size: int | None = None) -> dict:
    """Train/val/test DataLoaders for one crop, plus class names and training counts per class."""
    cfg = load_config(crop)
    data = _data_settings(cfg)
    bs = batch_size or data["batch_size"]
    ds = _load_plantvillage()

    tr_rows, tr_names, tr_leaves = _crop_rows(ds["train"], cfg["crop"])
    te_rows, te_names, te_leaves = _crop_rows(ds["test"], cfg["crop"])

    # Keep the official test split intact. Exclude every matching leaf from
    # the train pool before carving out validation, including repeat photos.
    overlap_ids = set(tr_leaves) & set(te_leaves)
    if overlap_ids:
        rows_before = len(tr_rows)
        keep = [i for i, leaf in enumerate(tr_leaves) if leaf not in overlap_ids]
        tr_rows = [tr_rows[i] for i in keep]
        tr_names = [tr_names[i] for i in keep]
        tr_leaves = [tr_leaves[i] for i in keep]
        print(f"{crop}: excluded {rows_before - len(keep)} training-pool images "
              f"across {len(overlap_ids)} leaves also in official test", flush=True)

    class_names = sorted(set(tr_names))
    unknown = set(te_names) - set(class_names)
    if unknown:
        raise ValueError(f"Test split has classes that train doesn't: {sorted(unknown)}")
    to_label = {name: i for i, name in enumerate(class_names)}

    fit_idx, val_idx = _split_val(tr_names, tr_leaves, data["val_frac"], data["seed"])

    def pick(idx):
        return ([tr_rows[i] for i in idx],
                [to_label[tr_names[i]] for i in idx],
                [tr_leaves[i] for i in idx])

    fit_rows, fit_labels, fit_leaves = pick(fit_idx)
    val_rows, val_labels, val_leaves = pick(val_idx)
    te_labels = [to_label[n] for n in te_names]

    overlap = set(fit_leaves) & set(val_leaves)
    assert not overlap, f"{len(overlap)} leaves are in both train and val"

    if (set(fit_leaves) | set(val_leaves)) & set(te_leaves):
        raise ValueError("Official test leaves overlap training or validation")

    counts = Counter(fit_labels)
    class_counts = [counts.get(i, 0) for i in range(len(class_names))]

    eval_tf = get_eval_transform(data["img_size"], data["resize_to"])
    train_ds = LeafDataset(ds["train"], fit_rows, fit_labels, fit_leaves, get_train_transform(data))
    val_ds = LeafDataset(ds["train"], val_rows, val_labels, val_leaves, eval_tf)
    test_ds = LeafDataset(ds["test"], te_rows, te_labels, te_leaves, eval_tf)

    common = dict(batch_size=bs, num_workers=data["num_workers"], pin_memory=torch.cuda.is_available())
    gen = torch.Generator().manual_seed(data["seed"])
    return {
        "train": DataLoader(train_ds, shuffle=True, generator=gen, **common),
        "val": DataLoader(val_ds, shuffle=False, **common),
        "test": DataLoader(test_ds, shuffle=False, **common),
        "class_names": class_names,
        "class_counts": class_counts,
    }


# ---------------------------------------------------------------- self-check: python data.py <crop>

def _check(crop: str) -> None:
    start = time.time()
    d = get_dataloaders(crop)
    splits = {k: d[k].dataset for k in ("train", "val", "test")}
    per = {k: Counter(s.labels) for k, s in splits.items()}

    print(f"\n{crop}: {len(d['class_names'])} classes  (loaded in {time.time() - start:.0f}s)")
    print(f"  {'label':<6}{'class':<52}{'train':>7}{'val':>7}{'test':>7}")
    for i, name in enumerate(d["class_names"]):
        print(f"  {i:<6}{name:<52}{per['train'][i]:>7}{per['val'][i]:>7}{per['test'][i]:>7}")
    print(f"  {'':<6}{'total':<52}" + "".join(f"{len(s):>7}" for s in splits.values()))

    images, labels = next(iter(d["train"]))
    print(f"\n  train batch: images {list(images.shape)} {images.dtype}, labels {list(labels.shape)} {labels.dtype}")
    print(f"  pixel range after normalizing: {images.min():.2f} to {images.max():.2f}")

    tr, va, te = (set(s.leaf_ids) for s in splits.values())
    print(f"  leaves shared train/val: {len(tr & va)}, train/test: {len(tr & te)}  (both should be 0)")
    all_ids = tr | va | te
    fallback = sum(1 for x in all_ids if x.startswith("fallback_"))
    print(f"  leaf ids with no leaf-map match (fallback_): {fallback} of {len(all_ids)}")
    print("  OK" if images.shape[1:] == (3, 224, 224) and labels.dtype == torch.long else "  CHECK SHAPES")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["apple"]:
        _check(c)
