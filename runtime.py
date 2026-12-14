"""Единая предобработка, сессия CPU и формат результатов."""
import csv
import json
import os
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import onnxruntime as ort
from PIL import Image

CACHE = Path(os.getenv("RESNET_CACHE", "cache"))
DATA = CACHE / "imagenette2-160"
OUT = Path("results")
OUT.mkdir(exist_ok=True)
SEED = 42
# Порядок классов соответствует лексикографической сортировке каталогов.
CLASSES = {
    "n01440764": (0, "tench"), "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"), "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"), "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"), "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"), "n03888257": (701, "parachute"),
}
IDS = np.array([v[0] for v in CLASSES.values()])
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def images(split):
    rows = [(p, i) for i, folder in enumerate(CLASSES)
            for p in sorted((DATA / split / folder).glob("*.JPEG"))]
    assert len(rows) == {"train": 9469, "val": 3925}[split], "Run prepare.py"
    return rows


def preprocess(path):
    # Повторяем ResNet18_Weights.IMAGENET1K_V1 без импорта torch в процесс замеров.
    with Image.open(path) as src:
        im = src.convert("RGB")
    w, h = im.size
    w, h = 256 * w // min(w, h), 256 * h // min(w, h)
    im = im.resize((w, h), Image.Resampling.BILINEAR)
    x, y = round((w - 224) / 2), round((h - 224) / 2)
    a = np.asarray(im.crop((x, y, x + 224, y + 224)), dtype=np.float32)
    a = (a / 255 - MEAN) / STD
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def session(name, profile=False):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opt.enable_profiling = profile
    if profile:
        opt.profile_file_prefix = str(CACHE / "trace")
    return ort.InferenceSession(str(CACHE / f"{name}.onnx"), opt,
                                providers=["CPUExecutionProvider"])


def predict(model, x):
    return model.run(None, {"image": x})[0][0]


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")


def environment():
    import psutil
    return dict(os=platform.platform(), cpu=platform.processor(),
                cores=psutil.cpu_count(logical=False), ram_bytes=psutil.virtual_memory().total,
                python=platform.python_version(), versions={
                    pkg: version(pkg) for pkg in ("numpy", "onnx", "onnxruntime", "torch",
                                                   "torchvision", "Pillow", "psutil")})
