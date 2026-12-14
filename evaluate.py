"""Парные предсказания на всей валидационной части Imagenette."""
import csv
import numpy as np
from runtime import DATA, IDS, OUT, images, predict, preprocess, save_csv, session

MODELS = ("fp32", "channel", "tensor", "signed")


def evaluate(items, filename):
    models = {n: session(n) for n in MODELS}
    rows = []
    for path, label in items:
        # Один и тот же тензор подаётся всем моделям. Голову не обрезаем:
        # сохраняем оба варианта top-1, чтобы проверить эффект маски классов.
        x = preprocess(path)
        row = dict(path=path.relative_to(DATA).as_posix(), label=label, target1000=IDS[label])
        for name, model in models.items():
            logits = predict(model, x)
            assert logits.shape == (1000,) and np.isfinite(logits).all()
            row[name] = int(logits[IDS].argmax())
            row[name + "_1000"] = int(logits.argmax())
        rows.append(row)
        if len(rows) % 500 == 0:
            print(len(rows), flush=True)
    save_csv(filename, rows)
    for name in MODELS:
        print(name, sum(r[name] == r["label"] for r in rows))


def audit():
    # Imagenette заново разбит на train/val. Для контроля пересечения с
    # предобучением берём исходный ILSVRC val из обеих папок без калибровки.
    with (OUT / "calibration.csv").open(encoding="utf-8") as f:
        used = {r["path"] for r in csv.DictReader(f)}
    items = [(p, y) for p, y in images("val") + images("train")
             if p.name.startswith("ILSVRC2012_val_") and p.relative_to(DATA).as_posix() not in used]
    assert len(items) == 490
    evaluate(items, "ilsvrc.csv")


if __name__ == "__main__":
    evaluate(images("val"), "predictions.csv")
    audit()
