"""Пересчёт итоговых таблиц и графиков по сохранённым CSV без моделей и JPEG."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from evaluate import MODELS
from runtime import OUT, SEED, CLASSES, IDS, save_csv


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci(delta):
    # Парный непараметрический bootstrap. Разности верности имеют три значения.
    # Мультиномиальный розыгрыш их частот эквивалентен выборке строк с возвращением.
    counts = np.bincount(delta + 1, minlength=3)
    samples = np.random.default_rng(SEED).multinomial(len(delta), counts / len(delta), 20000)
    return np.percentile(100 * (samples[:, 2] - samples[:, 0]) / len(delta), [2.5, 97.5])


def quality(data, n):
    y = np.array([int(r["label"]) for r in data])
    base = np.array([int(r["fp32"]) for r in data])
    pred = np.array([int(r[n]) for r in data])
    full = np.array([int(r[n + "_1000"]) for r in data])
    assert np.array_equal(IDS[y], [int(r["target1000"]) for r in data])
    delta = (pred == y).astype(int) - (base == y).astype(int)
    low, high = ci(delta)
    return dict(correct=int((pred == y).sum()), accuracy=100*np.mean(pred == y),
                top1_1000=100*np.mean(full == IDS[y]), changed=int((pred != base).sum()),
                gained=int((delta == 1).sum()), lost=int((delta == -1).sum()),
                delta_pp=100*np.mean(delta), low_pp=low, high_pp=high)


def main():
    dataset, audit, times, mem = map(read, ["predictions", "ilsvrc", "timings", "memory"])
    calib = {r["path"] for r in read("calibration")}
    assert len(calib) == 250
    for data, count in [(dataset, 3925), (audit, 490)]:
        keys = {r["path"] for r in data}
        assert len(data) == len(keys) == count and keys.isdisjoint(calib)
    assert all(r["path"].startswith("val/") for r in dataset)
    assert all("ILSVRC2012_val_" in r["path"] for r in audit)
    known = {r["path"]: r for r in dataset}
    sizes = json.loads((OUT / "sizes.json").read_text())
    summary, runs = [], []
    for n in MODELS:
        rows = [r for r in times if r["model"] == n]
        assert len(rows) == 400
        assert all(r["label"] == known[r["path"]][n] for r in rows)
        assert [(r["repeat"], r["path"]) for r in rows] == [
            (r["repeat"], r["path"]) for r in times if r["model"] == "fp32"]
        stats = dict(model=n, **quality(dataset, n), file_mib=sizes[n] / 2**20)
        for key in ("warm", "delta", "peak"):
            values = [float(r[key + "_bytes"]) for r in mem
                      if r["model"] == n and r[key + "_bytes"]]
            stats[key + "_mib"] = float(np.median(values))/2**20 if values else None
        for key in ("model", "total"):
            ms = np.array([float(r[key + "_ms"]) for r in rows])
            stats[key + "_p50"], stats[key + "_p95"] = np.percentile(ms, [50, 95])
            stats[key + "_mean"] = ms.mean()
            stats[key + "_ips"] = 1000/ms.mean()
        for i in range(4):
            part = [r for r in rows if int(r["repeat"]) == i]
            assert len(part) == 100
            runs.append(dict(model=n, repeat=i,
                             p50=np.median([float(r["model_ms"]) for r in part]),
                             p95_total=np.percentile([float(r["total_ms"]) for r in part], 95)))
        summary.append(stats)
    save_csv("summary.csv", summary)
    save_csv("runs.csv", runs)
    save_csv("audit.csv", [dict(model=n, **quality(audit, n)) for n in MODELS])
    classes = []
    for i, (_, label) in enumerate(CLASSES.values()):
        rows = [r for r in dataset if int(r["label"]) == i]
        classes.append(dict(label=label, count=len(rows), **{
            n: sum(r[n] == r["label"] for r in rows) for n in MODELS}))
    save_csv("classes.csv", classes)
    plot(summary)


def plot(summary):
    labels = ["FP32", "U8S8 · channel", "U8S8 · tensor", "S8S8 · channel"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    fig.subplots_adjust(left=.16, right=.97, top=.72, bottom=.22, wspace=.28)
    fig.text(.04, .88, "Задержка запроса и изменение точности относительно FP32",
             fontsize=16, weight="bold", color="#163047")
    colors = ["#36558c", "#087e78", "#6c9194", "#bc6a32"]
    for i, (row, color) in enumerate(zip(summary, colors)):
        t = row["total_p95"]
        left.barh(i, t, height=.54, color=color)
        left.text(t + .2, i, f"{t:.2f}", va="center", color=color, weight="bold")
        if i:
            right.plot([row["low_pp"], row["high_pp"]], [i, i], lw=2, color=color)
        right.scatter(row["delta_pp"], i, s=60, color=color, zorder=3)
    left.set_yticks(range(4), labels)
    left.invert_yaxis()
    left.set_xlim(0, max(r["total_p95"] for r in summary)*1.22)
    left.axvline(10, ls="--", color="#232932", lw=1.2)
    right.axvline(0, color="#232932", lw=1)
    right.axvline(-.5, ls="--", color="#232932", lw=1.2)
    left.set_title("JPEG → метка, p95 в мс", loc="left")
    right.set_title("Разность top-1, п. п. и 95% интервал", loc="left")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    fig.text(.04, .05, "Пунктир — границы допуска (10 мс и −0,5 п. п.). Интервалы получены парным бутстрэпом по 3 925 изображениям.",
             color="#425770", fontsize=10)
    fig.savefig(OUT / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
