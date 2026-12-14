"""Каждый замер модели запускается в новом процессе с одной сессией ORT."""
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

import psutil

from evaluate import MODELS
from runtime import (CACHE, DATA, IDS, SEED, environment, images, predict,
                     preprocess, save_csv, save_json, session)


def worker(name, repeat):
    sample = random.Random(SEED + repeat).sample(images("val"), 130)
    proc = psutil.Process()
    warm = [preprocess(p) for p, _ in sample[:30]]
    before = proc.memory_info().rss
    model = session(name)
    for x in warm:
        predict(model, x)
    after = proc.memory_info().rss
    rows = []
    for path, _ in sample[30:]:
        # Входы последовательно читаются с диска (возможен системный кэш).
        # Замер модели вложен в измерение всего локального пути JPEG → метка.
        start = perf_counter_ns()
        x = preprocess(path)
        ready = perf_counter_ns()
        logits = predict(model, x)
        done = perf_counter_ns()
        label = int(logits[IDS].argmax())
        end = perf_counter_ns()
        rows.append(dict(model=name, repeat=repeat, path=path.relative_to(DATA).as_posix(),
                         label=label, model_ms=(done-ready)/1e6, total_ms=(end-start)/1e6))
    memory = dict(model=name, repeat=repeat, before_bytes=before, warm_bytes=after,
                  delta_bytes=after-before, peak_bytes=getattr(proc.memory_info(), "peak_wset", None))
    print(json.dumps([rows, memory]))


def kernels(name):
    # Профилирование отдельно от latency. Считаем реально запущенные ядра
    # оптимизированной сессии, поскольку наличие QDQ ещё не гарантирует INT8.
    model = session(name, profile=True)
    predict(model, preprocess(images("val")[0][0]))
    trace = Path(model.end_profiling())
    events = json.loads(trace.read_text(encoding="utf-8"))
    trace.unlink()
    return dict(Counter(e["args"]["op_name"] for e in events
                        if e["name"].endswith("_kernel_time")))


def main():
    timings, memory = [], []
    # Циклическая перестановка даёт каждому варианту каждую позицию один раз.
    for i in range(len(MODELS)):
        for name in MODELS[i:] + MODELS[:i]:
            result = subprocess.check_output([sys.executable, __file__, name, str(i)], text=True)
            rows, ram = json.loads(result)
            timings.extend(rows)
            memory.append(ram)
            print(i, name, flush=True)
    save_csv("timings.csv", timings)
    save_csv("memory.csv", memory)
    save_json("kernels.json", {n: kernels(n) for n in MODELS})
    save_json("environment.json", environment())
    save_json("sizes.json", {n: (CACHE / f"{n}.onnx").stat().st_size for n in MODELS})


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        main()
