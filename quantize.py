"""Статическая квантизация. Набор val здесь не используется."""
import hashlib
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from runtime import CACHE, DATA, SEED, CLASSES, images, preprocess, save_csv, save_json


class Reader(CalibrationDataReader):
    def __init__(self, paths):
        self.items = iter(paths)

    def get_next(self):
        # ORT считывает тензоры по одному, чтобы не держать весь набор в памяти.
        path = next(self.items, None)
        return None if path is None else {"image": preprocess(path)}


def main():
    # 1. Одинаковая стратифицированная выборка для трёх вариантов PTQ.
    rng = random.Random(SEED)
    train = images("train")
    paths = []
    for label in range(len(CLASSES)):
        paths.extend(rng.sample([p for p, y in train if y == label], 25))
    assert len(set(paths)) == 250
    save_csv("calibration.csv", [dict(path=p.relative_to(DATA).as_posix()) for p in paths])

    # 2. Проставляем формы промежуточных тензоров. BN уже свёрнут при экспорте.
    # В ONNX 1.17 под Windows infer_shapes_path чувствителен к кириллице.
    # Сохраняем промежуточный граф в системном временном каталоге.
    with TemporaryDirectory() as tmp:
        convert(paths, Path(tmp) / "shapes.onnx")


def convert(paths, source):
    quant_pre_process(str(CACHE / "fp32.onnx"), str(source), skip_optimization=True,
                      skip_symbolic_shape=True)
    stats = {}
    for name, per_channel in [("channel", True), ("tensor", False), ("signed", True)]:
        # 3. MinMax оценивает диапазоны активаций на train. Веса симметричны,
        # активации асимметричны. Контрольные варианты меняют по одному фактору.
        activation = QuantType.QInt8 if name == "signed" else QuantType.QUInt8
        target = CACHE / f"{name}.onnx"
        quantize_static(
            str(source), str(target), Reader(paths),
            quant_format=QuantFormat.QDQ, activation_type=activation,
            weight_type=QuantType.QInt8, per_channel=per_channel, reduce_range=False,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv", "Gemm", "Add", "Relu", "MaxPool", "GlobalAveragePool"],
            extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
        )

        # 4. Проверяем типы весов и количество коэффициентов масштаба каждой свёртки.
        model = onnx.load(target)
        onnx.checker.check_model(model)
        params = {w.name: w for w in model.graph.initializer}
        producers = {y: n for n in model.graph.node for y in n.output}
        scales = []
        for node in model.graph.node:
            if node.op_type != "Conv":
                continue
            dq = producers[node.input[1]]
            assert dq.op_type == "DequantizeLinear"
            weight, scale = (params[key] for key in dq.input[:2])
            assert weight.data_type == onnx.TensorProto.INT8
            count = onnx.numpy_helper.to_array(scale).size
            assert count == (weight.dims[0] if per_channel else 1)
            scales.append(int(count))
        assert len(scales) == 20
        stats[name] = dict(conv_scales=scales, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        print(name, stats[name], flush=True)
    save_json("quantization.json", stats)


if __name__ == "__main__":
    main()
