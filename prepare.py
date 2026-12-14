"""Загрузка проверенных исходных данных и экспорт неизменённой ResNet-18."""
import hashlib
import tarfile
import urllib.request

import numpy as np
import onnx
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

from runtime import CACHE, DATA, CLASSES, images, preprocess, session, predict, save_json


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, expected):
    target = CACHE / url.split("/")[-1]
    if not target.exists():
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if digest(tmp) != expected:
            raise ValueError(f"Bad download: {url}")
        tmp.replace(target)
    if digest(target) != expected:
        raise ValueError(f"Wrong SHA256: {target}")
    return target


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    weights = ResNet18_Weights.IMAGENET1K_V1
    checkpoint = fetch(weights.url,
                       "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
    archive = fetch("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
                    "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5")
    if not (DATA / ".ready").exists():
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
        images("val")
        images("train")
        (DATA / ".ready").touch()
    for index, name in CLASSES.values():
        assert weights.meta["categories"][index] == name

    net = resnet18(weights=None)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.eval()
    path = CACHE / "fp32.onnx"
    # Фиксированный размер для одного запроса. Экспорт сворачивает Conv + BN.
    torch.onnx.export(net, torch.zeros(1, 3, 224, 224), str(path), dynamo=False,
                      opset_version=17, input_names=["image"], output_names=["logits"])
    onnx.checker.check_model(str(path))
    model = session("fp32")
    errors = []
    # По одному train-примеру из каждой категории, без обращения к ответам val.
    for folder in CLASSES:
        p = sorted((DATA / "train" / folder).glob("*.JPEG"))[0]
        with Image.open(p) as im:
            ref = weights.transforms()(im.convert("RGB")).unsqueeze(0)
        x = preprocess(p)
        np.testing.assert_allclose(x, ref.numpy(), atol=1e-6)
        with torch.no_grad():
            y = net(ref).numpy()[0]
        z = predict(model, x)
        errors.append(float(np.abs(y - z).max()))
        np.testing.assert_allclose(y, z, atol=1e-4, rtol=1e-5)
    info = dict(onnx_sha256=digest(path), archive_sha256=digest(archive),
                checkpoint_sha256=digest(checkpoint), max_logit_errors=errors)
    save_json("export.json", info)
    print(info)


if __name__ == "__main__":
    main()
