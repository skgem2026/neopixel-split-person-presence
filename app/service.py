"""Model loading and the two halves of the split pipeline.

`Camera` is everything that would run on the IoT device: preprocessing, the first
stages of NeoPixelCNN, the bottleneck encoder and quantization, and packing into a
message. `EdgeServer` is everything on the server: unpacking, the decoder, the
remaining stages and the classifier, plus the full reference models.
"""
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import transforms as T

from . import codec
from .models import IMG_SIZE, NeoPixelCNN, SplitNeoPixel

CLASS_NAMES = ["no person", "person"]
MODEL_DIR = Path(os.environ.get("NEOPIXEL_MODEL_DIR", Path(__file__).resolve().parents[1] / "outputs" / "models"))
# Only for tests and UI work without trained weights: random weights, meaningless predictions.
ALLOW_RANDOM = os.environ.get("NEOPIXEL_ALLOW_RANDOM") == "1"

CAMERA_MMAC_PER_S = 100.0          # same assumptions as the notebook's latency model
LINKS = {"BLE (250 kbit/s)": 250e3, "Wi-Fi (10 Mbit/s)": 10e6}
CAMERA_MMACS = {1: 2.51, 2: 6.54, 3: 10.33, 4: 14.0}   # NeoPixelCNN MACs up to each split point (millions)
TF = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
FILE_RE = re.compile(r"^(?:ga_)?split(\d)_(?:(\d+)ch_)?(\d)bit$")


@dataclass
class SplitConfig:
    key: str
    label: str
    split: int
    channels: int
    bits: int
    model: SplitNeoPixel
    from_search: bool = False


def _load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def preprocess(img: Image.Image):
    """Center-crop to a square and resize to 96x96, as in the notebook."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG_SIZE, IMG_SIZE))
    return img, TF(img).unsqueeze(0)


def latency_ms(split, payload_bytes):
    compute = CAMERA_MMACS[split] / CAMERA_MMAC_PER_S * 1000
    return {name: round(compute + payload_bytes * 8 / bps * 1000, 2) for name, bps in LINKS.items()}


class Registry:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.random_weights = False
        base_path = self.model_dir / "neopixel_cnn.pt"
        self.base = NeoPixelCNN()
        if base_path.exists():
            _load(self.base, base_path)
        elif ALLOW_RANDOM:
            self.random_weights = True
            self.base.eval()
        else:
            raise FileNotFoundError(
                f"{base_path} not found. Download the trained models first (see app/README.md).")
        self.splits = {}
        for path in sorted(self.model_dir.glob("*split*_*bit.pt")):
            m = FILE_RE.match(path.stem)
            if not m:
                continue
            k, ch, bits = int(m.group(1)), int(m.group(2) or 8), int(m.group(3))
            ga = path.stem.startswith("ga_")
            key = path.stem
            label = f"Split after stage {k}, {ch} channels, {bits}-bit" + (" (chosen by the genetic algorithm)" if ga else "")
            self.splits[key] = SplitConfig(key, label, k, ch, bits, _load(SplitNeoPixel(self.base, k, bits, ch), path), ga)
        if not self.splits and self.random_weights:
            for k, bits in [(2, 4), (3, 2)]:
                key = f"split{k}_{bits}bit"
                self.splits[key] = SplitConfig(key, f"Split after stage {k}, 8 channels, {bits}-bit", k, 8, bits,
                                               SplitNeoPixel(self.base, k, bits).eval())
        if not self.splits:
            raise FileNotFoundError(f"No split models (split*_*bit.pt) in {self.model_dir}.")
        self.mobilenet = None
        mnet = self.model_dir / "mobilenetv2.pt"
        if mnet.exists():
            m = torchvision.models.mobilenet_v2()
            m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, 2))
            self.mobilenet = _load(m, mnet)

    def configs(self):
        out = []
        for c in self.splits.values():
            nbytes = c.model.payload_bytes()
            out.append(dict(key=c.key, label=c.label, split=c.split, channels=c.channels, bits=c.bits,
                            payload_bytes=nbytes, camera_mmacs=CAMERA_MMACS[c.split], from_search=c.from_search,
                            latency_ms=latency_ms(c.split, nbytes)))
        return sorted(out, key=lambda d: (not d["from_search"], d["split"], -d["bits"]))


class Camera:
    """The IoT camera: image in, compact message out."""

    def __init__(self, registry):
        self.registry = registry

    @torch.no_grad()
    def encode(self, img: Image.Image, key: str):
        cfg = self.registry.splits[key]
        small, x = preprocess(img)
        t0 = time.perf_counter()
        z = cfg.model.camera(x)[0].numpy()
        message = codec.pack(z, cfg.split, cfg.bits)
        return small, message, (time.perf_counter() - t0) * 1000


class EdgeServer:
    """The edge server: message in, prediction out."""

    def __init__(self, registry):
        self.registry = registry

    @torch.no_grad()
    def infer(self, message: bytes, key: str):
        cfg = self.registry.splits[key]
        z, split, bits = codec.unpack(message)
        if (split, bits, z.shape[0]) != (cfg.split, cfg.bits, cfg.channels):
            raise ValueError("message does not match the selected configuration")
        t0 = time.perf_counter()
        p = F.softmax(cfg.model.server(torch.from_numpy(z).unsqueeze(0)), 1)[0]
        return _probs(p), (time.perf_counter() - t0) * 1000

    @torch.no_grad()
    def reference(self, img: Image.Image):
        """Unsplit models on the full frame, for comparison."""
        _, x = preprocess(img)
        out = {"NeoPixelCNN (all on camera)": _probs(F.softmax(self.registry.base(x), 1)[0])}
        if self.registry.mobilenet is not None:
            out["MobileNetV2 (all on server)"] = _probs(F.softmax(self.registry.mobilenet(x), 1)[0])
        return out


def _probs(p):
    return {CLASS_NAMES[i]: round(float(p[i]), 4) for i in range(2)}
