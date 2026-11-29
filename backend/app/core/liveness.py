from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .detector import expanded_face_crop


class AntiSpoofModel:
    """
    One MiniFASNet-style ONNX model: NCHW float32 BGR, 80x80, pixels in [0,255].
    Verify crop scale and live-class index against the exact weight you install.
    """
    def __init__(self, model_path: Path, live_index: int = 1, scale: float = 2.7, name: str | None = None):
        self.model_path = Path(model_path)
        self.live_index = live_index
        self.scale = scale
        self.name = name or self.model_path.stem
        self.session = None
        self.load_error = None
        if self.model_path.exists():
            try:
                self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            except Exception as exc:
                self.load_error = str(exc)
        else:
            self.load_error = f"Model file not found: {self.model_path}"

    @property
    def ready(self):
        return self.session is not None

    def predict(self, image, box):
        if not self.ready:
            return None
        crop = expanded_face_crop(image, box, scale=self.scale, size=80)
        if crop is None:
            return None
        tensor = np.transpose(crop.astype(np.float32), (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
        s = np.asarray(out).reshape(-1).astype(float)
        s = s - s.max()
        p = np.exp(s) / np.exp(s).sum()
        return float(p[self.live_index]) if self.live_index < len(p) else None


@dataclass
class EnsembleOutput:
    scores: dict
    mean: float
    disagreement: float   # max - min across members (0 for a single model)


class PADEnsemble:
    """Averages several PAD models (different crop scales/architectures) and reports their disagreement."""
    def __init__(self, members: list):
        self.members = members

    @classmethod
    def from_config(cls, weights_dir: Path, specs: str, legacy_path: Path, legacy_index: int):
        members = []
        if specs:
            for item in specs.split(","):
                parts = [p.strip() for p in item.split(":")]
                if not parts or not parts[0]:
                    continue
                f = Path(parts[0])
                path = f if f.is_absolute() else weights_dir / f
                scale = float(parts[1]) if len(parts) > 1 else 2.7
                idx = int(parts[2]) if len(parts) > 2 else 1
                members.append(AntiSpoofModel(path, idx, scale))
        else:
            members.append(AntiSpoofModel(legacy_path, legacy_index, 2.7))
        return cls(members)

    @property
    def ready(self):
        return any(m.ready for m in self.members)

    @property
    def load_error(self):
        errs = [f"{m.name}: {m.load_error}" for m in self.members if m.load_error]
        return "; ".join(errs) or None

    def status(self):
        return {m.name: ("ready" if m.ready else "missing") for m in self.members}

    def predict(self, image, box) -> EnsembleOutput | None:
        scores = {}
        for m in self.members:
            if m.ready:
                s = m.predict(image, box)
                if s is not None:
                    scores[m.name] = round(s, 4)
        if not scores:
            return None
        vals = list(scores.values())
        return EnsembleOutput(scores, float(np.mean(vals)), float(max(vals) - min(vals)))
