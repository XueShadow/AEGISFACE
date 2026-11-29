from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .detector import expanded_face_crop
from .metrics import calibrate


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
                self._validate()
            except Exception as exc:
                self.session = None
                self.load_error = str(exc)
        else:
            self.load_error = f"Model file not found: {self.model_path}"

    def _validate(self):
        """Fail closed if the file is not a float32 NCHW 3x80x80 classifier with a usable live index."""
        inp = self.session.get_inputs()[0]
        shp = list(inp.shape)
        if len(shp) != 4 or shp[1] != 3 or any(isinstance(d, int) and d != 80 for d in shp[2:]):
            raise ValueError(f"{self.name}: expected input [N,3,80,80], got {shp}")
        if "float" not in inp.type:
            raise ValueError(f"{self.name}: expected a float input, got {inp.type}")
        probe = np.zeros((1, 3, 80, 80), np.float32)
        n_out = int(np.asarray(self.session.run(None, {inp.name: probe})[0]).reshape(-1).size)
        if n_out < 2:
            raise ValueError(f"{self.name}: expected >=2 output classes, got {n_out}")
        if not 0 <= self.live_index < n_out:
            raise ValueError(f"{self.name}: live class index {self.live_index} outside 0..{n_out - 1}")
        self.n_classes = n_out

    def class_probs(self, image, box):
        """Softmax over all classes (used by the self-test and by predict)."""
        if not self.ready:
            return None
        crop = expanded_face_crop(image, box, scale=self.scale, size=80)
        if crop is None:
            return None
        tensor = np.transpose(crop.astype(np.float32), (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
        s = np.asarray(out).reshape(-1).astype(float)
        s = s - s.max()
        return np.exp(s) / np.exp(s).sum()

    @property
    def ready(self):
        return self.session is not None

    def predict(self, image, box):
        p = self.class_probs(image, box)
        return float(p[self.live_index]) if p is not None and self.live_index < len(p) else None


@dataclass
class EnsembleOutput:
    scores: dict
    mean: float
    disagreement: float   # max - min across members (0 for a single model)
    raw_mean: float | None = None   # mean before calibration (None when identical to `mean`)


class PADEnsemble:
    """Averages several PAD models (different crop scales/architectures) and reports their disagreement."""
    def __init__(self, members: list, cal_a: float = 1.0, cal_b: float = 0.0):
        self.members = members
        self.cal_a, self.cal_b = cal_a, cal_b
        self.disabled_reason: str | None = None

    def disable(self, reason: str):
        """Take the ensemble out of service (fail closed): every verdict becomes UNCERTAIN."""
        self.disabled_reason = reason

    @classmethod
    def from_config(cls, weights_dir: Path, specs: str, legacy_path: Path, legacy_index: int,
                    cal_a: float = 1.0, cal_b: float = 0.0):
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
        return cls(members, cal_a, cal_b)

    @property
    def ready(self):
        return self.disabled_reason is None and any(m.ready for m in self.members)

    @property
    def load_error(self):
        errs = [f"{m.name}: {m.load_error}" for m in self.members if m.load_error]
        if self.disabled_reason:
            errs.insert(0, self.disabled_reason)
        return "; ".join(errs) or None

    def status(self):
        return {m.name: ("ready" if m.ready else "missing") for m in self.members}

    def predict(self, image, box) -> EnsembleOutput | None:
        if self.disabled_reason is not None:
            return None
        scores = {}
        for m in self.members:
            if m.ready:
                s = m.predict(image, box)
                if s is not None:
                    scores[m.name] = round(s, 4)
        if not scores:
            return None
        vals = list(scores.values())
        raw = float(np.mean(vals))
        cal = calibrate(raw, self.cal_a, self.cal_b)
        return EnsembleOutput(scores, cal, float(max(vals) - min(vals)), raw if cal != raw else None)
