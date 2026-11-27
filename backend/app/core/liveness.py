from pathlib import Path
import numpy as np
import onnxruntime as ort
from .detector import expanded_face_crop

class AntiSpoofModel:
    """
    MiniFASNetV2 ONNX adapter.
    The expected model input is NCHW float32 BGR, 80x80, with pixel values
    in [0,255]. Class 1 is live for the reference MiniFASNetV2 ONNX release.
    """
    def __init__(self, model_path: Path, live_index: int = 1):
        self.model_path = Path(model_path)
        self.live_index = live_index
        self.session = None
        self.load_error = None
        if self.model_path.exists():
            try:
                self.session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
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
        crop = expanded_face_crop(image, box, scale=2.7, size=80)
        if crop is None:
            return None
        tensor = crop.astype(np.float32)
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        input_name = self.session.get_inputs()[0].name
        output = self.session.run(None, {input_name: tensor})[0]
        scores = np.asarray(output).reshape(-1).astype(float)
        # Softmax handles logits; if output is already probabilities it is harmless.
        scores = scores - scores.max()
        probs = np.exp(scores) / np.exp(scores).sum()
        if self.live_index >= len(probs):
            return None
        return float(probs[self.live_index])
