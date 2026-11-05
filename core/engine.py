import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from core.hub import weights
from core.registry.model import ModelConfigs
from core.logger.context import main_logger as logger

def load_onnx(path: Path):
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = [p for p in ModelConfigs.onnx_providers if p in available]

    if len(providers) > 1 and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # a gpu provider sits ahead of the cpu fallback, load pip-installed cuda / cudnn libs

    session = ort.InferenceSession(str(path), providers=providers)
    names = {i.name for i in session.get_inputs()}
    return lambda enc: session.run(None, {k: v for k, v in enc.items() if k in names})[0], session.get_providers()[0]

def load_torch(path: Path):
    import torch
    from transformers import AutoModelForSequenceClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, ModelConfigs.torch_dtype[device])
    model = AutoModelForSequenceClassification.from_pretrained(path.parent, dtype=dtype).to(device).eval()

    def forward(enc):
        with torch.inference_mode():
            return model(**{k: torch.from_numpy(enc[k]).to(device) for k in ModelConfigs.torch_inputs}).logits.float().cpu().numpy()

    return forward, device

loaders = {"onnx": load_onnx, "torch": load_torch}

class Classifier:

    def __init__(self, folder: Path):
        config = json.loads((folder / ModelConfigs.config_file).read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]

        pad = config.get("pad_token_id", 0)
        self.tokenizer = Tokenizer.from_file(str(folder / ModelConfigs.tokenizer_file))
        self.tokenizer.enable_truncation(ModelConfigs.max_length)
        self.tokenizer.enable_padding(pad_id=pad, pad_token=self.tokenizer.id_to_token(pad))

        path = weights(folder)
        self.backend = ModelConfigs.backends[path.name]
        self.forward, self.device = loaders[self.backend](path)
        logger.info(f"Loaded {self.backend} model on {self.device} with labels {self.labels}")

    def encode(self, texts: list[str]) -> dict[str, np.ndarray]:
        batch = self.tokenizer.encode_batch(texts)
        return {name: np.array([getattr(e, field) for e in batch], dtype=np.int64) for name, field in ModelConfigs.encoding_fields.items()}

    def cutoffs(self, threshold: float | dict | None) -> dict[str, float]:
        # request threshold (float for all labels or per-label dict) overrides registry defaults
        override = threshold if isinstance(threshold, dict) else {} if threshold is None else dict.fromkeys(self.labels, threshold)
        return {l: ModelConfigs.thresholds.get(l, ModelConfigs.default_threshold) for l in self.labels} | override

    def predict(self, texts: list[str], threshold: float | dict | None = None) -> list[dict]:
        probs = 1 / (1 + np.exp(-self.forward(self.encode(texts))))  # sigmoid, labels are independent
        cut = self.cutoffs(threshold)
        return [self.result(text, row, cut) for text, row in zip(texts, probs)]

    def result(self, text: str, row: np.ndarray, cut: dict[str, float]) -> dict:
        scores = {l: round(float(s), ModelConfigs.precision) for l, s in zip(self.labels, row)}
        top = max(scores, key=scores.get)
        return {
            "text": text,
            "predictions": scores,
            "positive_labels": [l for l, s in scores.items() if s >= cut[l]],
            "top_label": top,
            "max_score": scores[top],
        }
