from pathlib import Path

class ModelConfigs:
    model = "DominicTWHV/Constellation-One-Text/onnx/8-bit"  # <user>/<repo>[/<subfolder>], only files directly in that folder are pulled
    revision = "main"                                         # branch, tag or commit to pull
    models_dir = Path.cwd() / "models"                        #-> models/<user>/<repo>/<subfolder>

    config_file = "config.json"
    tokenizer_file = "tokenizer.json"
    meta_file = "cmlw_meta.json"  # optional, shipped by hybrid-head models: softmax label groups, tuned thresholds and token limit
    backends = {"model.onnx": "onnx", "model.safetensors": "torch"}  # weights file -> backend, first match wins

    onnx_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]  # preference order, unavailable ones are skipped
    torch_dtype = {"cuda": "float16", "cpu": "float32"}                 # per device
    torch_inputs = ("input_ids", "attention_mask")
    encoding_fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}  # model input -> tokenizer field

    max_length = 256  # tokens, longer inputs are truncated. max_token_length in meta_file wins if present
    precision = 4     # decimals in returned scores

    default_threshold = 0.5
    thresholds = {    # <user>/<repo> -> per-label thresholds, used when a request sends none. These win over the ones in meta_file
        "DominicTWHV/Constellation-One-Text": {  # tuned, from the model card
            "scam": 0.60,
            "violence": 0.73,
            "harassment": 0.70,
            "hate_speech": 0.80,
            "toxicity": 0.75,
            "obscenity": 0.85,
        },
    }
