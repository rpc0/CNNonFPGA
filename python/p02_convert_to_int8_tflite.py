from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Tuple

import numpy as np
import tensorflow as tf
import yaml


@dataclass(frozen=True)
class ProjectSettings:
    seed: int
    epochs: int
    batch_size: int
    rep_dataset_size: int
    export_test_count: int
    build_dir: str


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_mnist() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)[..., None]
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]
    return (x_train, y_train.astype(np.int64)), (x_test, y_test.astype(np.int64))


def make_representative_dataset_signature_style(
    x_train: np.ndarray,
    n: int,
    seed: int,
    *,
    signature_key: str,
    input_name: str,
) -> Callable[[], Iterable[Tuple[str, Dict[str, np.ndarray]]]]:
    """
    IMPORTANT (for your TF build):
      The TFLite calibrator path your converter hits expects each yield to look like:
        (signature_key: str, inputs: dict[str, np.ndarray])

    If you yield only (x,) or [x], it crashes (IndexError on sample[1]).
    """
    rng = np.random.default_rng(seed)
    n = int(min(n, len(x_train)))
    idx = rng.choice(len(x_train), size=n, replace=False)

    def rep_ds() -> Iterable[Tuple[str, Dict[str, np.ndarray]]]:
        for i in idx:
            x = x_train[i : i + 1]  # keep batch dimension
            yield (signature_key, {input_name: x})

    return rep_ds


def quantize_input(x_f32: np.ndarray, scale: float, zp: int) -> np.ndarray:
    q = np.round(x_f32 / scale + zp).astype(np.int32)
    q = np.clip(q, -128, 127).astype(np.int8)
    return q


def eval_tflite_int8(
    tflite_path: Path, x_test: np.ndarray, y_test: np.ndarray, max_items: int | None = None
) -> float:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    in_scale, in_zp = in_details["quantization"]
    if in_scale == 0:
        raise RuntimeError("Input quantization scale is 0; not a quantized model?")

    n = len(x_test) if max_items is None else min(len(x_test), max_items)
    correct = 0

    for i in range(n):
        x_q = quantize_input(x_test[i : i + 1], float(in_scale), int(in_zp))
        interpreter.set_tensor(in_details["index"], x_q)
        interpreter.invoke()
        y_q = interpreter.get_tensor(out_details["index"])  # int8 logits
        pred = int(np.argmax(y_q[0]))
        correct += int(pred == int(y_test[i]))

    return correct / n


def convert_int8_tflite_with_fallback_signatures(
    model: tf.keras.Model,
    x_train: np.ndarray,
    settings: ProjectSettings,
    *,
    input_name: str = "input",
) -> Tuple[bytes, str]:
    
    # Convert using `from_keras_model(model)` (no tf.saved_model.save), and try likely signature keys.
    tried: list[Tuple[str, str]] = []
    for sig in ("serving_default", "serve"):
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = make_representative_dataset_signature_style(
                x_train,
                settings.rep_dataset_size,
                settings.seed,
                signature_key=sig,
                input_name=input_name,
            )
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8

            tflite_model = converter.convert()
            return tflite_model, sig
        except Exception as e:
            tried.append((sig, f"{type(e).__name__}: {e}"))

    msg = "TFLite int8 conversion failed for all tried signature keys:\n"
    for sig, err in tried:
        msg += f"  - {sig}: {err}\n"
    raise RuntimeError(msg)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = ProjectSettings(**load_yaml(repo_root / "config/01_project_settings.yaml"))

    out_dir = repo_root / settings.build_dir
    float_model_path = out_dir / "12_model_float.keras"
    tflite_int8_path = out_dir / "11_model_int8.tflite"

    (x_train, _y_train), (x_test, y_test) = load_mnist()

    model = tf.keras.models.load_model(float_model_path)

    # Float baseline
    float_logits = model.predict(x_test, verbose=0)
    float_pred = np.argmax(float_logits, axis=1)
    float_acc = float(np.mean(float_pred == y_test))
    print(f"[FLOAT] test_acc={float_acc:.4f}")

    # Convert to int8 TFLite (full integer), without tf.saved_model.save
    out_dir.mkdir(parents=True, exist_ok=True)
    tflite_model, used_signature = convert_int8_tflite_with_fallback_signatures(
        model, x_train, settings, input_name="input"
    )

    tflite_int8_path.write_bytes(tflite_model)
    print(f"Saved int8 TFLite model: {tflite_int8_path}")
    print(f"Used signature key for calibration: {used_signature}")

    int8_acc = eval_tflite_int8(tflite_int8_path, x_test, y_test)
    print(f"[TFLITE-INT8] test_acc={int8_acc:.4f}")

    meta = {
        "float_test_acc": float_acc,
        "tflite_int8_test_acc": int8_acc,
        "rep_dataset_size": settings.rep_dataset_size,
        "used_signature_key": used_signature,
        "signature_input_name": "input",
    }
    (out_dir / "11_model_int8.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote:", out_dir / "11_model_int8.meta.json")


if __name__ == "__main__":
    main()
