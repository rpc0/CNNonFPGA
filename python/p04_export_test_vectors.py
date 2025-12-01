from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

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


def as_u8_hex(v: int) -> str:
    return f"{(v & 0xFF):02X}"


def write_memh_int8(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.int8).reshape(-1)
    with path.open("w", encoding="utf-8") as f:
        for v in arr:
            f.write(as_u8_hex(int(np.uint8(v))) + "\n")


def write_memh_u8(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.uint8).reshape(-1)
    with path.open("w", encoding="utf-8") as f:
        for v in arr:
            f.write(as_u8_hex(int(v)) + "\n")


def quantize_affine_int8(x_f32: np.ndarray, scale: float, zp: int) -> np.ndarray:
    q = np.round(x_f32 / scale + zp).astype(np.int32)
    q = np.clip(q, -128, 127).astype(np.int8)
    return q


def save_png_u8(path: Path, img_f32_hw: np.ndarray) -> None:
    # Save a single MNIST image as PNG using TF (no extra deps). img_f32_hw: [28,28] float in [0,1]
    u8 = np.clip(np.round(img_f32_hw * 255.0), 0, 255).astype(np.uint8)
    png_bytes = tf.io.encode_png(u8[..., None]).numpy()  # add channel
    path.write_bytes(png_bytes)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = ProjectSettings(**load_yaml(repo_root / "config/01_project_settings.yaml"))

    artifacts_dir = repo_root / settings.build_dir
    tflite_path = artifacts_dir / "11_model_int8.tflite"
    if not tflite_path.exists():
        raise FileNotFoundError(f"Missing: {tflite_path}")

    out_dir = artifacts_dir / "fpga"
    out_dir.mkdir(parents=True, exist_ok=True)

    # New: folders for human-viewable copies
    png_dir = out_dir / "test_images_png"
    npy_dir = out_dir / "test_images_npy"
    png_dir.mkdir(parents=True, exist_ok=True)
    npy_dir.mkdir(parents=True, exist_ok=True)

    (_x_train, _y_train), (x_test, y_test) = load_mnist()

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    if in_det["dtype"] != np.int8 or out_det["dtype"] != np.int8:
        raise RuntimeError(f"Expected int8 in/out model, got in={in_det['dtype']} out={out_det['dtype']}")

    in_scale, in_zp = in_det["quantization"]
    if float(in_scale) == 0.0:
        raise RuntimeError("Input quantization scale is 0.")

    rng = np.random.default_rng(settings.seed)
    n = int(min(settings.export_test_count, len(x_test)))
    idx = rng.choice(len(x_test), size=n, replace=False)

    images_q = np.zeros((n, 28, 28), dtype=np.int8)
    labels_u8 = np.zeros((n,), dtype=np.uint8)
    logits_q = np.zeros((n, 10), dtype=np.int8)
    preds_u8 = np.zeros((n,), dtype=np.uint8)

    for j, i in enumerate(idx):
        x_f32 = x_test[i : i + 1]  # [1,28,28,1]
        label = int(y_test[i])

        xq = quantize_affine_int8(x_f32, float(in_scale), int(in_zp))  # [1,28,28,1] int8

        interpreter.set_tensor(in_det["index"], xq)
        interpreter.invoke()
        yq = interpreter.get_tensor(out_det["index"])  # [1,10] int8

        images_q[j] = xq[0, :, :, 0]
        labels_u8[j] = np.uint8(label)
        logits_q[j] = yq[0].astype(np.int8, copy=False)
        preds_u8[j] = np.uint8(int(np.argmax(yq[0])))

        # New: also save a human-viewable PNG and an exact NPY for this sample
        stem = f"img_{j:03d}_label{label}_idx{i}"
        save_png_u8(png_dir / f"{stem}.png", x_f32[0, :, :, 0])
        np.save(npy_dir / f"{stem}_int8.npy", images_q[j])

    # Write memh files (RTL reads these)
    img_path = out_dir / "14_test_images_int8.memh"
    lab_path = out_dir / "14_test_labels_u8.memh"
    log_path = out_dir / "14_test_logits_int8.memh"
    prd_path = out_dir / "14_test_preds_u8.memh"

    write_memh_int8(img_path, images_q)     # flattened n*28*28
    write_memh_u8(lab_path, labels_u8)
    write_memh_int8(log_path, logits_q)     # flattened n*10
    write_memh_u8(prd_path, preds_u8)

    acc = float(np.mean(preds_u8.astype(np.int32) == labels_u8.astype(np.int32)))

    meta = {
        "n": n,
        "seed": int(settings.seed),
        "indices": idx.astype(int).tolist(),
        "input_quant": {"scale": float(in_scale), "zero_point": int(in_zp)},
        "files": {
            "images_memh": str(img_path),
            "labels_memh": str(lab_path),
            "logits_memh": str(log_path),
            "preds_memh": str(prd_path),
        },
        "saved_images": {
            "png_dir": str(png_dir),
            "npy_dir": str(npy_dir),
        },
        "smoke_acc_on_exported_vectors": acc,
    }

    meta_path = out_dir / "14_test_vectors.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote:", meta_path)
    print("Saved PNGs to:", png_dir)
    print("Saved NPYs to:", npy_dir)
    print("Exported test-vector smoke acc:", f"{acc:.4f}")


if __name__ == "__main__":
    main()
