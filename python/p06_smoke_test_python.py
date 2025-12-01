from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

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


def must_exist(p: Path) -> None:
    if not p.exists():
        raise FileNotFoundError(str(p))


def read_memh_int8(path: Path, count: int) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < count:
        raise RuntimeError(f"{path}: expected >= {count} lines, got {len(lines)}")
    u8 = np.array([int(x.strip(), 16) & 0xFF for x in lines[:count]], dtype=np.uint8)
    return u8.view(np.int8)


def read_memh_u8(path: Path, count: int) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < count:
        raise RuntimeError(f"{path}: expected >= {count} lines, got {len(lines)}")
    return np.array([int(x.strip(), 16) & 0xFF for x in lines[:count]], dtype=np.uint8)


def parse_pkg_int(pkg_txt: str, name: str) -> int:
    m = re.search(rf"\blocalparam\s+int\s+{re.escape(name)}\s*=\s*([0-9]+)\s*;", pkg_txt)
    if not m:
        raise RuntimeError(f"SV pkg missing int localparam: {name}")
    return int(m.group(1))


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = ProjectSettings(**load_yaml(repo_root / "config/01_project_settings.yaml"))
    arch = load_yaml(repo_root / "config/02_model_arch.yaml")

    artifacts_dir = repo_root / settings.build_dir
    fpga_dir = artifacts_dir / "fpga"

    tflite_path = artifacts_dir / "11_model_int8.tflite"
    blobs_meta = fpga_dir / "13_model_blobs.meta.json"
    tv_meta = fpga_dir / "14_test_vectors.meta.json"
    sv_pkg = repo_root / "rtl/generated/13_model_params_pkg.sv"

    for p in [tflite_path, blobs_meta, tv_meta, sv_pkg]:
        must_exist(p)

    blobs = json.loads(blobs_meta.read_text(encoding="utf-8"))
    tv = json.loads(tv_meta.read_text(encoding="utf-8"))

    # 1) Ensure YAML is the architecture contract for dims
    in_h, in_w, in_c = (int(x) for x in arch["model"]["input_shape"])
    conv0_oc = int(arch["layers"][0]["filters"])
    conv1_oc = int(arch["layers"][2]["filters"])
    dense_out = int(arch["layers"][4]["units"])

    pkg_txt = sv_pkg.read_text(encoding="utf-8")
    assert parse_pkg_int(pkg_txt, "IN_H") == in_h
    assert parse_pkg_int(pkg_txt, "IN_W") == in_w
    assert parse_pkg_int(pkg_txt, "IN_C") == in_c
    assert parse_pkg_int(pkg_txt, "CONV0_OUT_C") == conv0_oc
    assert parse_pkg_int(pkg_txt, "CONV1_OUT_C") == conv1_oc
    assert parse_pkg_int(pkg_txt, "DENSE_OUT") == dense_out

    # 2) Ensure required tokens exist (this guards RTL contract names)
    required_tokens = [
        "CONV0_W_MEMH", "CONV0_B_MEMH",
        "CONV1_W_MEMH", "CONV1_B_MEMH",
        "DENSE0_W_MEMH", "DENSE0_B_MEMH",
        "TV_IMAGES_MEMH", "TV_LABELS_MEMH",
        "TV_LOGITS_MEMH", "TV_PREDS_MEMH",
        "CONV_W_LAYOUT", "DENSE_W_LAYOUT",
    ]
    missing = [t for t in required_tokens if t not in pkg_txt]
    if missing:
        raise RuntimeError(f"SV package missing expected tokens: {missing}")

    # 3) Verify exported test vectors match re-running TFLite on exported inputs
    n = int(tv["n"])
    img_path = Path(tv["files"]["images_memh"])
    lab_path = Path(tv["files"]["labels_memh"])
    log_path = Path(tv["files"]["logits_memh"])
    prd_path = Path(tv["files"]["preds_memh"])
    for p in [img_path, lab_path, log_path, prd_path]:
        must_exist(p)

    images = read_memh_int8(img_path, n * 28 * 28).reshape(n, 28, 28)
    labels = read_memh_u8(lab_path, n)
    golden_logits = read_memh_int8(log_path, n * 10).reshape(n, 10)
    golden_preds = read_memh_u8(prd_path, n)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    if in_det["dtype"] != np.int8 or out_det["dtype"] != np.int8:
        raise RuntimeError("Not an int8 in/out model.")

    got_logits = np.zeros((n, 10), dtype=np.int8)
    got_preds = np.zeros((n,), dtype=np.uint8)

    for i in range(n):
        x = images[i][None, :, :, None]  # [1,28,28,1] int8
        interpreter.set_tensor(in_det["index"], x)
        interpreter.invoke()
        y = interpreter.get_tensor(out_det["index"])[0].astype(np.int8, copy=False)
        got_logits[i] = y
        got_preds[i] = np.uint8(int(np.argmax(y)))

    logits_equal = np.array_equal(got_logits, golden_logits)
    preds_equal = np.array_equal(got_preds, golden_preds)
    acc = float(np.mean(got_preds.astype(np.int32) == labels.astype(np.int32)))

    if not logits_equal or not preds_equal:
        raise RuntimeError("TFLite != exported goldens; export pipeline is inconsistent.")

    print("[PY-SMOKE] YAML-driven pkg dims: OK")
    print("[PY-SMOKE] exported vectors match TFLite exactly: OK")
    print(f"[PY-SMOKE] acc on exported vectors: {acc:.4f}")


if __name__ == "__main__":
    main()
