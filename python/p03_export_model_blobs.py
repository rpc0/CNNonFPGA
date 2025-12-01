from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def as_u8_hex(v: int) -> str:
    return f"{(v & 0xFF):02X}"


def as_u32_hex(v: int) -> str:
    return f"{(v & 0xFFFFFFFF):08X}"


def write_memh_int8(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.int8).reshape(-1)
    with path.open("w", encoding="utf-8") as f:
        for v in arr:
            f.write(as_u8_hex(int(np.uint8(v))) + "\n")


def write_memh_int32(path: Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.int32).reshape(-1)
    with path.open("w", encoding="utf-8") as f:
        for v in arr:
            f.write(as_u32_hex(int(np.uint32(v))) + "\n")


def quantize_multiplier(real_multiplier: float) -> Tuple[np.int32, np.int32]:
    # TFLite-style: real_multiplier = significand * 2^exponent, significand in [0.5,1)
    if real_multiplier == 0.0:
        return np.int32(0), np.int32(0)

    significand, exponent = math.frexp(real_multiplier)
    q = int(round(significand * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        exponent += 1
    if q > 0x7FFFFFFF:
        q = 0x7FFFFFFF
    return np.int32(q), np.int32(exponent)


def get_qparams_per_tensor(tdetail: Dict[str, Any]) -> Tuple[float, int]:
    scale, zp = tdetail.get("quantization", (0.0, 0))
    return float(scale), int(zp)


def get_qparams_per_channel(tdetail: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, int]:
    qp = tdetail.get("quantization_parameters", {})
    scales = np.asarray(qp.get("scales", []), dtype=np.float32)
    zps = np.asarray(qp.get("zero_points", []), dtype=np.int64)
    qdim = int(qp.get("quantized_dimension", 0))
    return scales, zps, qdim


def must_have_ops_details(interpreter: tf.lite.Interpreter) -> List[Dict[str, Any]]:
    # We use ops details ONLY to map which tensors correspond to conv0/conv1/pool/dense,
    # not to define architecture (YAML is the contract for that).
    if not hasattr(interpreter, "_get_ops_details"):
        raise RuntimeError("Interpreter._get_ops_details() not available in this TensorFlow build.")
    return interpreter._get_ops_details()  # type: ignore[attr-defined]


def parse_yaml_arch(arch: Dict[str, Any]) -> Dict[str, Any]:
    layers = arch["layers"]
    # Expect exact pipeline: conv0,pool0,conv1,pool1,dense0
    expected = ["conv2d", "maxpool2d", "conv2d", "maxpool2d", "dense"]
    got = [l["type"].lower() for l in layers]
    if got != expected:
        raise RuntimeError(f"YAML layers must be {expected}, got {got}")

    conv0 = layers[0]
    pool0 = layers[1]
    conv1 = layers[2]
    pool1 = layers[3]
    dense0 = layers[4]

    def k2(t): return tuple(int(x) for x in t)

    in_h, in_w, in_c = (int(x) for x in arch["model"]["input_shape"])
    return {
        "in": {"h": in_h, "w": in_w, "c": in_c},
        "conv0": {"k": k2(conv0["kernel"]), "s": k2(conv0["strides"]), "pad": conv0["padding"].upper(), "oc": int(conv0["filters"]), "relu": conv0["activation"].upper() == "RELU"},
        "pool0": {"k": k2(pool0["pool"]), "s": k2(pool0["strides"]), "pad": pool0["padding"].upper()},
        "conv1": {"k": k2(conv1["kernel"]), "s": k2(conv1["strides"]), "pad": conv1["padding"].upper(), "oc": int(conv1["filters"]), "relu": conv1["activation"].upper() == "RELU"},
        "pool1": {"k": k2(pool1["pool"]), "s": k2(pool1["strides"]), "pad": pool1["padding"].upper()},
        "dense0": {"out": int(dense0["units"])},
        "data_format": arch["model"].get("data_format", "NHWC").upper(),
    }


def find_ops_sequence(ops: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    # We only identify which op instance corresponds to each named stage.
    conv_ops = [op for op in ops if op.get("op_name") == "CONV_2D"]
    pool_ops = [op for op in ops if op.get("op_name") == "MAX_POOL_2D"]
    fc_ops = [op for op in ops if op.get("op_name") == "FULLY_CONNECTED"]

    if len(conv_ops) < 2 or len(pool_ops) < 2 or len(fc_ops) < 1:
        raise RuntimeError(f"Need >=2 CONV_2D, >=2 MAX_POOL_2D, >=1 FULLY_CONNECTED; got conv={len(conv_ops)} pool={len(pool_ops)} fc={len(fc_ops)}")

    return {"conv0": conv_ops[0], "pool0": pool_ops[0], "conv1": conv_ops[1], "pool1": pool_ops[1], "dense0": fc_ops[-1]}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = ProjectSettings(**load_yaml(repo_root / "config/01_project_settings.yaml"))
    arch = load_yaml(repo_root / "config/02_model_arch.yaml")
    y = parse_yaml_arch(arch)

    artifacts_dir = repo_root / settings.build_dir
    tflite_path = artifacts_dir / "11_model_int8.tflite"
    if not tflite_path.exists():
        raise FileNotFoundError(f"Missing: {tflite_path}")

    out_dir = artifacts_dir / "fpga"
    ensure_dir(out_dir)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    tdetails = interpreter.get_tensor_details()
    tmap = {int(d["index"]): d for d in tdetails}

    ops = must_have_ops_details(interpreter)
    ops_map = find_ops_sequence(ops)

    def tensor(idx: int) -> np.ndarray:
        return interpreter.get_tensor(int(idx))

    def export_conv(lname: str, op: Dict[str, Any], in_c: int, out_c: int, k: int) -> Dict[str, Any]:
        ins = [int(x) for x in op["inputs"]]
        outs = [int(x) for x in op["outputs"]]
        x_idx, w_idx, b_idx = ins[0], ins[1], ins[2]
        y_idx = outs[0]

        x_det, w_det, b_det, y_det = tmap[x_idx], tmap[w_idx], tmap[b_idx], tmap[y_idx]
        x_scale, x_zp = get_qparams_per_tensor(x_det)
        y_scale, y_zp = get_qparams_per_tensor(y_det)
        w_scales, w_zps, _qdim = get_qparams_per_channel(w_det)

        w = tensor(w_idx).astype(np.int8, copy=False)
        b = tensor(b_idx)
        if b.dtype == np.int64:
            b = b.astype(np.int32)

        # Validate bias length
        if int(b.reshape(-1).shape[0]) != out_c:
            raise RuntimeError(f"{lname}: bias len {b.shape} != out_c {out_c}")

        # Detect weight layout and export HWIO (H,W,I,O)
        # Accept either OHWI = [O,H,W,I] or HWIO = [H,W,I,O]
        if w.shape == (out_c, k, k, in_c):
            w_hwio = np.transpose(w, (1, 2, 3, 0))  # OHWI -> HWIO
            src_layout = "OHWI"
        elif w.shape == (k, k, in_c, out_c):
            w_hwio = w
            src_layout = "HWIO"
        else:
            raise RuntimeError(f"{lname}: unexpected weight shape {w.shape}; expected {(out_c,k,k,in_c)} or {(k,k,in_c,out_c)}")

        # Per-channel fallback if needed
        if w_scales.size == 0:
            # per-tensor weight quant (rare)
            ws, wzp = get_qparams_per_tensor(w_det)
            w_scales = np.full((out_c,), float(ws), dtype=np.float32)
            w_zps = np.full((out_c,), int(wzp), dtype=np.int64)
        elif w_scales.size == 1:
            w_scales = np.full((out_c,), float(w_scales[0]), dtype=np.float32)
            w_zps = np.full((out_c,), int(w_zps[0]) if w_zps.size else 0, dtype=np.int64)

        eff = (float(x_scale) * w_scales.astype(np.float32)) / float(y_scale)
        mult = np.zeros((out_c,), dtype=np.int32)
        shift = np.zeros((out_c,), dtype=np.int32)
        for oc in range(out_c):
            qm, sh = quantize_multiplier(float(eff[oc]))
            mult[oc] = qm
            shift[oc] = sh

        w_path = out_dir / f"13_{lname}_w_int8.memh"
        b_path = out_dir / f"13_{lname}_b_int32.memh"
        write_memh_int8(w_path, w_hwio)
        write_memh_int32(b_path, b)

        return {
            "x_quant": {"scale": float(x_scale), "zero_point": int(x_zp)},
            "y_quant": {"scale": float(y_scale), "zero_point": int(y_zp)},
            "w_quant": {"zero_points": w_zps.astype(int).tolist(), "scales": w_scales.astype(float).tolist(), "src_layout": src_layout, "export_layout": "HWIO"},
            "requant": {"mult": mult.tolist(), "shift": shift.tolist()},
            "files": {"weights_memh": str(w_path), "bias_memh": str(b_path)},
        }

    def export_dense(op: Dict[str, Any], in_len: int, out_len: int) -> Dict[str, Any]:
        ins = [int(x) for x in op["inputs"]]
        outs = [int(x) for x in op["outputs"]]
        x_idx, w_idx, b_idx = ins[0], ins[1], ins[2]
        y_idx = outs[0]

        x_det, w_det, b_det, y_det = tmap[x_idx], tmap[w_idx], tmap[b_idx], tmap[y_idx]
        x_scale, x_zp = get_qparams_per_tensor(x_det)
        y_scale, y_zp = get_qparams_per_tensor(y_det)
        w_scales, w_zps, _qdim = get_qparams_per_channel(w_det)

        w = tensor(w_idx).astype(np.int8, copy=False)
        b = tensor(b_idx)
        if b.dtype == np.int64:
            b = b.astype(np.int32)

        if int(b.reshape(-1).shape[0]) != out_len:
            raise RuntimeError(f"dense0: bias len {b.shape} != out_len {out_len}")

        # Export IO (I,O) for RTL
        if w.shape == (out_len, in_len):
            w_io = w.T  # OI -> IO
            src_layout = "OI"
        elif w.shape == (in_len, out_len):
            w_io = w
            src_layout = "IO"
        else:
            raise RuntimeError(f"dense0: unexpected weight shape {w.shape}; expected {(out_len,in_len)} or {(in_len,out_len)}")

        if w_scales.size == 0:
            ws, wzp = get_qparams_per_tensor(w_det)
            w_scales = np.full((out_len,), float(ws), dtype=np.float32)
            w_zps = np.full((out_len,), int(wzp), dtype=np.int64)
        elif w_scales.size == 1:
            w_scales = np.full((out_len,), float(w_scales[0]), dtype=np.float32)
            w_zps = np.full((out_len,), int(w_zps[0]) if w_zps.size else 0, dtype=np.int64)

        eff = (float(x_scale) * w_scales.astype(np.float32)) / float(y_scale)
        mult = np.zeros((out_len,), dtype=np.int32)
        shift = np.zeros((out_len,), dtype=np.int32)
        for oc in range(out_len):
            qm, sh = quantize_multiplier(float(eff[oc]))
            mult[oc] = qm
            shift[oc] = sh

        w_path = out_dir / "13_dense0_w_int8.memh"
        b_path = out_dir / "13_dense0_b_int32.memh"
        write_memh_int8(w_path, w_io)
        write_memh_int32(b_path, b)

        return {
            "x_quant": {"scale": float(x_scale), "zero_point": int(x_zp)},
            "y_quant": {"scale": float(y_scale), "zero_point": int(y_zp)},
            "w_quant": {"zero_points": w_zps.astype(int).tolist(), "scales": w_scales.astype(float).tolist(), "src_layout": src_layout, "export_layout": "IO"},
            "requant": {"mult": mult.tolist(), "shift": shift.tolist()},
            "files": {"weights_memh": str(w_path), "bias_memh": str(b_path)},
        }

    # Derive dims from YAML (source of truth)
    in_h, in_w, in_c = y["in"]["h"], y["in"]["w"], y["in"]["c"]
    conv0_oc = y["conv0"]["oc"]
    conv1_oc = y["conv1"]["oc"]
    k = y["conv0"]["k"][0]
    # Pool valid 2x2 stride2 => halves
    p0_h, p0_w = in_h // 2, in_w // 2
    p1_h, p1_w = p0_h // 2, p0_w // 2
    flat_len = p1_h * p1_w * conv1_oc
    dense_out = y["dense0"]["out"]

    conv0_meta = export_conv("conv0", ops_map["conv0"], in_c=in_c, out_c=conv0_oc, k=k)
    conv1_meta = export_conv("conv1", ops_map["conv1"], in_c=conv0_oc, out_c=conv1_oc, k=k)
    dense0_meta = export_dense(ops_map["dense0"], in_len=flat_len, out_len=dense_out)

    # Activation qparams for key taps (aligned to modules)
    def q_of_output(op: Dict[str, Any]) -> Dict[str, Any]:
        tidx = int(op["outputs"][0])
        s, z = get_qparams_per_tensor(tmap[tidx])
        return {"scale": float(s), "zero_point": int(z)}

    act_q = {
        "conv0_out": q_of_output(ops_map["conv0"]),
        "pool0_out": q_of_output(ops_map["pool0"]),
        "conv1_out": q_of_output(ops_map["conv1"]),
        "pool1_out": q_of_output(ops_map["pool1"]),
        "dense_out": q_of_output(ops_map["dense0"]),
    }

    meta = {
        "source_model": str(tflite_path),
        "yaml_contract": y,
        "layers": {"conv0": conv0_meta, "conv1": conv1_meta, "dense0": dense0_meta},
        "act_q": act_q,
        "note": "Architecture/dims are YAML-driven; TFLite ops are used only to bind tensor indices.",
    }

    meta_path = out_dir / "13_model_blobs.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote:", meta_path)


if __name__ == "__main__":
    main()
