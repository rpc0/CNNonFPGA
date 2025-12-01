from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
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


def sv_escape(s: str) -> str:
    return s.replace("\\", "/").replace('"', '\\"')


def relpath(repo_root: Path, p: str) -> str:
    try:
        return sv_escape(str(Path(p).resolve().relative_to(repo_root.resolve())).replace("\\", "/"))
    except Exception:
        return sv_escape(p)


def pool_out_valid(h: int, w: int, k: int, s: int) -> Tuple[int, int]:
    # VALID: floor((H - K)/S) + 1
    oh = (h - k) // s + 1
    ow = (w - k) // s + 1
    return oh, ow


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = ProjectSettings(**load_yaml(repo_root / "config/01_project_settings.yaml"))
    arch = load_yaml(repo_root / "config/02_model_arch.yaml")

    artifacts_dir = repo_root / settings.build_dir
    fpga_dir = artifacts_dir / "fpga"

    blobs_meta_path = fpga_dir / "13_model_blobs.meta.json"
    tv_meta_path = fpga_dir / "14_test_vectors.meta.json"
    if not blobs_meta_path.exists() or not tv_meta_path.exists():
        raise FileNotFoundError("Run p03_export_model_blobs.py and p04_export_test_vectors.py first.")

    blobs = json.loads(blobs_meta_path.read_text(encoding="utf-8"))
    tv = json.loads(tv_meta_path.read_text(encoding="utf-8"))

    # YAML is the source of truth for architecture
    layers = arch["layers"]
    exp_types = ["conv2d", "maxpool2d", "conv2d", "maxpool2d", "dense"]
    got_types = [l["type"].lower() for l in layers]
    if got_types != exp_types:
        raise RuntimeError(f"YAML layers must be {exp_types}, got {got_types}")

    in_h, in_w, in_c = (int(x) for x in arch["model"]["input_shape"])

    conv0 = layers[0]; pool0 = layers[1]; conv1 = layers[2]; pool1 = layers[3]; dense0 = layers[4]
    k = int(conv0["kernel"][0])
    pad = 1 if conv0["padding"].upper() == "SAME" else 0
    conv0_oc = int(conv0["filters"])
    conv1_oc = int(conv1["filters"])
    dense_out = int(dense0["units"])

    # Stage dims
    c0_h, c0_w = in_h, in_w
    p0_h, p0_w = pool_out_valid(c0_h, c0_w, int(pool0["pool"][0]), int(pool0["strides"][0]))
    c1_h, c1_w = p0_h, p0_w
    p1_h, p1_w = pool_out_valid(c1_h, c1_w, int(pool1["pool"][0]), int(pool1["strides"][0]))
    flat_len = p1_h * p1_w * conv1_oc

    # Pull quant params from exported blobs (TFLite-derived) but keep dims YAML-derived
    act_q = blobs["act_q"]
    conv0_out_scale, conv0_out_zp = float(act_q["conv0_out"]["scale"]), int(act_q["conv0_out"]["zero_point"])
    pool0_out_scale, pool0_out_zp = float(act_q["pool0_out"]["scale"]), int(act_q["pool0_out"]["zero_point"])
    conv1_out_scale, conv1_out_zp = float(act_q["conv1_out"]["scale"]), int(act_q["conv1_out"]["zero_point"])
    pool1_out_scale, pool1_out_zp = float(act_q["pool1_out"]["scale"]), int(act_q["pool1_out"]["zero_point"])
    dense_out_scale, dense_out_zp = float(act_q["dense_out"]["scale"]), int(act_q["dense_out"]["zero_point"])

    in_scale = float(tv["input_quant"]["scale"])
    in_zp = int(tv["input_quant"]["zero_point"])

    # Arrays
    conv0_w_zp = np.asarray(blobs["layers"]["conv0"]["w_quant"]["zero_points"], dtype=np.int32)
    conv1_w_zp = np.asarray(blobs["layers"]["conv1"]["w_quant"]["zero_points"], dtype=np.int32)
    dense_w_zp = np.asarray(blobs["layers"]["dense0"]["w_quant"]["zero_points"], dtype=np.int32)

    conv0_mult = np.asarray(blobs["layers"]["conv0"]["requant"]["mult"], dtype=np.int32)
    conv0_shift = np.asarray(blobs["layers"]["conv0"]["requant"]["shift"], dtype=np.int32)
    conv1_mult = np.asarray(blobs["layers"]["conv1"]["requant"]["mult"], dtype=np.int32)
    conv1_shift = np.asarray(blobs["layers"]["conv1"]["requant"]["shift"], dtype=np.int32)
    dense_mult = np.asarray(blobs["layers"]["dense0"]["requant"]["mult"], dtype=np.int32)
    dense_shift = np.asarray(blobs["layers"]["dense0"]["requant"]["shift"], dtype=np.int32)

    def fmt_int_array(name: str, arr: np.ndarray) -> str:
        arr = np.asarray(arr, dtype=np.int32).reshape(-1)
        xs = ", ".join(str(int(x)) for x in arr)
        return f"  localparam int signed {name} [0:{len(arr)-1}] = '{{{xs}}};"

    # File paths (repo-relative, so run sims from repo root)
    conv0_w = relpath(repo_root, blobs["layers"]["conv0"]["files"]["weights_memh"])
    conv0_b = relpath(repo_root, blobs["layers"]["conv0"]["files"]["bias_memh"])
    conv1_w = relpath(repo_root, blobs["layers"]["conv1"]["files"]["weights_memh"])
    conv1_b = relpath(repo_root, blobs["layers"]["conv1"]["files"]["bias_memh"])
    dense_w = relpath(repo_root, blobs["layers"]["dense0"]["files"]["weights_memh"])
    dense_b = relpath(repo_root, blobs["layers"]["dense0"]["files"]["bias_memh"])

    tv_img = relpath(repo_root, tv["files"]["images_memh"])
    tv_lab = relpath(repo_root, tv["files"]["labels_memh"])
    tv_log = relpath(repo_root, tv["files"]["logits_memh"])
    tv_prd = relpath(repo_root, tv["files"]["preds_memh"])
    n_test = int(tv["n"])

    gen_dir = repo_root / "rtl/generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    out_path = gen_dir / "13_model_params_pkg.sv"

    lines = []
    lines.append("`timescale 1ns/1ps")
    lines.append("// AUTO-GENERATED. DO NOT EDIT.")
    lines.append("// Generated from YAML architecture + exported TFLite quant/blobs.")
    lines.append("")
    lines.append("package model_params_pkg;")
    lines.append("")
    lines.append("  // ---- YAML-source-of-truth architecture ----")
    lines.append(f"  localparam int IN_H = {in_h};")
    lines.append(f"  localparam int IN_W = {in_w};")
    lines.append(f"  localparam int IN_C = {in_c};")
    lines.append(f"  localparam int K = {k};")
    lines.append(f"  localparam int PAD = {pad};")
    lines.append(f"  localparam int CONV0_OUT_C = {conv0_oc};")
    lines.append(f"  localparam int CONV1_OUT_C = {conv1_oc};")
    lines.append(f"  localparam int POOL_K = {int(pool0['pool'][0])};")
    lines.append(f"  localparam int POOL_S = {int(pool0['strides'][0])};")
    lines.append(f"  localparam int C0_H = {c0_h}; localparam int C0_W = {c0_w};")
    lines.append(f"  localparam int P0_H = {p0_h}; localparam int P0_W = {p0_w};")
    lines.append(f"  localparam int C1_H = {c1_h}; localparam int C1_W = {c1_w};")
    lines.append(f"  localparam int P1_H = {p1_h}; localparam int P1_W = {p1_w};")
    lines.append(f"  localparam int FLAT_LEN = {flat_len};")
    lines.append(f"  localparam int DENSE_OUT = {dense_out};")
    lines.append("")
    lines.append("  // ---- Quantization taps (from TFLite tensors) ----")
    lines.append(f"  localparam real INPUT_SCALE = {in_scale:.18e};")
    lines.append(f"  localparam int signed INPUT_ZP = {in_zp};")
    lines.append(f"  localparam real CONV0_OUT_SCALE = {conv0_out_scale:.18e};")
    lines.append(f"  localparam int signed CONV0_OUT_ZP = {conv0_out_zp};")
    lines.append(f"  localparam real POOL0_OUT_SCALE = {pool0_out_scale:.18e};")
    lines.append(f"  localparam int signed POOL0_OUT_ZP = {pool0_out_zp};")
    lines.append(f"  localparam real CONV1_OUT_SCALE = {conv1_out_scale:.18e};")
    lines.append(f"  localparam int signed CONV1_OUT_ZP = {conv1_out_zp};")
    lines.append(f"  localparam real POOL1_OUT_SCALE = {pool1_out_scale:.18e};")
    lines.append(f"  localparam int signed POOL1_OUT_ZP = {pool1_out_zp};")
    lines.append(f"  localparam real DENSE_OUT_SCALE = {dense_out_scale:.18e};")
    lines.append(f"  localparam int signed DENSE_OUT_ZP = {dense_out_zp};")
    lines.append("")
    lines.append("  // ---- Layout contract ----")
    lines.append('  localparam string CONV_W_LAYOUT = "HWIO";')
    lines.append('  localparam string DENSE_W_LAYOUT = "IO";')
    lines.append("")
    lines.append("  // ---- Per-channel zero_points + requant params ----")
    lines.append(fmt_int_array("CONV0_W_ZP", conv0_w_zp))
    lines.append(fmt_int_array("CONV1_W_ZP", conv1_w_zp))
    lines.append(fmt_int_array("DENSE0_W_ZP", dense_w_zp))
    lines.append("")
    lines.append(fmt_int_array("CONV0_MULT", conv0_mult))
    lines.append(fmt_int_array("CONV0_SHIFT", conv0_shift))
    lines.append(fmt_int_array("CONV1_MULT", conv1_mult))
    lines.append(fmt_int_array("CONV1_SHIFT", conv1_shift))
    lines.append(fmt_int_array("DENSE0_MULT", dense_mult))
    lines.append(fmt_int_array("DENSE0_SHIFT", dense_shift))
    lines.append("")
    lines.append("  // ---- ROM/test-vector file paths (repo-relative) ----")
    lines.append(f'  localparam string CONV0_W_MEMH = "{conv0_w}";')
    lines.append(f'  localparam string CONV0_B_MEMH = "{conv0_b}";')
    lines.append(f'  localparam string CONV1_W_MEMH = "{conv1_w}";')
    lines.append(f'  localparam string CONV1_B_MEMH = "{conv1_b}";')
    lines.append(f'  localparam string DENSE0_W_MEMH = "{dense_w}";')
    lines.append(f'  localparam string DENSE0_B_MEMH = "{dense_b}";')
    lines.append(f'  localparam string TV_IMAGES_MEMH = "{tv_img}";')
    lines.append(f'  localparam string TV_LABELS_MEMH = "{tv_lab}";')
    lines.append(f'  localparam string TV_LOGITS_MEMH = "{tv_log}";')
    lines.append(f'  localparam string TV_PREDS_MEMH = "{tv_prd}";')
    lines.append(f"  localparam int N_TEST = {n_test};")
    lines.append("")
    lines.append("endpackage")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated:", out_path)


if __name__ == "__main__":
    main()
