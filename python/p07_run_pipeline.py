from __future__ import annotations

import subprocess
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run(["python", str(repo_root / "python/p01_train_float_cnn.py")])
    run(["python", str(repo_root / "python/p02_convert_to_int8_tflite.py")])
    run(["python", str(repo_root / "python/p03_export_model_blobs.py")])
    run(["python", str(repo_root / "python/p04_export_test_vectors.py")])
    run(["python", str(repo_root / "python/p05_emit_model_params_pkg.py")])
    run(["python", str(repo_root / "python/p06_smoke_test_python.py")])
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
