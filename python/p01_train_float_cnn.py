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


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_mnist() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    # normalize to [0,1], add channel dim -> NHWC
    x_train = (x_train.astype(np.float32) / 255.0)[..., None]
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]
    return (x_train, y_train.astype(np.int64)), (x_test, y_test.astype(np.int64))


def build_model(arch: Dict[str, Any]) -> tf.keras.Model:
    input_shape = tuple(arch["model"]["input_shape"])
    layers = arch["layers"]

    inputs = tf.keras.Input(shape=input_shape, name="input")
    x = inputs

    for layer in layers:
        t = layer["type"].lower()
        name = layer["name"]
        if t == "conv2d":
            k = tuple(layer["kernel"])
            s = tuple(layer["strides"])
            padding = layer["padding"].lower()
            filters = int(layer["filters"])
            x = tf.keras.layers.Conv2D(
                filters=filters,
                kernel_size=k,
                strides=s,
                padding=padding,
                activation=None,
                use_bias=True,
                name=name,
            )(x)
            act = layer.get("activation", "NONE").upper()
            if act == "RELU":
                x = tf.keras.layers.ReLU(name=f"{name}_relu")(x)
            elif act != "NONE":
                raise ValueError(f"Unsupported activation: {act}")

        elif t == "maxpool2d":
            pool = tuple(layer["pool"])
            s = tuple(layer["strides"])
            padding = layer["padding"].lower()
            if padding != "valid":
                raise ValueError("This demo expects VALID pooling.")
            x = tf.keras.layers.MaxPool2D(
                pool_size=pool, strides=s, padding=padding, name=name
            )(x)

        elif t == "dense":
            units = int(layer["units"])
            x = tf.keras.layers.Flatten(name="flatten")(x)
            x = tf.keras.layers.Dense(units, activation=None, use_bias=True, name=name)(x)
            act = layer.get("activation", "NONE").upper()
            if act != "NONE":
                raise ValueError("Dense activation must be NONE for this demo (logits).")

        else:
            raise ValueError(f"Unsupported layer type: {t}")

    model = tf.keras.Model(inputs=inputs, outputs=x, name=arch["model"]["name"])
    return model


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    settings = ProjectSettings(**load_yaml(repo_root / "config/01_project_settings.yaml"))
    arch = load_yaml(repo_root / "config/02_model_arch.yaml")

    set_seeds(settings.seed)

    (x_train, y_train), (x_test, y_test) = load_mnist()

    model = build_model(arch)
    # logits loss
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    model.summary()

    model.fit(
        x_train, y_train,
        validation_split=0.1,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[FLOAT] test_acc={test_acc:.4f}, test_loss={test_loss:.4f}")

    out_dir = repo_root / settings.build_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "12_model_float.keras"
    model.save(model_path)
    print(f"Saved float model: {model_path}")

    # Save quick metadata
    meta = {
        "float_test_acc": float(test_acc),
        "epochs": settings.epochs,
        "batch_size": settings.batch_size,
        "seed": settings.seed,
    }
    (out_dir / "12_model_float.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote:", out_dir / "12_model_float.meta.json")


if __name__ == "__main__":
    main()
