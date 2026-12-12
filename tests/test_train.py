import sys
from pathlib import Path

import numpy as np
import pytest

MNIST_DIR = str(Path(__file__).resolve().parent.parent / "mnist")
if MNIST_DIR not in sys.path:
    sys.path.insert(0, MNIST_DIR)

from app import softmax
from ops import Linear, ReLU, SoftmaxCrossEntropy
from train import SGD, Adam, AdamW, load_model, save_model


def test_save_and_load_model(tmp_path: Path):
    np.random.seed(42)
    model = [Linear(16, 8), ReLU(), Linear(8, 4)]
    model[0].b = np.random.randn(8)
    model[2].b = np.random.randn(4)

    save_dir = tmp_path / "nested" / "model_weights"
    save_model(model, save_dir)

    assert save_dir.exists()
    assert (save_dir / "layer_0_w.npy").exists()
    assert (save_dir / "layer_0_b.npy").exists()
    assert (save_dir / "layer_2_w.npy").exists()
    assert (save_dir / "layer_2_b.npy").exists()

    restored = [Linear(16, 8), ReLU(), Linear(8, 4)]
    load_model(restored, save_dir)

    np.testing.assert_array_equal(restored[0].w, model[0].w)
    np.testing.assert_array_equal(restored[0].b, model[0].b)
    np.testing.assert_array_equal(restored[2].w, model[2].w)
    np.testing.assert_array_equal(restored[2].b, model[2].b)


@pytest.mark.parametrize(
    ("opt_cls", "lr"),
    [
        (SGD, 0.2),
        (Adam, 0.05),
        (AdamW, 0.05),
    ],
)
def test_training_loop_reduces_loss(opt_cls, lr):
    np.random.seed(123)
    x = np.random.randn(16, 10)
    y = np.random.randint(0, 3, size=16)

    model = [Linear(10, 8), ReLU(), Linear(8, 3)]
    criterion = SoftmaxCrossEntropy()
    optimizer = opt_cls(model, lr=lr)

    losses = []
    for _ in range(40):
        out = x
        for layer in model:
            out = layer.forward(out)
        loss = criterion.forward(out, y)
        losses.append(loss)

        optimizer.step(criterion.backward())

    assert losses[-1] < losses[0] * 0.5


def test_adamw_weight_decay_shrinks_weights_more_than_adam():
    np.random.seed(7)
    x = np.random.randn(8, 6)
    y = np.zeros(8, dtype=int)

    model_adam = [Linear(6, 3)]
    model_adamw = [Linear(6, 3)]
    model_adamw[0].w = model_adam[0].w.copy()
    model_adamw[0].b = model_adam[0].b.copy()

    opt_adam = Adam(model_adam, lr=0.05)
    opt_adamw = AdamW(model_adamw, lr=0.05, weight_decay=0.5)
    c1, c2 = SoftmaxCrossEntropy(), SoftmaxCrossEntropy()

    c1.forward(model_adam[0].forward(x), y)
    c2.forward(model_adamw[0].forward(x), y)

    opt_adam.step(c1.backward())
    opt_adamw.step(c2.backward())

    assert np.linalg.norm(model_adamw[0].w) < np.linalg.norm(model_adam[0].w)
    np.testing.assert_allclose(model_adamw[0].b, model_adam[0].b)


def test_app_softmax_properties():
    logits = np.array([[1000.0, 1001.0, 999.0], [-5.0, 0.0, 5.0]])
    probs = softmax(logits)

    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(2), rtol=1e-6)
