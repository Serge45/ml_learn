import sys
from pathlib import Path

import numpy as np

MNIST_DIR = str(Path(__file__).resolve().parent.parent / "mnist")
if MNIST_DIR not in sys.path:
    sys.path.insert(0, MNIST_DIR)

from app import softmax
from ops import Linear, ReLU, SoftmaxCrossEntropy
from train import load_model, save_model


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


def test_training_loop_reduces_loss():
    np.random.seed(123)
    x = np.random.randn(16, 10)
    y = np.random.randint(0, 3, size=16)

    model = [Linear(10, 8), ReLU(), Linear(8, 3)]
    criterion = SoftmaxCrossEntropy()
    lr = 0.2

    losses = []
    for _ in range(40):
        out = x
        for layer in model:
            out = layer.forward(out)
        loss = criterion.forward(out, y)
        losses.append(loss)

        grad = criterion.backward()
        for layer in reversed(model):
            grad = layer.backward(grad)
            if isinstance(layer, Linear):
                layer.w -= lr * layer.dw
                layer.b -= lr * layer.db

    assert losses[-1] < losses[0] * 0.5


def test_app_softmax_properties():
    logits = np.array([[1000.0, 1001.0, 999.0], [-5.0, 0.0, 5.0]])
    probs = softmax(logits)

    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(2), rtol=1e-6)
