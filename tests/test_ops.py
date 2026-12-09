import numpy as np
import pytest

from mnist.ops import Linear, ReLU, SoftmaxCrossEntropy


def numerical_gradient(fn, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]

        x[idx] = orig + eps
        pos = fn(x)

        x[idx] = orig - eps
        neg = fn(x)

        x[idx] = orig
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


@pytest.fixture(autouse=True)
def set_random_seed():
    np.random.seed(42)


def test_linear_forward_shape_and_value():
    layer = Linear(4, 3)
    x = np.random.randn(5, 4)
    out = layer.forward(x)

    assert out.shape == (5, 3)
    np.testing.assert_allclose(out, x @ layer.w + layer.b)


def test_linear_backward_numerical_gradient():
    layer = Linear(4, 3)
    x = np.random.randn(5, 4)
    dout = np.random.randn(5, 3)

    layer.forward(x)
    dx = layer.backward(dout)

    num_dx = numerical_gradient(lambda inp: np.sum(layer.forward(inp) * dout), x.copy())

    def loss_w(_):
        return np.sum(layer.forward(x) * dout)

    num_dw = numerical_gradient(loss_w, layer.w)
    num_db = numerical_gradient(loss_w, layer.b)

    np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(layer.dw, num_dw, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(layer.db, num_db, rtol=1e-5, atol=1e-6)


def test_linear_bias_gradient_shape_matches_bias():
    layer = Linear(4, 3)
    x = np.random.randn(5, 4)
    dout = np.random.randn(5, 3)
    layer.forward(x)
    layer.backward(dout)

    assert layer.db.shape == layer.b.shape


def test_relu_forward():
    relu = ReLU()
    x = np.array([[-2.0, 0.0, 3.5], [1.0, -0.5, 0.0]])
    out = relu.forward(x)
    expected = np.array([[0.0, 0.0, 3.5], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(out, expected)


def test_relu_backward_numerical_gradient():
    relu = ReLU()
    x = np.array([[-1.2, 0.8, 2.3], [0.4, -0.7, 1.5]])
    dout = np.array([[0.5, -1.0, 2.0], [1.5, 0.3, -0.8]])

    relu.forward(x)
    dx = relu.backward(dout)
    num_dx = numerical_gradient(lambda inp: np.sum(relu.forward(inp) * dout), x.copy())
    np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-6)


def test_softmax_cross_entropy_numerical_stability():
    criterion = SoftmaxCrossEntropy()
    logits = np.array([[1000.0, 1001.0, 999.0], [500.0, 500.0, 500.0]])
    y = np.array([1, 0])

    loss = criterion.forward(logits, y)
    assert np.isfinite(loss)
    assert loss > 0.0


def test_softmax_cross_entropy_backward_numerical_gradient():
    criterion = SoftmaxCrossEntropy()
    logits = np.random.randn(6, 4)
    y = np.array([0, 3, 1, 2, 1, 0])

    criterion.forward(logits, y)
    dx = criterion.backward()
    num_dx = numerical_gradient(lambda inp: criterion.forward(inp, y), logits.copy())

    np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-6)


def test_two_layer_mlp_end_to_end_backward():
    fc1 = Linear(6, 5)
    relu = ReLU()
    fc2 = Linear(5, 3)
    criterion = SoftmaxCrossEntropy()

    x = np.random.randn(4, 6)
    y = np.array([0, 2, 1, 2])

    def forward_loss():
        h = relu.forward(fc1.forward(x))
        logits = fc2.forward(h)
        return criterion.forward(logits, y)

    forward_loss()
    dlogits = criterion.backward()
    dh = fc2.backward(dlogits)
    dx1 = relu.backward(dh)
    dx = fc1.backward(dx1)

    num_dw1 = numerical_gradient(lambda _: forward_loss(), fc1.w)
    num_dw2 = numerical_gradient(lambda _: forward_loss(), fc2.w)
    num_dx = numerical_gradient(
        lambda inp: criterion.forward(fc2.forward(relu.forward(fc1.forward(inp))), y),
        x.copy(),
    )

    np.testing.assert_allclose(fc1.dw, num_dw1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(fc2.dw, num_dw2, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dx, num_dx, rtol=1e-5, atol=1e-6)
