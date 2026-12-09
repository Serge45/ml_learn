import numpy as np
import pytest

from mnist.data import batch_iterator


@pytest.mark.parametrize("batch_size", [32, 128])
def test_batch_shapes_and_tail_batch(batch_size: int):
    total_samples = 0
    last_batch_size = None

    for labels, images in batch_iterator(batch_size=batch_size, shuffle=False):
        assert labels.ndim == 1
        assert images.ndim == 2
        assert labels.shape[0] == images.shape[0]
        assert labels.shape[0] <= batch_size
        assert images.shape[1] == 784
        assert np.issubdtype(labels.dtype, np.integer)
        assert labels.min() >= 0
        assert labels.max() <= 9

        total_samples += labels.shape[0]
        last_batch_size = labels.shape[0]

    with np.load("dataset/mnist.npz") as data:
        expected_samples = data["training_images"].shape[0]

    expected_last = expected_samples % batch_size or batch_size
    assert total_samples == expected_samples
    assert last_batch_size == expected_last


def test_deterministic_when_not_shuffled():
    it1 = batch_iterator(batch_size=32, shuffle=False)
    it2 = batch_iterator(batch_size=32, shuffle=False)

    labels1, images1 = next(it1)
    labels2, images2 = next(it2)

    np.testing.assert_array_equal(labels1, labels2)
    np.testing.assert_array_equal(images1, images2)
