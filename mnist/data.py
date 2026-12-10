import numpy as np
from enum import Enum

class Data(Enum):
    TRAIN = 0
    VALIDATION = 1
    TEST = 2


def batch_iterator(batch_size: int = 32, shuffle: bool = True, data_type: Data = Data.TRAIN):
    with np.load('dataset/mnist.npz') as data:
        data_key_map = {Data.TRAIN: 'training', Data.VALIDATION: 'validation', Data.TEST: 'test'}
        images = data[f'{data_key_map[data_type]}_images']
        labels = data[f'{data_key_map[data_type]}_labels']
        num_samples: int = images.shape[0]
        indices = np.arange(num_samples)

        if shuffle:
            np.random.shuffle(indices)

        for i in range(0, num_samples, batch_size):
            batch_indices = indices[i: i + batch_size]
            n = len(batch_indices)
            yield np.argmax(labels[batch_indices].reshape(n, -1), axis=1), images[batch_indices].reshape(n, -1)

if __name__ == "__main__":
    batch_size = 32
    for i in batch_iterator(batch_size=32):
        label_shapes, image_shapes = i[0].shape, i[1].shape
        assert label_shapes[0] <= batch_size and image_shapes[0] <= batch_size
