import numpy as np

def batch_iterator(batch_size: int = 32, shuffle: bool = True):
    with np.load('dataset/mnist.npz') as data:
        images = data['training_images']
        labels = data['training_labels']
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
