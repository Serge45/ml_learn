from pathlib import Path
import numpy as np
from data import batch_iterator, Data
from ops import Linear, ReLU
from train import load_model

model = [
    Linear(784, 128),
    ReLU(),
    Linear(128, 10),
]

load_model(model, Path('model'))
test_acc = 0
test_n = 0

for labels, images in batch_iterator(batch_size=32, data_type=Data.TEST):
    x = images
    for layer in model:
        x = layer.forward(x)
    test_acc += np.sum(np.argmax(x, axis=1) == labels)
    test_n += len(labels)

print(f"Test result: Accuracy = {test_acc / test_n}")
