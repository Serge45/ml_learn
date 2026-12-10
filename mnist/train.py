import numpy as np
from data import batch_iterator, Data
from ops import Linear, ReLU, SoftmaxCrossEntropy
from typing import List
from pathlib import Path

def save_model(model: List, folder_path: Path) -> None:
    if not folder_path.exists():
        folder_path.mkdir(parents=True, exist_ok=True)

    for i, layer in enumerate(model):
        if hasattr(layer, 'w') and hasattr(layer, 'b'):
            w_path = folder_path / f'layer_{i}_w.npy'
            b_path = folder_path / f'layer_{i}_b.npy'
            np.save(w_path, layer.w)
            np.save(b_path, layer.b)

def load_model(model: List, folder_path: Path) -> None:
    for i, layer in enumerate(model):
        if hasattr(layer, 'w') and hasattr(layer, 'b'):
            w_path = folder_path / f'layer_{i}_w.npy'
            b_path = folder_path / f'layer_{i}_b.npy'
            layer.w = np.load(w_path)
            layer.b = np.load(b_path)

if __name__ == '__main__':
    model = [
        Linear(784, 128),
        ReLU(),
        Linear(128, 10),
    ]
    criterion = SoftmaxCrossEntropy()

    batch_size = 32
    step = 0.1
    epochs = 20

    for epoch in range(epochs):
        train_loss = 0
        train_acc = 0
        n = 0
        for labels, images in batch_iterator(batch_size, shuffle=True):
            x = images
            for layer in model:
                x = layer.forward(x)
            
            loss = criterion.forward(x, labels)
            train_loss += loss * len(labels)
            train_acc += np.sum(np.argmax(x, axis=1) == labels)
            n += len(labels)
            dLoss = criterion.backward()
            dL1 = model[2].backward(dLoss)
            model[2].w -= step * model[2].dw
            model[2].b -= step * model[2].db
            dL0 = model[1].backward(dL1)
            dL = model[0].backward(dL0)
            model[0].w -= step * model[0].dw
            model[0].b -= step * model[0].db

        print(f'Epoch {epoch}, Batch {n // batch_size - 1}:')
        print(f"Training result: Loss = {train_loss / n}, Accuracy = {train_acc / n}")

    validation_acc = 0
    val_n = 0
    for labels, images in batch_iterator(batch_size, Data.VALIDATION):
        x = images
        for layer in model:
            x = layer.forward(x)
        validation_acc += np.sum(np.argmax(x, axis=1) == labels)
        val_n += len(labels)
    
    acc = validation_acc / val_n
    print(f"Validation result: Accuracy = {acc}")

    if acc > 0.97:
        save_model(model, Path('model'))
