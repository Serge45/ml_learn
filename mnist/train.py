import json
import numpy as np
from data import batch_iterator, Data
from ops import Linear, ReLU, SoftmaxCrossEntropy
from typing import List
from pathlib import Path

class SGD:
    def __init__(self, model, lr):
        self.model = model
        self.lr = lr

    def step(self, dLoss):
        for layer in reversed(self.model):
            dLoss = layer.backward(dLoss)
            if isinstance(layer, Linear):
                layer.w -= self.lr * layer.dw
                layer.b -= self.lr * layer.db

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
    min_step = 1e-4
    lr_patience = 2
    lr_factor = 0.5
    early_stop_patience = 5

    epochs = 20
    best_acc = 0.0
    no_improve_epochs = 0
    lr_no_improve = 0
    history = []
    optimizer = SGD(model, 0.1)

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
            optimizer.step(dLoss)

        print(f'Epoch {epoch}, Batch {n // batch_size - 1}:')
        print(f"Training result: Loss = {train_loss / n}, Accuracy = {train_acc / n}")

        validation_acc = 0
        val_n = 0
        for labels, images in batch_iterator(batch_size=batch_size, shuffle=False, data_type=Data.VALIDATION):
            x = images
            for layer in model:
                x = layer.forward(x)
            validation_acc += np.sum(np.argmax(x, axis=1) == labels)
            val_n += len(labels)
        
        acc = validation_acc / val_n
        epoch_train_loss = float(train_loss / n)
        epoch_train_acc = float(train_acc / n)
        print(f"Validation result: Accuracy = {acc}, best_acc = {best_acc}")

        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_train_loss,
                "train_acc": epoch_train_acc,
                "val_acc": float(acc),
                "lr": float(optimizer.lr),
            }
        )

        if acc > best_acc:
            best_acc = acc
            no_improve_epochs = 0
            lr_no_improve = 0
            if acc > 0.97:
                save_model(model, Path('model'))
        else:
            no_improve_epochs += 1
            lr_no_improve += 1

            if lr_no_improve >= lr_patience and optimizer.lr > min_step:
                optimizer.lr = max(min_step, optimizer.lr * lr_factor)
                lr_no_improve = 0
                print(f"Validation did not improve for {lr_patience} epochs; reducing step to {optimizer.lr}")

            if no_improve_epochs >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch} (best_acc = {best_acc})")
                break

    model_dir = Path('model')
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / 'history.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
