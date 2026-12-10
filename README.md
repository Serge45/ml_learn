# MNIST From Scratch (Pure NumPy)

English | [繁體中文](README.zh-TW.md)

A pure **NumPy** implementation of an MNIST handwritten digit classifier built from scratch—no PyTorch or TensorFlow. Includes forward/backward neural network operators, batch data loading, training & evaluation scripts, numerical gradient verification tests, and a zero-dependency local Web GUI for visualizing predictions and learned weights.

---

## ✨ Highlights

* **Handcrafted Operators**: Implements `Linear`, `ReLU`, and numerically stable `SoftmaxCrossEntropy` with `forward` / `backward` passes and full matrix-calculus derivation notes.
* **End-to-End Training & Evaluation**: Supports train / validation / test splits and automatically saves weights to `model/` when validation accuracy exceeds `0.97` (achieving **97.61%** test accuracy).
* **Rigorous Unit Tests**: Uses `pytest` with central-difference numerical gradient checking to verify every layer and the end-to-end MLP (18 tests total).
* **Interactive Local Web GUI**: Powered by Python's built-in `http.server` and HTML5 Canvas (zero extra GUI dependencies):
  * Browse all 10,000 test images with predicted labels and Softmax probability distributions (supports keyboard navigation, random sampling, and an "Errors Only" filter).
  * **Weight Feature Visualization**: Renders all 128 hidden neuron filters (`Linear(784, 128)`) and composite class templates (`W1 @ W2`) as 28×28 maps to inspect learned strokes and patterns.

---

## 📁 Project Structure

```text
ml_learn/
├── dataset/
│   └── mnist.npz          # MNIST dataset (train: 50,000 / val: 10,000 / test: 10,000)
├── mnist/
│   ├── ops.py             # Linear, ReLU, SoftmaxCrossEntropy implementations
│   ├── data.py            # Data enum and batch_iterator
│   ├── train.py           # Training, validation, and save_model / load_model
│   ├── test.py            # Test set evaluation script
│   └── app.py             # Local Web GUI (prediction viewer + weight visualization)
├── model/                 # Saved .npy weights after training (gitignored)
├── tests/
│   ├── test_ops.py        # Operator & end-to-end numerical gradient checks
│   ├── test_data.py       # Data split & shuffle tests
│   └── test_train.py      # Model save/load, training convergence & softmax tests
├── pytest.ini
├── README.md
├── README.zh-TW.md
└── .gitignore
```

---

## 🚀 Quick Start

### 1. Prerequisites
* Python 3.10+
* `numpy`, `pytest`

```bash
python3 -m venv venv
venv/bin/pip install numpy pytest
```

> Make sure `dataset/mnist.npz` is placed under `dataset/` at the project root (containing `training_images`, `training_labels`, `validation_images`, `validation_labels`, `test_images`, and `test_labels`).

### 2. Train the Model
Run from the project root (`Linear(784, 128) -> ReLU -> Linear(128, 10)`, 10 epochs):

```bash
venv/bin/python mnist/train.py
```

If validation accuracy exceeds `0.97`, the trained weights are saved to `model/`.

### 3. Evaluate on Test Set
```bash
venv/bin/python mnist/test.py
```

### 4. Launch the Web GUI Viewer
```bash
venv/bin/python mnist/app.py
```
Open `http://127.0.0.1:8000` in your browser:
* **Test Samples & Predictions**: Use `←` / `→` to navigate, `R` for a random sample, or toggle "Errors Only" for error analysis.
* **Weight Visualization**: Switch tabs to inspect the 0–9 class templates and all 128 hidden neuron 28×28 weight maps.

---

## 🧪 Running Tests

```bash
venv/bin/pytest -v
```

Test coverage includes:
* Central-difference numerical gradient checks for `Linear`, `ReLU`, `SoftmaxCrossEntropy`, and the 2-layer MLP
* `Data.TRAIN` / `Data.VALIDATION` / `Data.TEST` batch shapes, tail-batch handling, and shuffling
* `save_model` / `load_model` consistency and synthetic training convergence
