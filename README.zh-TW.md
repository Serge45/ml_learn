# MNIST From Scratch (Pure NumPy)

[English](README.md) | 繁體中文

一個完全使用 **純 NumPy** 從零手刻的 MNIST 手寫數字辨識專案——不依賴 PyTorch 或 TensorFlow，包含前後向傳播算子、資料批次載入、訓練與評估腳本、數值梯度驗證測試，以及一個免額外套件的本地 Web GUI 視覺化工具。

---

## ✨ 專案亮點

* **手刻神經網路算子**：實作 `Linear`、`ReLU` 與數值穩定版 `SoftmaxCrossEntropy` 的 `forward` / `backward`，並附完整矩陣微分推導註解。
* **完整訓練與評估流程**：支援訓練集 / 驗證集 / 測試集切分，驗證準確率達標（`> 0.97`）時自動儲存權重至 `model/`（實測 Test Accuracy 約 **97.61%**）。
* **嚴謹的單元測試**：使用 `pytest` 與中央差分（Numerical Gradient Checking）驗證每一層與端到端 MLP 的梯度正確性（共 18 項測試）。
* **互動式本地 Web GUI**：基於 Python 內建 `http.server` 與 HTML5 Canvas，無需安裝任何 GUI 框架即可：
  * 瀏覽 10,000 筆 Test 影像、預測結果與 Softmax 機率分佈（支援鍵盤切換、隨機抽樣與「只看預測錯誤」模式）。
  * **權重特徵視覺化**：還原 `Linear(784, 128)` 隱藏神經元權重與 `W1 @ W2` 類別綜合模板，直觀觀察模型學到的筆畫與邊緣特徵。

---

## 📁 目錄結構

```text
ml_learn/
├── dataset/
│   └── mnist.npz          # MNIST 資料集 (train: 50,000 / val: 10,000 / test: 10,000)
├── mnist/
│   ├── ops.py             # Linear, ReLU, SoftmaxCrossEntropy 實作
│   ├── data.py            # Data enum 與 batch_iterator
│   ├── train.py           # 訓練、驗證與 save_model / load_model
│   ├── test.py            # 測試集評估腳本
│   └── app.py             # 本地 Web GUI（預測檢視 + 權重特徵視覺化）
├── model/                 # 訓練後儲存的 .npy 權重（已列入 .gitignore）
├── tests/
│   ├── test_ops.py        # 算子與端到端數值梯度測試
│   ├── test_data.py       # 資料批次與 shuffle 測試
│   └── test_train.py      # 模型存取、訓練收斂與 softmax 測試
├── pytest.ini
├── README.md
├── README.zh-TW.md
└── .gitignore
```

---

## 🚀 快速開始

### 1. 環境需求
* Python 3.10+
* `numpy`、`pytest`

```bash
python3 -m venv venv
venv/bin/pip install numpy pytest
```

> 請確認 `dataset/mnist.npz` 已放置於專案根目錄的 `dataset/` 下（內含 `training_images`、`training_labels`、`validation_images`、`validation_labels`、`test_images`、`test_labels`）。

### 2. 訓練模型
從專案根目錄執行（`Linear(784, 128) -> ReLU -> Linear(128, 10)`，共 10 個 epochs）：

```bash
venv/bin/python mnist/train.py
```

訓練完成後若驗證集準確率高於 `0.97`，會自動將權重存至 `model/`。

### 3. 測試集評估
```bash
venv/bin/python mnist/test.py
```

### 4. 啟動視覺化 GUI
```bash
venv/bin/python mnist/app.py
```
啟動後用瀏覽器開啟 `http://127.0.0.1:8000`：
* **Test 樣本與預測**：可使用 `←` / `→` 切換圖片、`R` 隨機抽樣，或開啟「只看預測錯誤」進行錯誤分析。
* **權重特徵視覺化**：切換分頁即可查看 0–9 類別綜合模板與 128 個隱藏神經元的 28×28 權重圖。

---

## 🧪 執行測試

```bash
venv/bin/pytest -v
```

測試涵蓋：
* `Linear`、`ReLU`、`SoftmaxCrossEntropy` 及雙層 MLP 的中央差分梯度檢查
* `Data.TRAIN` / `Data.VALIDATION` / `Data.TEST` 批次形狀、尾端截斷與 `shuffle` 行為
* `save_model` / `load_model` 存取一致性與小型訓練收斂驗證
