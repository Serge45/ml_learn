import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from ops import Linear, ReLU
from train import load_model


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MNIST Test Viewer</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
      padding: 28px 16px;
    }
    .container {
      width: 100%;
      max-width: 780px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 24px;
      box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
      margin-bottom: 20px;
    }
    h1 { margin: 0; font-size: 1.35rem; }
    .stats {
      font-size: 0.9rem;
      color: var(--muted);
    }
    .stats strong { color: var(--accent); }
    .main {
      display: grid;
      grid-template-columns: 280px 1fr;
      gap: 24px;
      align-items: start;
    }
    @media (max-width: 680px) {
      .main { grid-template-columns: 1fr; }
    }
    .canvas-box {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
    }
    canvas {
      width: 280px;
      height: 280px;
      border: 2px solid var(--border);
      border-radius: 10px;
      background: #000;
      image-rendering: pixelated;
    }
    .badges {
      display: flex;
      gap: 10px;
      width: 100%;
      justify-content: center;
      flex-wrap: wrap;
    }
    .badge {
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      background: #0f172a;
      border: 1px solid var(--border);
    }
    .badge.ok { border-color: var(--ok); color: var(--ok); }
    .badge.err { border-color: var(--err); color: var(--err); }
    .probs h2 {
      margin: 0 0 12px;
      font-size: 1rem;
      color: var(--muted);
      font-weight: 500;
    }
    .prob-row {
      display: grid;
      grid-template-columns: 22px 1fr 56px;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
      font-size: 0.9rem;
    }
    .bar-bg {
      height: 12px;
      background: #0f172a;
      border-radius: 6px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      background: var(--accent);
      border-radius: 6px;
      transition: width 0.15s ease;
    }
    .bar-fill.is-pred { background: var(--ok); }
    .bar-fill.is-wrong-pred { background: var(--err); }
    .controls {
      margin-top: 22px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
    }
    .btn-group {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      align-items: center;
    }
    button {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.9rem;
      cursor: pointer;
    }
    button:hover { border-color: var(--accent); color: var(--accent); }
    button.active { background: var(--err); border-color: var(--err); color: #fff; }
    .tabs {
      display: flex;
      gap: 8px;
    }
    .tab-btn.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #0f172a;
      font-weight: 600;
    }
    .hidden { display: none; }
    .weights-section h2 {
      margin: 0 0 8px;
      font-size: 1.05rem;
    }
    .weights-desc {
      margin: 0 0 14px;
      font-size: 0.85rem;
      color: var(--muted);
      line-height: 1.5;
    }
    .legend {
      display: flex;
      gap: 14px;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 14px;
      align-items: center;
    }
    .legend-dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 4px;
    }
    .template-grid {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 12px;
      margin-bottom: 24px;
    }
    .filter-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(56px, 1fr));
      gap: 8px;
    }
    .weight-card {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
      cursor: pointer;
    }
    .weight-card:hover { border-color: var(--accent); }
    .weight-card canvas {
      width: 100%;
      height: auto;
      aspect-ratio: 1;
      border: none;
      border-radius: 4px;
    }
    .weight-card span {
      font-size: 0.75rem;
      color: var(--muted);
    }
    .chart-wrap {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }
    #history-canvas {
      width: 100%;
      height: 320px;
      border: none;
      background: transparent;
      image-rendering: auto;
    }
    .history-empty {
      color: var(--muted);
      padding: 24px 0;
      text-align: center;
      font-size: 0.95rem;
    }
    input[type="number"] {
      width: 90px;
      padding: 7px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>MNIST Test Dataset Viewer</h1>
      <div class="tabs">
        <button class="tab-btn active" id="tab-samples">Test 樣本與預測</button>
        <button class="tab-btn" id="tab-weights">權重特徵視覺化</button>
        <button class="tab-btn" id="tab-history">訓練曲線</button>
      </div>
      <div class="stats" id="stats">載入中...</div>
    </header>

    <div id="view-samples">
    <div class="main">
      <div class="canvas-box">
        <canvas id="digit-canvas" width="28" height="28"></canvas>
        <div class="badges">
          <span class="badge" id="label-badge">Label: -</span>
          <span class="badge" id="pred-badge">Pred: -</span>
          <span class="badge" id="status-badge">-</span>
        </div>
      </div>

      <div class="probs">
        <h2>各類別預測機率 (Softmax)</h2>
        <div id="prob-bars"></div>
      </div>
    </div>

    <div class="controls">
      <div class="btn-group">
        <button id="prev-btn">← 上一張</button>
        <button id="next-btn">下一張 →</button>
        <button id="rand-btn">隨機 (R)</button>
        <button id="err-toggle">只看預測錯誤</button>
      </div>
      <div class="btn-group">
        <span id="idx-label" style="color: var(--muted); font-size: 0.9rem;">#0</span>
        <input type="number" id="jump-input" min="0" value="0" />
        <button id="jump-btn">跳轉</button>
      </div>
    </div>
    </div>

    <div id="view-weights" class="hidden weights-section">
      <h2>類別綜合模板 (W1 @ W2：數字 0–9)</h2>
      <p class="weights-desc">將第一層與第二層權重相乘後還原成 28×28，可看出模型對各數字的整體線性特徵印象。</p>
      <div class="legend">
        <span><i class="legend-dot" style="background:#38bdf8"></i>正權重（亮部加分）</span>
        <span><i class="legend-dot" style="background:#000; border:1px solid #475569"></i>接近 0</span>
        <span><i class="legend-dot" style="background:#fb7185"></i>負權重（亮部扣分）</span>
      </div>
      <div class="template-grid" id="template-grid"></div>

      <h2>第一層隱藏神經元權重 (Linear(784, 128))</h2>
      <p class="weights-desc">每個 28×28 小圖代表一個隱藏神經元學到的筆畫 / 邊緣偵測器。</p>
      <div class="filter-grid" id="filter-grid"></div>
    </div>

    <div id="view-history" class="hidden weights-section">
      <h2>Training vs Validation Accuracy</h2>
      <p class="weights-desc" id="history-summary">比較每個 Epoch 的訓練與驗證準確率變化。</p>
      <div class="legend">
        <span><i class="legend-dot" style="background:#38bdf8"></i>Training Accuracy</span>
        <span><i class="legend-dot" style="background:#22c55e"></i>Validation Accuracy</span>
      </div>
      <div class="chart-wrap">
        <canvas id="history-canvas" width="700" height="320"></canvas>
        <div id="history-empty" class="history-empty hidden">找不到 model/history.json，請先執行 <code>venv/bin/python mnist/train.py</code>。</div>
      </div>
    </div>
  </div>

  <script>
    const canvas = document.getElementById("digit-canvas");
    const ctx = canvas.getContext("2d");
    const statsEl = document.getElementById("stats");
    const labelBadge = document.getElementById("label-badge");
    const predBadge = document.getElementById("pred-badge");
    const statusBadge = document.getElementById("status-badge");
    const probBarsEl = document.getElementById("prob-bars");
    const idxLabel = document.getElementById("idx-label");
    const jumpInput = document.getElementById("jump-input");
    const errToggleBtn = document.getElementById("err-toggle");
    const viewSamples = document.getElementById("view-samples");
    const viewWeights = document.getElementById("view-weights");
    const viewHistory = document.getElementById("view-history");
    const tabSamples = document.getElementById("tab-samples");
    const tabWeights = document.getElementById("tab-weights");
    const tabHistory = document.getElementById("tab-history");

    let currentPos = 0;
    let totalSamples = 10000;
    let errorIndices = [];
    let errorsOnly = false;
    let weightsLoaded = false;
    let historyLoaded = false;

    function drawWeightMap(targetCanvas, weights) {
      const c = targetCanvas.getContext("2d");
      const imgData = c.createImageData(28, 28);
      let maxAbs = 1e-8;
      for (let i = 0; i < 784; i++) {
        const a = Math.abs(weights[i]);
        if (a > maxAbs) maxAbs = a;
      }
      for (let i = 0; i < 784; i++) {
        const v = weights[i] / maxAbs;
        const p = i * 4;
        if (v >= 0) {
          imgData.data[p] = Math.round(56 * v);
          imgData.data[p + 1] = Math.round(189 * v);
          imgData.data[p + 2] = Math.round(248 * v);
        } else {
          const n = -v;
          imgData.data[p] = Math.round(251 * n);
          imgData.data[p + 1] = Math.round(113 * n);
          imgData.data[p + 2] = Math.round(133 * n);
        }
        imgData.data[p + 3] = 255;
      }
      c.putImageData(imgData, 0, 0);
    }

    async function loadWeights() {
      if (weightsLoaded) return;
      const res = await fetch("/api/weights");
      const data = await res.json();

      const templateGrid = document.getElementById("template-grid");
      templateGrid.innerHTML = "";
      data.class_templates.forEach((tpl, digit) => {
        const card = document.createElement("div");
        card.className = "weight-card";
        const c = document.createElement("canvas");
        c.width = 28;
        c.height = 28;
        drawWeightMap(c, tpl);
        const label = document.createElement("span");
        label.textContent = `Digit ${digit}`;
        card.appendChild(c);
        card.appendChild(label);
        templateGrid.appendChild(card);
      });

      const filterGrid = document.getElementById("filter-grid");
      filterGrid.innerHTML = "";
      data.w1.forEach((w, idx) => {
        const card = document.createElement("div");
        card.className = "weight-card";
        const c = document.createElement("canvas");
        c.width = 28;
        c.height = 28;
        drawWeightMap(c, w);
        const label = document.createElement("span");
        label.textContent = `#${idx}`;
        card.appendChild(c);
        card.appendChild(label);
        filterGrid.appendChild(card);
      });

      weightsLoaded = true;
    }

    function drawHistoryChart(history) {
      const hCanvas = document.getElementById("history-canvas");
      const hCtx = hCanvas.getContext("2d");
      const W = hCanvas.width;
      const H = hCanvas.height;
      const pad = { top: 20, right: 24, bottom: 36, left: 52 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      hCtx.clearRect(0, 0, W, H);

      const allVals = history.flatMap((d) => [d.train_acc, d.val_acc]);
      const minY = Math.max(0, Math.floor(Math.min(...allVals) * 20) / 20 - 0.02);
      const maxY = 1.0;
      const xCount = Math.max(1, history.length - 1);

      const toX = (i) => pad.left + (history.length === 1 ? plotW / 2 : (i / xCount) * plotW);
      const toY = (v) => pad.top + ((maxY - v) / (maxY - minY || 1)) * plotH;

      hCtx.strokeStyle = "#334155";
      hCtx.fillStyle = "#94a3b8";
      hCtx.font = "12px sans-serif";
      hCtx.lineWidth = 1;

      const ticks = 5;
      for (let t = 0; t <= ticks; t++) {
        const val = minY + ((maxY - minY) * t) / ticks;
        const y = toY(val);
        hCtx.beginPath();
        hCtx.moveTo(pad.left, y);
        hCtx.lineTo(W - pad.right, y);
        hCtx.stroke();
        hCtx.textAlign = "right";
        hCtx.fillText(`${(val * 100).toFixed(1)}%`, pad.left - 8, y + 4);
      }

      hCtx.textAlign = "center";
      history.forEach((d, i) => {
        if (history.length <= 12 || i % 2 === 0 || i === history.length - 1) {
          hCtx.fillText(`${d.epoch}`, toX(i), H - 12);
        }
      });

      function drawLine(key, color) {
        hCtx.strokeStyle = color;
        hCtx.fillStyle = color;
        hCtx.lineWidth = 2.5;
        hCtx.beginPath();
        history.forEach((d, i) => {
          const x = toX(i);
          const y = toY(d[key]);
          if (i === 0) hCtx.moveTo(x, y);
          else hCtx.lineTo(x, y);
        });
        hCtx.stroke();
        history.forEach((d, i) => {
          hCtx.beginPath();
          hCtx.arc(toX(i), toY(d[key]), 3.5, 0, Math.PI * 2);
          hCtx.fill();
        });
      }

      drawLine("train_acc", "#38bdf8");
      drawLine("val_acc", "#22c55e");
    }

    async function loadHistory() {
      if (historyLoaded) return;
      const res = await fetch("/api/history");
      const data = await res.json();
      const history = data.history || [];
      const hCanvas = document.getElementById("history-canvas");
      const emptyEl = document.getElementById("history-empty");
      const summaryEl = document.getElementById("history-summary");

      if (history.length === 0) {
        hCanvas.classList.add("hidden");
        emptyEl.classList.remove("hidden");
      } else {
        hCanvas.classList.remove("hidden");
        emptyEl.classList.add("hidden");
        const last = history[history.length - 1];
        const bestVal = Math.max(...history.map((d) => d.val_acc));
        summaryEl.textContent = `共 ${history.length} 個 Epochs｜最終 Train Acc: ${(last.train_acc * 100).toFixed(2)}%｜最高 Val Acc: ${(bestVal * 100).toFixed(2)}%`;
        drawHistoryChart(history);
      }
      historyLoaded = true;
    }

    function switchTab(activeBtn, activeView) {
      [tabSamples, tabWeights, tabHistory].forEach((b) => b.classList.remove("active"));
      [viewSamples, viewWeights, viewHistory].forEach((v) => v.classList.add("hidden"));
      activeBtn.classList.add("active");
      activeView.classList.remove("hidden");
    }

    tabSamples.onclick = () => switchTab(tabSamples, viewSamples);

    tabWeights.onclick = async () => {
      switchTab(tabWeights, viewWeights);
      await loadWeights();
    };

    tabHistory.onclick = async () => {
      switchTab(tabHistory, viewHistory);
      await loadHistory();
    };

    function getActiveTotal() {
      return errorsOnly ? errorIndices.length : totalSamples;
    }

    function drawDigits(pixels) {
      const imgData = ctx.createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const v = Math.max(0, Math.min(255, Math.round(pixels[i] * 255)));
        const p = i * 4;
        imgData.data[p] = v;
        imgData.data[p + 1] = v;
        imgData.data[p + 2] = v;
        imgData.data[p + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
    }

    function renderProbs(probs, label, pred) {
      probBarsEl.innerHTML = probs.map((p, digit) => {
        const pct = (p * 100).toFixed(1);
        let fillClass = "bar-fill";
        if (digit === pred) {
          fillClass += pred === label ? " is-pred" : " is-wrong-pred";
        }
        return `
          <div class="prob-row">
            <strong>${digit}</strong>
            <div class="bar-bg"><div class="${fillClass}" style="width: ${pct}%"></div></div>
            <span>${pct}%</span>
          </div>
        `;
      }).join("");
    }

    async function loadSample(pos) {
      const activeTotal = getActiveTotal();
      if (activeTotal === 0) return;

      currentPos = ((pos % activeTotal) + activeTotal) % activeTotal;
      const sampleIdx = errorsOnly ? errorIndices[currentPos] : currentPos;

      const res = await fetch(`/api/sample?idx=${sampleIdx}`);
      const data = await res.json();

      totalSamples = data.total;
      statsEl.innerHTML = `Test Accuracy: <strong>${(data.accuracy * 100).toFixed(2)}%</strong> (${data.error_count} errors / ${data.total})`;
      idxLabel.textContent = errorsOnly
        ? `錯誤 ${currentPos + 1}/${errorIndices.length} (原 #${sampleIdx})`
        : `#${sampleIdx} / ${data.total - 1}`;
      jumpInput.max = activeTotal - 1;
      jumpInput.value = currentPos;

      labelBadge.textContent = `Label: ${data.label}`;
      predBadge.textContent = `Pred: ${data.pred}`;
      statusBadge.textContent = data.correct ? "✓ 正確" : "✗ 錯誤";
      statusBadge.className = `badge ${data.correct ? "ok" : "err"}`;

      drawDigits(data.pixels);
      renderProbs(data.probs, data.label, data.pred);
    }

    async function init() {
      const errRes = await fetch("/api/errors");
      const errData = await errRes.json();
      errorIndices = errData.indices;
      await loadSample(0);
    }

    document.getElementById("prev-btn").onclick = () => loadSample(currentPos - 1);
    document.getElementById("next-btn").onclick = () => loadSample(currentPos + 1);
    document.getElementById("rand-btn").onclick = () => {
      const max = getActiveTotal();
      if (max > 0) loadSample(Math.floor(Math.random() * max));
    };
    document.getElementById("jump-btn").onclick = () => {
      const val = parseInt(jumpInput.value, 10);
      if (!Number.isNaN(val)) loadSample(val);
    };
    errToggleBtn.onclick = () => {
      errorsOnly = !errorsOnly;
      errToggleBtn.classList.toggle("active", errorsOnly);
      loadSample(0);
    };

    window.addEventListener("keydown", (e) => {
      if (document.activeElement === jumpInput) return;
      if (e.key === "ArrowLeft") loadSample(currentPos - 1);
      if (e.key === "ArrowRight") loadSample(currentPos + 1);
      if (e.key === "r" || e.key === "R") document.getElementById("rand-btn").click();
    });

    init();
  </script>
</body>
</html>
"""


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def load_test_predictions(
    dataset_path: Path = Path("dataset/mnist.npz"),
    model_dir: Path = Path("model"),
) -> dict:
    with np.load(dataset_path) as data:
        images = data["test_images"].reshape(-1, 784)
        labels = np.argmax(data["test_labels"].reshape(-1, 10), axis=1)

    model = [
        Linear(784, 128),
        ReLU(),
        Linear(128, 10),
    ]
    load_model(model, model_dir)

    x = images
    for layer in model:
        x = layer.forward(x)

    probs = softmax(x)
    preds = np.argmax(probs, axis=1)
    error_indices = np.where(preds != labels)[0].tolist()
    accuracy = float(np.mean(preds == labels))

    return {
        "images": images,
        "labels": labels,
        "preds": preds,
        "probs": probs,
        "error_indices": error_indices,
        "accuracy": accuracy,
        "w1": model[0].w,
        "w2": model[2].w,
    }


def make_handler(state: dict):
    class MnistHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/errors":
                self._send_json({"indices": state["error_indices"]})
                return

            if parsed.path == "/api/weights":
                w1 = state["w1"]
                w2 = state["w2"]
                class_templates = (w1 @ w2).T
                self._send_json(
                    {
                        "w1": np.round(w1.T, 4).tolist(),
                        "class_templates": np.round(class_templates, 4).tolist(),
                    }
                )
                return

            if parsed.path == "/api/history":
                history_path = Path("model/history.json")
                if history_path.exists():
                    with open(history_path, "r", encoding="utf-8") as f:
                        history = json.load(f)
                else:
                    history = []
                self._send_json({"history": history})
                return

            if parsed.path == "/api/sample":
                params = parse_qs(parsed.query)
                total = len(state["labels"])
                try:
                    idx = int(params.get("idx", ["0"])[0]) % total
                except ValueError:
                    idx = 0

                label = int(state["labels"][idx])
                pred = int(state["preds"][idx])
                self._send_json(
                    {
                        "idx": idx,
                        "total": total,
                        "label": label,
                        "pred": pred,
                        "correct": label == pred,
                        "probs": state["probs"][idx].round(6).tolist(),
                        "pixels": state["images"][idx].tolist(),
                        "error_count": len(state["error_indices"]),
                        "accuracy": state["accuracy"],
                    }
                )
                return

            self.send_error(404, "Not Found")

        def log_message(self, format: str, *args) -> None:
            pass

    return MnistHandler


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    state = load_test_predictions()
    server = HTTPServer((host, port), make_handler(state))
    print(f"MNIST Viewer running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
