import numpy as np

class Linear:
    def __init__(self, num_input_features: int, num_output_features: int):
        scale = 1 / np.sqrt(num_input_features)
        self.w = np.random.randn(num_input_features, num_output_features) * scale
        self.b = np.zeros(num_output_features)
        self.dw = None
        self.db = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return self.x @ self.w + self.b
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        a = x @ w + b
        L: loss function
        dL = dL/da_{i,j} * da_{i,j} = tr((dL/da)^T @ da) = tr(dout.T @ da)
        da = dx @ w + x @ dw

        (1) dL = tr(dout.T @ (dx @ w + x @ dw))
               = tr(dout.T @ dx @ w) + tr(dout.T @ x @ dw)
               = tr(w @ dout.T @ dx) + tr(dout.T @ x @ dw)
               = tr((dout @ w.T).T @ dx) + tr(dout.T @ x @ dw)

        (2) dL = tr((dL/dx).T @ dx) + tr((dL/dw).T @ dw)

        (1) + (2) => dL/dx = dout @ w.T, dL/dw = x.T @ dout

        (3) a = x @ w + b
              = x @ w + I @ b    // [M, 1] @ [1, N]

            da = dx @ w + x @ dw + I @ db
            dL = ... + tr(dout.T @ I @ db)
               = ... + tr((I.T @ dout).T @ db)
            => dL/db = I.T @ dout   // [1, M] @ [M, N] = [1, N]
                     = sum(dout, axis=0, keepdims=True)
        """
        self.dw = self.x.T @ dout
        self.db = np.sum(dout, axis=0, keepdims=False)
        return dout @ self.w.T

class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.mask = (X > 0)
        return self.mask * X
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.mask

class SoftmaxCrossEntropy:
    def __init__(self):
        self.y = None
        self.y_pred = None
        self.loss = None
    
    def forward(self, y_pred: np.ndarray, y: np.ndarray) -> float:
        """
        y_pred: [M, C]
        y: [M]
        """
        batch_size, _ = y_pred.shape
        self.y = y
        
        exp_scores = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
        self.y_pred = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        self.loss = -np.log(self.y_pred[np.arange(batch_size), y]).mean()
        return self.loss
    
    def backward(self) -> np.ndarray:
        batch_size = self.y.shape[0]
        dx = self.y_pred.copy()
        dx[np.arange(batch_size), self.y] -= 1
        dx /= batch_size
        return dx
        