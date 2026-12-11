import numpy as np

class Linear:
    @staticmethod
    def forward(x):
        return x
    
    @staticmethod
    def backward(x):
        return np.ones_like(x, dtype=float)

class ReLU:
    @staticmethod
    def forward(x):
        return np.maximum(0, x)

    @staticmethod
    def backward(x):
        return (x > 0).astype(float)

class Sigmoid:
    @staticmethod
    def forward(x):
        x = np.asarray(x, dtype=float)
        return np.where(
            x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x))
        )

    @staticmethod
    def backward(x):
        s = Sigmoid.forward(x)
        return s * (1 - s)


class Tanh:
    @staticmethod
    def forward(z):
        return np.tanh(z)

    @staticmethod
    def backward(z):
        return 1.0 - np.tanh(z) ** 2