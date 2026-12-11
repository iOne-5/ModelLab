from .activations import Sigmoid, ReLU, Linear
import numpy as np

class Neuron:
    def __init__(self, nin, activation=ReLU):
        assert isinstance(nin, int) and nin > 0, f"nin must be a positive int, got {nin}"
        
        if activation == ReLU:
            # He initialization (accounts for ReLU zeroing out half the variance)
            sigma = np.sqrt(2.0 / nin)
        else:
            # Xavier / LeCun initialization (ideal for Sigmoid, Tanh, and Linear)
            sigma = np.sqrt(1.0 / nin)

        self.w = np.random.normal(loc=0.0, scale=sigma, size=nin)
        self.b = 0.0
        self.activation = activation
        self.dw = np.zeros_like(self.w)
        self.db = 0.0


    def __call__(self, X):
        # X shape: (batch_size, nin) -> returns shape: (batch_size, )
        self.X = X
        self.z = X @ self.w + self.b
        return self.activation.forward(self.z)
    
    def backward(self, dL_dy):
        # dL_dy shape: (batch_size, )
        batch_size = self.X.shape[0]

        # Chain rule: gradient of loss w.r.t. pre-activation z
        dy_dz = self.activation.backward(self.z)
        delta = np.ravel(dL_dy * dy_dz)

        # Store gradients without updating weights yet
        self.dw = (delta @ self.X) / batch_size
        self.db = float(np.mean(delta))

        # Compute gradient w.r.t. input x (needed if chaining multiple layers)
        dL_dX = delta[:, None] * self.w[None, :]
        return dL_dX


class Layer:
    def __init__(self, nin, nout, activation=ReLU):
        self.neurons = [Neuron(nin, activation=activation) for _ in range(nout)]
    
    def __call__(self, x):
        # Stack neuron outputs column-wise -> shape: (batch_size, nout)
        outs = [n(x) for n in self.neurons]
        return np.column_stack(outs)
    
    def backward(self, dL_dout):
        # dL_dout shape: (batch_size, nout)
        # Each neuron returns dL/dx; sum them because each input connects to all neurons
        dL_dX_list = [
            neuron.backward(dL_dout[:, i])
            for i, neuron in enumerate(self.neurons)
        ]
        # Sum across neurons first to preserve relative importance
        dL_dX = np.sum(dL_dX_list, axis=0)
        return dL_dX


class MLP:
    def __init__(self, nin, nouts, hidden_act=Sigmoid, out_act=Linear):
        sz = [nin] + nouts
        # Use ReLU for hidden layers and Linear for output layer 
        self.layers = [
            Layer(sz[i], sz[i+1], activation=hidden_act if i < len(nouts)-1 else out_act) 
            for i in range(len(nouts))
        ]
    
    def _forward(self, X):
        out = X
        for layer in self.layers:
            out = layer(out)
        return out

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        single_sample = (X.ndim==1)
        if single_sample:
            X = X.reshape(1, -1)
        
        out = self._forward(X)

        if single_sample:
            return out[0, 0] if out.shape[1] == 1 else out[0]
        return out[:, 0] if out.shape[1]==1 else out
    
    def backward(self, dL_dout):
        grad = dL_dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def step(self, lr=0.01, eps=1e-8):
        # Gather all neurons across all layers
        all_neurons = [n for layer in self.layers for n in layer.neurons]

        # Pack all dw and db into one single global gradient vector
        global_grad = np.concatenate([
            np.append(n.dw, n.db) for n in all_neurons
        ])

        # Compute one global RMS across all entire network
        global_rms = np.sqrt(np.mean(global_grad ** 2))

        # Update all weights and biases simultaneously 
        for n in all_neurons:
            n.w -= lr * (n.dw / (global_rms + eps))
            n.b -= lr * (n.db / (global_rms + eps))
    
    def fit(self, X_train, y_train, validation_data=None, epoch=100, batch_size=1, lr=0.01, lr_decay=0.99, shuffle=True, return_loss=False):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        if y_train.ndim==1:
            y_train = y_train.reshape(-1, 1)

        if validation_data is not None:
            X_val, y_val = validation_data
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float)
            if y_val.ndim==1:
                y_val = y_val.reshape(-1, 1)

        n_samples = X_train.shape[0]
        assert 1 <= batch_size <= n_samples, f"batch_size must be between 1 and {n_samples}"

        history = {"train_loss": [], "val_loss": []}

        for e in range(epoch):
            # Shuffle dataset each epoch so SGD doesn't cycle on sample order
            indices = np.random.permutation(n_samples) if shuffle else np.arange(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]

            total_loss = 0.0
            current_lr = lr * (lr_decay ** e) # lr gets smaller as epoch increases 

            # Slice data into mini-batches of size 'batch_size'
            for start in range(0, n_samples, batch_size):
                X_batch = X_shuffled[start : start + batch_size]
                y_batch = y_shuffled[start : start + batch_size]

                # Forward pass ono the batch 
                y_pred = self._forward(X_batch)

                # Mean Squared Error, MSE loss & derivative
                diff = y_pred - y_batch
                total_loss += float(np.sum(np.mean(diff ** 2, axis=1)))
                # Derivative
                dL_dy = (2 / y_batch.shape[1]) * diff

                # Backward pass; compute all gradients 
                self.backward(dL_dy)
                # Parameter update
                self.step(lr=current_lr)

            # Average training MSE across the epoch
            history["train_loss"].append(total_loss / n_samples)

            # Compute validation MSE (forward pass only, no weight updates)
            if validation_data is not None:
                val_pred = self._forward(X_val)
                val_mse = float(np.mean((val_pred - y_val) ** 2))
                history["val_loss"].append(val_mse)
        
        print("Model Trained Successfully!")
        if not return_loss:
            return None
        return history if validation_data is not None else history["train_loss"]
