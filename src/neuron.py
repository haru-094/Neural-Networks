import numpy as np

class Neuron:
    """
    A single neuron: weighted sum of the inputs plus a bias, then an activation.

        z = X @ w + b
        a = activation(z)

    Parameters
    ----------
    n_inputs : int
        Number of input features.
    activation : str, default "sigmoid"
        One of "sigmoid", "relu", "linear" or "tanh".
        Any other value raises a ValueError.

    Example
    -------
    >>> X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # 3 samples, 2 features
    >>> neuron = Neuron(n_inputs=2, activation="tanh")
    >>> a = neuron.forward(X)
    >>> a.shape
    (3, 1)
    >>> dL_dW, dL_db, dL_dX = neuron.backward(np.ones_like(a))
    >>> dL_dW.shape, dL_db.shape, dL_dX.shape
    ((2, 1), (1, 1), (3, 2))
    """

    def __init__(self, n_inputs, activation='sigmoid'):
        self.w = np.random.randn(n_inputs, 1) * 0.1
        self.b = np.zeros((1,1))
        self.activation = activation

        if activation not in ["sigmoid", "relu", "linear", "tanh"]:
            raise ValueError(f"Invalid activation function: {activation}. Choose from [sigmoid, relu, linear, tanh]")

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))

    def relu(self, x):
        return np.maximum(0, x)
    def tanh(self, x): 
        return np.tanh(x)

    def forward(self, X):
        """ the forward pass: input => weighted sum => activation => output """
        self.X = X
        self.z = X @ self.w + self.b

        if self.activation == "sigmoid":
            self.a = self.sigmoid(self.z)
        elif self.activation == "relu":
            self.a = self.relu(self.z)
        elif self.activation == "tanh":
            self.a = self.tanh(self.z)
        elif self.activation == "linear":
            self.a = self.z
        
        return self.a


    def backward(self, dL_da): 
        """ Backward pass: here will compute the gradients """
        if self.activation == "sigmoid":
            da_dz = self.a * (1 - self.a)
        elif self.activation == "relu":
            da_dz = (self.z > 0).astype(float)
        elif self.activation == "tanh":
            da_dz = 1 - self.a ** 2
        elif self.activation == "linear":
            da_dz = 1.0

        dL_dz = dL_da * da_dz
        dL_dW = self.X.T @ dL_dz
        dL_db = np.sum(dL_dz, axis=0, keepdims=True)
        dL_dX = dL_dz @ self.w.T

        return dL_dW, dL_db, dL_dX
