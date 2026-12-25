import numpy as np
from activations import ActivationFunction
class DenseLayer:
    """
    Dense layer implementation

    Args:
        n_inputs: Number of inputs
        n_neurons: Number of neurons
        activation: Activation function
    """

    def __init__(self, n_inputs, n_neurons, activation='relu'):

        if activation == "relu":
            scale = np.sqrt(2.0 / n_inputs) # He initialization
        elif activation in ["sigmoid", "tanh"]:
            scale = np.sqrt(1.0 / n_inputs) # Xavier initialization
        else:
            scale = 0.01

        self.W = np.random.randn(n_inputs, n_neurons) * scale
        self.b = np.zeros((1, n_neurons))
        self.activation = ActivationFunction(activation)

    def forward(self, X):
        """Forward pass through the layer"""
        self.X = X
        self.z = X @ self.W + self.b
        self.a = self.activation.forward(self.z)

        return self.a

    def backward(self, dL_da):
        """Backward pass through the layer"""
        dL_dz = dL_da * self.activation.derivative(self.z)
        dL_dW = self.X.T @ dL_dz
        dL_db = np.sum(dL_dz, axis=0, keepdims=True)
        dL_dX = dL_dz @ self.W.T

        return dL_dW, dL_db, dL_dX
    
    def update(self, dL_dW, dL_db, learning_rate):
        """Move the weights and bias against their gradients"""
        self.W -= learning_rate * dL_dW
        self.b -= learning_rate * dL_db



# X = np.array([[1, 2], [0, 1], [2, 0], [1, 1], [3, 1]])
# y = 3 * X[:, [0]] - 2 * X[:, [1]] + 1

# layer = DenseLayer(2, 1, activation='relu')

# for step in range(1000):
#     pred = layer.forward(X)                  
#     loss = np.mean((pred - y) ** 2)          
#     dL_da = 2 * (pred - y) / len(X)
#     dW, db, dX = layer.backward(dL_da)       
#     layer.update(dW, db, learning_rate=0.1)  
#     if step % 200 == 0:
#         print(step, loss)

# print(layer.W, layer.b)