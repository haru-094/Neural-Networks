## activations class
import numpy as np


class ActivationFunction:

    def __init__(self, name):
        self.name = name

        if self.name == "sigmoid":
            self.forward = self.sigmoid
            self.derivative = self.sigmoid_derivative
        elif self.name == "relu":
            self.forward = self.relu
            self.derivative = self.relu_derivative
        elif self.name == "tanh":
            self.forward = self.tanh
            self.derivative = self.tanh_derivative
        elif self.name == "linear":
            self.forward = self.linear
            self.derivative = self.linear_derivative
        else:
            raise ValueError(f"Invalid activation function: {name}")

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))

    def sigmoid_derivative(self, x):
        return self.sigmoid(x) * (1 - self.sigmoid(x))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def tanh(self, x):
        return np.tanh(x)

    def tanh_derivative(self, x):
        return 1 - np.tanh(x)**2

    def linear(self, x):
        return x

    def linear_derivative(self, x):
        return np.ones_like(x)