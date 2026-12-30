import numpy as np

class LossFunction:
    def __init__(self, name):
        if name not in ['MSE', 'BCE', 'CCE']:
            raise ValueError(f"{name} is not supported using any other loss funciton [MSE, BCE, CCE].")
        self.name = name

        if self.name == "MSE":
            self.forward = self.MSE
            self.backward = self.MSE_derivative

        elif self.name == "BCE":
            self.forward = self.BCE
            self.backward = self.BCE_derivative

        elif self.name == "CCE":
            self.forward = self.CCE
            self.backward = self.CCE_derivative

    def MSE(self, y_true, y_pred):
        return np.mean((y_pred- y_true)**2)

    def MSE_derivative(self, y_true, y_pred):
        return 2 * (y_pred - y_true) / y_true.size

    def BCE(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def BCE_derivative(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return (y_pred - y_true) / (y_pred * (1 - y_pred)) / y_true.size

    def Softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def CCE(self, y_true, z):
        y_pred = np.clip(self.Softmax(z), 1e-15, 1)
        return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

    def CCE_derivative(self, y_true, z):
        return (self.Softmax(z) - y_true) / y_true.shape[0]



# loss = LossFunction('MSE')

# y = np.array([[2.0], [1.0]])
# y_pred = np.array([[1.0], [3.0]])

# print(loss.forward(y_pred, y))
# print(loss.backward(y_pred, y))