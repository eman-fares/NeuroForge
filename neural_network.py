import numpy as np

NUM_CLASSES = 10


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_grad(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_grad),
    "relu": (relu, relu_grad),
}


def one_hot(labels, num_classes=NUM_CLASSES):
    out = np.zeros((labels.shape[0], num_classes))
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def initialize_parameters(layer_sizes, activation="relu", seed=42):
    if activation not in ACTIVATIONS:
        raise ValueError("activation must be 'sigmoid' or 'relu'")

    rng = np.random.default_rng(seed)
    parameters = {}
    for i in range(1, len(layer_sizes)):
        n_in, n_out = layer_sizes[i - 1], layer_sizes[i]
        std = np.sqrt((2.0 if activation == "relu" else 1.0) / n_in)
        parameters[f"W{i}"] = rng.standard_normal((n_in, n_out)) * std
        parameters[f"b{i}"] = np.zeros((1, n_out))
    return parameters


def forward_propagation(X, parameters, activation="relu"):
    activate = ACTIVATIONS[activation][0]
    n_layers = len(parameters) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, n_layers + 1):
        Z = A @ parameters[f"W{i}"] + parameters[f"b{i}"]
        A = softmax(Z) if i == n_layers else activate(Z)
        cache[f"Z{i}"] = Z
        cache[f"A{i}"] = A
    return A, cache


def compute_loss(probabilities, Y):
    return -np.mean(np.sum(Y * np.log(probabilities + 1e-8), axis=1))


def backward_propagation(Y, parameters, cache, activation="relu"):
    activate_grad = ACTIVATIONS[activation][1]
    n_layers = len(parameters) // 2
    m = Y.shape[0]
    gradients = {}

    dZ = cache[f"A{n_layers}"] - Y
    for i in range(n_layers, 0, -1):
        gradients[f"dW{i}"] = (cache[f"A{i - 1}"].T @ dZ) / m
        gradients[f"db{i}"] = np.sum(dZ, axis=0, keepdims=True) / m
        if i > 1:
            dZ = (dZ @ parameters[f"W{i}"].T) * activate_grad(cache[f"Z{i - 1}"])
    return gradients


def update_parameters(parameters, gradients, learning_rate):
    for key in parameters:
        parameters[key] -= learning_rate * gradients["d" + key]
    return parameters
