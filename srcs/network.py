"""Operations on the whole network, a list of layers from input to output.

Build the network, pass the data forward through it (feedforward) and
send the error back through it (backpropagation).
"""

import numpy as np
from srcs.layers import (DenseLayer)


def forward_pass(layers: list, values: np.ndarray) -> np.ndarray:
    """Feedforward: pass values through each layer, in order.

    The output of a layer is the input of the next one. Return the
    probabilities of the output layer, of shape (patients, states).
    """

    for layer in layers:
        values = layer.forward(values)

    return values


def backward_pass(layers: list, probs: np.ndarray, y: np.ndarray) -> None:
    """Backpropagation: send the error back through each layer, in reverse.

    The error starts at (probs - y) / patients on the output layer, then
    each layer receives the error returned by the next one. Every layer
    stores its gradients; the weights are not modified here.
    """

    error = (probs - y) / len(y)
    for layer in reversed(layers):
        error = layer.backward(error)


def create_network(x_train: np.ndarray, hidden_sizes: list,
                   activation: str, rng: np.random.Generator) -> list:
    """Build the layers of the network, from input to output.

    hidden_sizes gives the number of neurons of each hidden layer, in
    order (for example [24, 24]), and activation their activation name
    ("relu" or "sigmoid"). The input size of each layer is the output
    size of the previous one, starting from the number of features of
    x_train. A softmax output layer with one neuron per state is added
    at the end.
    """

    layers = []

    previous_size = x_train.shape[1]
    for i in hidden_sizes:
        layers.append(DenseLayer(previous_size, i, activation, rng))
        previous_size = i
    layers.append(DenseLayer(previous_size, 2, "softmax", rng))
    return layers


def rebuild_network(saved_layers: list, n_inputs: int,
                    n_outputs: int) -> list:
    """Rebuild the trained layers read from the model file, in order.

    Check that the sizes chain: the first layer takes n_inputs values
    (one per feature), each layer takes as many values as the previous
    one has neurons, and the output layer is a softmax with n_outputs
    neurons (one per state). Only the output layer may use softmax.
    Raise a ValueError naming the faulty layer.
    """

    layers = []
    previous_size = n_inputs
    last = len(saved_layers)
    for i, saved in enumerate(saved_layers, start=1):
        try:
            layer = DenseLayer.from_saved(saved["weights"], saved["bias"],
                                          saved["activation"])
        except ValueError as error:
            raise ValueError(f"layer {i}: {error}")
        n_in, n_neurons = layer.weights.shape
        if n_in != previous_size:
            raise ValueError(f"layer {i} expects {n_in} inputs,"
                             f" but receives {previous_size}.")
        if (layer.activation_name == "softmax") != (i == last):
            raise ValueError("only the output layer must use softmax"
                             f" (layer {i} uses {layer.activation_name}).")
        layers.append(layer)
        previous_size = n_neurons
    if previous_size != n_outputs:
        raise ValueError(f"the output layer has {previous_size} neurons,"
                         f" expected {n_outputs} (one per state).")
    return layers
