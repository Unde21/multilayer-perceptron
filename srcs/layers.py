"""Fully connected layer of the multilayer perceptron."""

import numpy as np
import sys
from srcs.activations import (ACTIVATIONS)


class DenseLayer():
    """Fully connected layer: each neuron receives every input value.

    weights has the shape (n_inputs, n_neurons): one column per neuron.
    bias has the shape (n_neurons,): one value per neuron.
    """

    def __init__(self, n_inputs: int, n_neurons: int, activation_name, rng):
        """Create random weights (He initialization) and zero biases.

        The weights are drawn from a normal distribution centered on 0,
        with a standard deviation of sqrt(2 / n_inputs).
        activation_name is a key of ACTIVATIONS ("relu", "sigmoid",
        "softmax"): it gives the activation function and its derivative.
        The name is kept to save the model.
        """

        self.weights = rng.normal(loc=0, scale=(np.sqrt(2 / n_inputs)),
                                  size=(n_inputs, n_neurons))
        self.bias = np.zeros(n_neurons)

        self.activation_name = activation_name
        self._set_activation()

    @classmethod
    def from_saved(cls, weights, bias, activation_name: str):
        """Rebuild a trained layer from the values saved in the model file.

        weights and bias are the lists read from the JSON, converted to
        numpy arrays of shapes (n_inputs, n_neurons) and (n_neurons,).
        __init__ is skipped, so no random weights are drawn and no random
        generator is needed. Raise a ValueError if they are not finite
        numbers with these shapes.
        """

        layer = cls.__new__(cls)
        try:
            layer.weights = np.asarray(weights, dtype=float)
            layer.bias = np.asarray(bias, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("weights and bias must be arrays of numbers.")
        if layer.weights.ndim != 2 or 0 in layer.weights.shape:
            raise ValueError("weights must be a non-empty 2D array.")
        if layer.bias.shape != (layer.weights.shape[1],):
            raise ValueError(f"bias must hold {layer.weights.shape[1]}"
                             " values, one per neuron.")
        if not (np.isfinite(layer.weights).all()
                and np.isfinite(layer.bias).all()):
            raise ValueError("weights and bias must be finite numbers.")
        layer.activation_name = activation_name
        layer._set_activation()
        return layer

    def _set_activation(self) -> None:
        """Set the activation function and its derivative from their name.

        Look up self.activation_name in ACTIVATIONS. Print an error message
        and exit with status 1 if the name is unknown.
        """

        try:
            self.activation, self.derivative = (
                ACTIVATIONS[self.activation_name])
        except KeyError:
            print(f"Error: invalid activation '{self.activation_name}'"
                  f" (expected: {', '.join(ACTIVATIONS)}).",
                  file=sys.stderr)
            sys.exit(1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Return activation(x @ weights + bias).

        x has the shape (patients, n_inputs) and the result
        (patients, n_neurons). x and z are kept for the backpropagation.
        """

        self.x = x
        self.z = x @ self.weights + self.bias
        output = self.activation(self.z)
        return output

    def backward(self, d_output: np.ndarray) -> np.ndarray:
        """Compute the gradients of the layer from the next layer's error.

        d_output is the error on the output of this layer, of shape
        (patients, n_neurons). For the softmax output layer, it is already
        the error on z, (P - Y) / N, so the derivative step is skipped.
        Store d_weights and d_bias (same shapes as weights and bias), then
        return the error to send to the previous layer, of shape
        (patients, n_inputs). The weights are not modified here.
        """

        if self.derivative is not None:
            d_z = d_output * self.derivative(self.z)
        else:
            d_z = d_output

        self.d_weights = self.x.T @ d_z
        self.d_bias = np.sum(d_z, axis=0)
        return (d_z @ self.weights.T)

    def update(self, learning_rate) -> None:
        """Gradient descent: move weights and bias against their gradients.

        Use the gradients stored by the last call to backward.
        """

        self.weights = self.weights - learning_rate * self.d_weights
        self.bias = self.bias - learning_rate * self.d_bias
