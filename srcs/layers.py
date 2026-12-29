"""Fully connected layer of the multilayer perceptron."""

import numpy as np
import sys
from srcs.activations import (ACTIVATIONS)

# Adam: part of the old value kept in m (BETA_1) and in v (BETA_2) at each
# update, and a tiny value to never divide by 0
BETA_1 = 0.9
BETA_2 = 0.999
EPSILON = 0.00000001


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
        m, v and n_update are the memory of Adam (see update_adam), empty
        at the start and not used by update_gd.
        """

        self.weights = rng.normal(loc=0, scale=(np.sqrt(2 / n_inputs)),
                                  size=(n_inputs, n_neurons))
        self.bias = np.zeros(n_neurons)
        self.m_weights = np.zeros_like(self.weights)
        self.m_bias = np.zeros_like(self.bias)
        self.v_weights = np.zeros_like(self.weights)
        self.v_bias = np.zeros_like(self.bias)
        self.n_update = 0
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

    def update_gd(self, learning_rate) -> None:
        """Gradient descent: move weights and bias against their gradients.

        Use the gradients stored by the last call to backward.
        """

        self.weights = self.weights - learning_rate * self.d_weights
        self.bias = self.bias - learning_rate * self.d_bias

    def update_adam(self, learning_rate) -> None:
        """Adam: move weights and bias with a step adapted to each of them.

        m is the moving average of the gradients: the direction to follow,
        where gradients of opposite signs cancel out. v is the moving
        average of the squared gradients: their usual size. Dividing m by
        sqrt(v) gives smaller steps to the weights with large gradients
        and larger steps to the others.
        m and v start at 0, so they are too small during the first
        updates: the "hat" versions correct it, dividing them by the part
        already filled. The correction fades as n_update grows, and is
        never stored in m and v.
        Use the gradients stored by the last call to backward.
        """

        self.n_update += 1
        self.v_weights = (BETA_2 * self.v_weights + (1 - BETA_2)
                          * self.d_weights ** 2)
        self.v_bias = BETA_2 * self.v_bias + (1 - BETA_2) * self.d_bias ** 2
        self.m_weights = (BETA_1 * self.m_weights + (1 - BETA_1)
                          * self.d_weights)
        self.m_bias = BETA_1 * self.m_bias + (1 - BETA_1) * self.d_bias

        m_weights_hat = self.m_weights / (1 - BETA_1 ** self.n_update)
        m_bias_hat = self.m_bias / (1 - BETA_1 ** self.n_update)

        v_weights_hat = self.v_weights / (1 - BETA_2 ** self.n_update)
        v_bias_hat = self.v_bias / (1 - BETA_2 ** self.n_update)

        self.weights = (self.weights - learning_rate * m_weights_hat
                        / (np.sqrt(v_weights_hat) + EPSILON))
        self.bias = (self.bias - learning_rate * m_bias_hat
                     / (np.sqrt(v_bias_hat) + EPSILON))
