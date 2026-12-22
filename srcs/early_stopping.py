"""Early stopping: stop the training when val_loss stops improving."""

import numpy as np


class EarlyStopping:
    """Watch val_loss after each epoch and keep the best weights.

    A new best is a val_loss lower than the best one by more than
    min_delta. The training should stop after patience epochs in a row
    without a new best: the network has started to overfit the training
    set. The weights of the best epoch are kept, to be put back in the
    network before it is saved.
    """

    def __init__(self, patience: int, min_delta: float):
        """Start with no best yet: any first val_loss will be a new best.

        patience is the number of epochs in a row without a new best
        before stopping (>= 1), min_delta the smallest decrease of
        val_loss counted as a new best (>= 0).
        """

        self.best_val_loss = np.inf
        self.best_epoch = 0
        self.best_params: list | None = None
        self.epochs_without_improvement = 0
        self.patience = patience
        self.min_delta = min_delta

    def should_stop(self, val_loss: float, epoch: int, layers: list) -> bool:
        """Record the val_loss of an epoch and tell if the training stops.

        On a new best, keep val_loss, the epoch number and a copy of the
        weights and bias of every layer (a copy, since the training keeps
        changing the arrays of the layers), then reset the counter.
        Otherwise, count one more epoch without improvement. Return True
        once this count reaches patience.
        """

        if self.best_val_loss - self.min_delta > val_loss:
            self.best_val_loss = val_loss
            self.best_params = [
                (layer.weights.copy(), layer.bias.copy())
                for layer in layers
            ]
            self.epochs_without_improvement = 0
            self.best_epoch = epoch
        else:
            self.epochs_without_improvement += 1

        return (self.patience <= self.epochs_without_improvement)

    def restore_best_weights(self, layers: list) -> None:
        """Put the weights and bias of the best epoch back in the layers.

        layers must be the network given to should_stop, in the same
        order. The layers are modified in place.
        """

        for layer, (weights, bias) in zip(layers, self.best_params):
            layer.weights = weights
            layer.bias = bias
