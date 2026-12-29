"""Train a multilayer perceptron and evaluate it on a validation set."""

from srcs.data import (load_data)
from srcs.preprocessing import (fit_preprocessing, prepare_data)
from srcs.losses import (cross_entropy, accuracy)
from srcs.display import (BOLD, DIM, color, print_hyperparams)
from srcs.plots import (plot_history)
from srcs.model import (save_model, save_metrics)
from srcs.network import (forward_pass, backward_pass, create_network)
from srcs.early_stopping import EarlyStopping
from srcs.train_args import (parse_args)
import sys
import math
import numpy as np
import pandas as pd
import argparse


def make_rng(seed: int | None) -> np.random.Generator:
    """Return the random generator shared by the whole training.

    The same seed gives the same weights initialization and shuffles.
    """

    rng = np.random.default_rng(seed)
    return rng


def print_epoch(metrics: dict, epoch: int, epochs: int) -> None:
    """Print the results of one epoch on a single line.

    metrics holds "loss" and "acc" for the training set, "val_loss" and
    "val_acc" for the validation set; the accuracies are between 0 and 1
    and displayed in percent. The epoch number is padded with zeros to
    the width of epochs, the total number of epochs.
    """

    size = len(str(epochs))
    print(color(f"epoch {epoch:0{size}d}/{epochs}", DIM),
          f"- loss: {metrics['loss']:.4f}",
          color(f"- val_loss: {metrics['val_loss']:.4f}", BOLD),
          f"- acc: {metrics['acc']:.2%}",
          color(f"- val_acc: {metrics['val_acc']:.2%}", BOLD))


def train_epoch(layers: list, x: np.ndarray, y: np.ndarray,
                hyperparams: dict, rng: np.random.Generator) -> None:
    """Train the network on every patient once, batch by batch.

    The patients are shuffled, then split in batches of "batch_size"
    patients (the last one may be smaller). For each batch: forward
    pass, backward pass, then update of the weights with "learning_rate"
    and the chosen "optimizer" ("gd" or "adam").
    x and y follow the same order, so each patient keeps its state.
    """

    order = rng.permutation(x.shape[0])
    for start in range(0, x.shape[0], hyperparams["batch_size"]):
        batch_indices = order[start: start + hyperparams["batch_size"]]
        x_batch, y_batch = x[batch_indices], y[batch_indices]
        probs_batch = forward_pass(layers, x_batch)
        backward_pass(layers, probs_batch, y_batch)
        for layer in layers:
            if hyperparams["optimizer"] == "gd":
                layer.update_gd(hyperparams["learning_rate"])
            else:
                layer.update_adam(hyperparams["learning_rate"])


def build_hyperparams(args: argparse.Namespace,
                      df_train: pd.DataFrame) -> dict:
    """Gather the settings of the training in a dict, then print them.

    Without --batch, or if it is larger than the training set, the batch
    size is the number of patients of df_train (batch gradient descent).
    patience is None when early stopping is disabled.
    """

    requested_batch = args.batch
    if args.batch is None or args.batch > df_train.shape[0]:
        args.batch = df_train.shape[0]

    hyperparams = {
        "batch_size": args.batch,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "seed": args.seed,
        "hidden_sizes": args.layer,
        "activation": args.activation,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "optimizer": args.optimizer
    }
    print_hyperparams(hyperparams, requested_batch)
    return hyperparams


def evaluate_epoch(layers: list, train_set: tuple[np.ndarray, np.ndarray],
                   valid_set: tuple[np.ndarray, np.ndarray]) -> dict:
    """Measure the network on both sets, with the same weights.

    train_set and valid_set are (x, y) pairs. Return the metrics of the
    epoch: "loss" and "acc" on the training set, "val_loss" and
    "val_acc" on the validation set. The weights are not modified.
    """

    x_train, y_train = train_set
    x_valid, y_valid = valid_set
    probs = forward_pass(layers, x_train)
    loss = cross_entropy(probs, y_train)
    val_probs = forward_pass(layers, x_valid)
    val_loss = cross_entropy(val_probs, y_valid)
    acc = accuracy(probs, y_train)
    val_acc = accuracy(val_probs, y_valid)
    metrics = {
        "loss": loss,
        "val_loss": val_loss,
        "acc": acc,
        "val_acc": val_acc
    }
    return metrics


def train_network(layers: list, train_set: tuple[np.ndarray, np.ndarray],
                  valid_set: tuple[np.ndarray, np.ndarray],
                  hyperparams: dict, rng: np.random.Generator) -> list:
    """Train the network for "epochs" epochs and return the history.

    After each epoch, the metrics on both sets are measured, kept in the
    history (one dict per epoch, with its number in "epoch") and
    displayed. With "patience" set, the training may stop early, and the
    weights of the best epoch are put back in the layers. The layers are
    modified in place. Exit with an error message if a loss is no longer
    a finite number: the weights are unusable, so nothing is saved.
    """

    x_train, y_train = train_set
    history = []
    early_stopping = None
    if hyperparams["patience"] is not None:
        early_stopping = EarlyStopping(
            hyperparams["patience"],
            hyperparams["min_delta"]
        )
    for epoch in range(1, hyperparams["epochs"] + 1):
        train_epoch(layers, x_train, y_train, hyperparams, rng)
        metrics = evaluate_epoch(layers, train_set, valid_set)
        if not (math.isfinite(metrics["loss"])
                and math.isfinite(metrics["val_loss"])):
            print(f"Error: the training diverged at epoch {epoch}, try a"
                  " lower --learning_rate.", file=sys.stderr)
            sys.exit(1)

        metrics["epoch"] = epoch
        history.append(metrics)
        print_epoch(metrics, epoch, hyperparams["epochs"])
        if early_stopping is not None:
            if early_stopping.should_stop(metrics["val_loss"], epoch, layers):
                print(f"\nearly stopping at epoch {epoch}: no new best"
                      f" val_loss for {hyperparams['patience']} epochs.")
                break
    if early_stopping is not None:
        early_stopping.restore_best_weights(layers)
        print(f"> keeping the best epoch: {early_stopping.best_epoch}"
              f" (val_loss: {early_stopping.best_val_loss:.4f})")
    return history


def main():
    """Parse the arguments, prepare both datasets, build the network
    and train it with gradient descent or Adam (--optimizer).

    Without --batch, or if it is too large, each batch is the whole
    training set. After each epoch, the loss and the accuracy are
    measured on both sets with the same weights, then displayed. The
    validation set never updates the weights. The learning curves are
    plotted at the end.

    With --patience (early stopping), a copy of the weights is kept each
    time val_loss reaches a new best, lower than the previous one by more
    than --min_delta. The training stops after --patience epochs in a
    row without a new best, and the best weights are put back before
    saving, even if the training went to the last epoch.

    With --metrics, the hyperparameters and the metrics of each epoch
    are saved to a file, before the learning curves are displayed.
    """

    args = parse_args()
    df_train, df_valid = (load_data(args.dataset_train),
                          load_data(args.dataset_valid))

    params = fit_preprocessing(df_train)
    x_train, y_train = prepare_data(df_train, params)
    x_valid, y_valid = prepare_data(df_valid, params)

    rng = make_rng(args.seed)
    train_set = (x_train, y_train)
    valid_set = (x_valid, y_valid)
    print(f"x_train shape : {x_train.shape}")
    print(f"x_valid shape : {x_valid.shape}\n")
    hyperparams = build_hyperparams(args, df_train)

    layers = create_network(
        x_train,
        hyperparams["hidden_sizes"],
        hyperparams["activation"],
        rng
    )
    history = train_network(layers, train_set, valid_set, hyperparams, rng)
    save_model(params, layers, args.model)
    if args.metrics:
        save_metrics(history, args.metrics, hyperparams)
    plot_history(history)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nperceptron training canceled.")
        sys.exit(130)
