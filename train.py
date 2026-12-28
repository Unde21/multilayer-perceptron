"""Train a multilayer perceptron and evaluate it on a validation set."""

from srcs.data import (load_data)
from srcs.preprocessing import (fit_preprocessing, prepare_data)
from srcs.losses import (cross_entropy, accuracy)
from srcs.display import (BOLD, DIM, color)
from srcs.plots import (plot_history)
from srcs.activations import (ACTIVATIONS)
from srcs.model import (save_model, save_metrics)
from srcs.network import (forward_pass, backward_pass, create_network)
from srcs.early_stopping import EarlyStopping
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import argparse


def make_rng(seed: int | None) -> np.random.Generator:
    """Return the random generator shared by the whole training.

    The same seed gives the same weights initialization and shuffles.
    """

    rng = np.random.default_rng(seed)
    return rng


def parse_args() -> argparse.Namespace:
    """Parse and check the command line arguments.

    Exit with an argparse error if a value is out of range.
    """

    parser = argparse.ArgumentParser(
        description="Train a multilayer perceptron on the training set,"
                    " evaluate it\non the validation set and save the model"
                    " to a JSON file.",
        epilog="examples:\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv --batch 8\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv --epochs 100"
               " --learning_rate 0.03 --seed 42\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv --layer 24 24 24\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv --epochs 1000 --patience 10\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv --metrics ./relu_metrics.json",
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("dataset_train",
                        help="path to the training .csv file.")
    parser.add_argument("dataset_valid",
                        help="path to the validation .csv file.")
    parser.add_argument("--batch", type=int, default=None,
                        metavar="SIZE",
                        help="number of patients per update of the weights:\n"
                             "  (none)  batch gradient descent, all patients"
                             " (default)\n"
                             "  1       stochastic gradient descent (SGD)\n"
                             "  n       mini-batch gradient descent,"
                             " n patients")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed, to get the same weights"
                             " initialization\n"
                             "and shuffles on every run\n"
                             "(default: none, they change on each run).")
    parser.add_argument("--learning_rate", type=float, default=0.01,
                        metavar="RATE",
                        help="size of each weights update step"
                             " (default: 0.01).")
    parser.add_argument("--epochs", type=int, default=100,
                        help="number of passes over the whole training set"
                             " (default: 100).")
    parser.add_argument("--layer", type=int, nargs="+", default=[24, 24],
                        metavar="NEURONS",
                        help="number of neurons of each hidden layer,"
                             " from input to output\n"
                             "(default: 24 24, two hidden layers of 24"
                             " neurons).\n"
                             "The input and output layers are set by the"
                             " data:\n"
                             "one neuron per feature, one per state.")
    hidden_activations = [name for name, (_, derivative)
                          in ACTIVATIONS.items() if derivative is not None]
    parser.add_argument("--activation", default="relu",
                        choices=hidden_activations,
                        help="activation function of the hidden layers"
                             " (default: relu).\n"
                             "The output layer always uses softmax.")
    parser.add_argument("--model", default="./saved_model.json",
                        metavar="PATH",
                        help="file where the trained model is saved, to be"
                             " used by predict\n"
                             "(default: ./saved_model.json).")
    parser.add_argument("--patience", type=int, default=None,
                        metavar="EPOCHS",
                        help="enable early stopping: stop after this many"
                             " epochs in a row\n"
                             "without a new best val_loss, then save the"
                             " weights of the\n"
                             "best epoch (default: none, early stopping"
                             " disabled).")
    parser.add_argument("--min_delta", type=float, default=None,
                        metavar="DELTA",
                        help="smallest decrease of val_loss counted as a new"
                             " best,\n"
                             "only with --patience (default: 0, any"
                             " decrease).")
    parser.add_argument("--metrics", default=None,
                        metavar="PATH",
                        help="save the hyperparameters and the metrics of"
                             " each epoch to this\n"
                             "new JSON file (default: none, not saved).")

    args = parser.parse_args()
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be >= 1.")
    if args.learning_rate <= 0:
        parser.error("--learning_rate must be > 0.")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1.")
    for layer in args.layer:
        if layer > 1000 or layer < 1:
            parser.error(f"--layer: invalid size {layer}, each hidden layer"
                         " must have between 1 and 1000 neurons.")
    if args.patience is not None and args.patience < 1:
        parser.error("--patience must be >= 1.")
    if args.patience is None and args.min_delta is not None:
        parser.error("--min_delta must be given with --patience.")
    if args.min_delta is None and args.patience is not None:
        args.min_delta = 0
    if args.min_delta is not None and args.min_delta < 0:
        parser.error("--min_delta must be >= 0.")
    if args.metrics:
        output_path = Path(args.metrics)
        if args.metrics == args.model:
            parser.error("--metrics and --model must be different files.")
        if not output_path.parent.exists():
            parser.error("--metrics: directory"
                         f" '{output_path.parent}' does not exist.")
        if output_path.exists():
            parser.error(f"--metrics: '{args.metrics}' already exists.")

    return args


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


def print_hyperparams(hyperparams: dict, requested_batch: int) -> None:
    """Print the settings of the training, before the first epoch.

    requested_batch is the value given to --batch, or None. If it was
    larger than the training set, the reduced size is pointed out.
    Without a seed, "random" is displayed.
    """

    warning = ''
    if (requested_batch is not None
            and requested_batch > hyperparams["batch_size"]):
        warning = f"(reduced from {requested_batch})"

    print(f"{'epochs':<15}: {hyperparams['epochs']}")
    print(f"{'batch size':<15}: {hyperparams['batch_size']} {warning}")
    print(f"{'learning rate':<15}: {hyperparams['learning_rate']}")
    print(f"{'hidden layers':<15}: {hyperparams['hidden_sizes']}")
    print(f"{'activation':<15}: {hyperparams['activation']}")
    print(f"{'patience':<15}: {hyperparams['patience']}")
    print(f"{'min_delta':<15}: {hyperparams['min_delta']}")

    seed = f"{hyperparams['seed']}"
    if hyperparams["seed"] is None:
        seed = 'random'
    print(f"{'seed':<15}: {seed}\n")


def train_epoch(layers: list, x: np.ndarray, y: np.ndarray,
                hyperparams: dict, rng: np.random.Generator) -> None:
    """Train the network on every patient once, batch by batch.

    The patients are shuffled, then split in batches of "batch_size"
    patients (the last one may be smaller). For each batch: forward
    pass, backward pass, then update of the weights with "learning_rate".
    x and y follow the same order, so each patient keeps its state.
    """

    order = rng.permutation(x.shape[0])
    for start in range(0, x.shape[0], hyperparams["batch_size"]):
        batch_indices = order[start: start + hyperparams["batch_size"]]
        x_batch, y_batch = x[batch_indices], y[batch_indices]
        probs_batch = forward_pass(layers, x_batch)
        backward_pass(layers, probs_batch, y_batch)
        for layer in layers:
            layer.update(hyperparams["learning_rate"])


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
        "min_delta": args.min_delta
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
    modified in place.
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
    and train it with gradient descent.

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
