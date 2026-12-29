"""Command line arguments of the training program."""

import argparse
import math
from pathlib import Path
from srcs.activations import (ACTIVATIONS)

OPTIMIZERS = ["gd", "adam"]


def build_parser() -> argparse.ArgumentParser:
    """Declare the options of the training program and their help."""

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
               " datasets/data_valid.csv --metrics ./relu_metrics.json\n"
               "  python3 train.py datasets/data_train.csv"
               " datasets/data_valid.csv --optimizer adam --patience 15",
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
    parser.add_argument("--optimizer", default="gd", choices=OPTIMIZERS,
                        help="how the weights are updated from their"
                             " gradients:\n"
                             "  gd    gradient descent, the same learning"
                             " rate for all\n"
                             "        the weights (default)\n"
                             "  adam  follow the average of the last"
                             " gradients, with\n"
                             "        a learning rate adapted to each weight")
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

    return parser


def check_values(parser: argparse.ArgumentParser,
                 args: argparse.Namespace) -> None:
    """Exit with an argparse error if a value is out of range."""

    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be >= 1.")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be a non-negative integer.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning_rate must be a finite number > 0.")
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
    if args.min_delta is not None and (not math.isfinite(args.min_delta)
                                       or args.min_delta < 0):
        parser.error("--min_delta must be a finite number >= 0.")


def check_paths(parser: argparse.ArgumentParser,
                args: argparse.Namespace) -> None:
    """Exit with an argparse error if --model or --metrics cannot be
    written.

    Done before the training, so that its result is not lost at the end.
    An existing metrics file is refused, an existing model is replaced.
    """

    model_path = Path(args.model)
    if not model_path.parent.is_dir():
        parser.error(f"--model: directory '{model_path.parent}'"
                     " does not exist.")
    if model_path.is_dir():
        parser.error(f"--model: '{args.model}' is a directory.")
    if args.metrics:
        output_path = Path(args.metrics)
        if output_path.resolve() == model_path.resolve():
            parser.error("--metrics and --model must be different files.")
        if not output_path.parent.is_dir():
            parser.error("--metrics: directory"
                         f" '{output_path.parent}' does not exist.")
        if output_path.exists():
            parser.error(f"--metrics: '{args.metrics}' already exists.")


def parse_args() -> argparse.Namespace:
    """Parse and check the command line arguments.

    Exit with an argparse error if one of them is invalid. With
    --patience, min_delta is 0 unless --min_delta is given.
    """

    parser = build_parser()
    args = parser.parse_args()
    check_values(parser, args)
    check_paths(parser, args)

    if args.min_delta is None and args.patience is not None:
        args.min_delta = 0

    return args
