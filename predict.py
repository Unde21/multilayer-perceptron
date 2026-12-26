"""Load a trained multilayer perceptron and evaluate it on a dataset."""

import sys
import argparse
import numpy as np
import pandas as pd
from srcs.data import (load_data, LABEL)
from srcs.preprocessing import (prepare_data)
from srcs.model import (load_model)
from srcs.network import (forward_pass, rebuild_network)
from srcs.losses import (accuracy, binary_cross_entropy)
from srcs.display import (BOLD, DIM, GREEN, RED, color)


def print_details(df: pd.DataFrame, predicted: np.ndarray,
                  probs_malignant: np.ndarray) -> None:
    """Print one line per patient: id, true state, predicted state and
    probability of "M".

    predicted holds the predicted state of each patient ("B" or "M") and
    probs_malignant the probability of "M", both in the order of df.
    Correct predictions are shown in green, wrong ones in red with a
    cross.
    """

    print(color(f"  {'id':<10}  {'true':<4}  {'pred':<4}  P(M)", DIM))
    for patient_id, true, pred, prob in zip(df["id"], df[LABEL],
                                            predicted, probs_malignant):
        line = f"  {patient_id:<10}  {true:<4}  {pred:<4}  {prob:.4f}"
        if pred == true:
            print(color(line, GREEN))
        else:
            print(color(f"{line}  ✗", RED))
    print()


def print_summary(n_patients: int, n_correct: int, acc: float,
                  bce: float) -> None:
    """Print the evaluation of the predictions on the whole dataset.

    acc is between 0 and 1 and displayed in percent. The binary
    cross-entropy, required by the subject, is shown in bold.
    """

    print(f"{'patients':<21}: {n_patients}")
    print(f"{'correct':<21}: {n_correct}")
    print(f"{'accuracy':<21}: {acc:.2%}")
    print(color(f"{'binary cross-entropy':<21}: {bce:.4f}", BOLD))


def parse_args() -> argparse.Namespace:
    """Define the command line options and return the parsed arguments."""

    parser = argparse.ArgumentParser(
        description="Load a trained multilayer perceptron, predict the"
                    " diagnosis of each\npatient of a dataset and evaluate"
                    " the predictions with the binary\ncross-entropy.",
        epilog="examples:\n"
               "  python3 predict.py datasets/data_valid.csv\n"
               "  python3 predict.py datasets/data_valid.csv"
               " --model ./sigmoid_model.json\n"
               "  python3 predict.py datasets/data_valid.csv --verbose",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("dataset",
                        help="path to the .csv file to evaluate.")
    parser.add_argument("--model", default="./saved_model.json",
                        metavar="PATH",
                        help="model file saved by the training\n"
                             "(default: ./saved_model.json).")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="also print the prediction of each patient.")
    args = parser.parse_args()

    return args


def print_confusion(matrix_conf: tuple[int, int, int, int]) -> None:
    """Print the confusion matrix: true states in rows, predicted states
    in columns.

    matrix_conf holds the four counts, in the order returned by
    confusion_matrix.
    """

    (true_positives, true_negatives,
     false_positives, false_negatives) = matrix_conf
    print(color(f"{'':<8}{'pred B':>8}{'pred M':>8}", BOLD))
    print(color(f"{'true B':<8}", BOLD)
          + color(f"{true_negatives:>8}{false_positives:>8}", DIM))
    print(color(f"{'true M':<8}", BOLD)
          + color(f"{false_negatives:>8}{true_positives:>8}", DIM))
    print()


def print_metrics(recall: float, precision: float, f1: float) -> None:
    """Print the recall, precision and F1-score, given between 0 and 1,
    in percent.
    """

    print(f"{'recall':<21}: {recall:.2%}")
    print(f"{'precision':<21}: {precision:.2%}")
    print(f"{'F1-score':<21}: {f1:.2%}")


def confusion_matrix(predicted: np.ndarray,
                     true: np.ndarray) -> tuple[int, int, int, int]:
    """Count the patients by true state and predicted state.

    predicted and true hold the state of each patient ("B" or "M"), in
    the same order. "M" is the positive class, the one to detect: a
    false negative is a missed cancer, a false positive a false alarm.
    Return the true positives, true negatives, false positives and false
    negatives, in this order. Their sum is the number of patients.
    """

    true_positives = int(((predicted == true) & (predicted == "M")).sum())
    true_negatives = int(((predicted == true) & (predicted == "B")).sum())
    false_positives = int(((predicted != true) & (predicted == "M")).sum())
    false_negatives = int(((predicted != true) & (predicted == "B")).sum())

    return true_positives, true_negatives, false_positives, false_negatives


def compute_metrics(
        matrix_conf: tuple[int, int, int, int]) -> tuple[float, float, float]:
    """Return the recall, precision and F1-score, between 0 and 1.

    recall is the part of the malignant patients that were detected,
    precision the part of the patients predicted "M" that really are
    malignant, and the F1-score their harmonic mean: it is high only if
    both are. A metric whose denominator is 0 (no patient "M", or none
    predicted "M") is set to 0.
    """

    true_positives, _, false_positives, false_negatives = matrix_conf
    actual_malignant = true_positives + false_negatives
    predicted_malignant = true_positives + false_positives

    recall, precision, f1 = 0.0, 0.0, 0.0
    if actual_malignant > 0:
        recall = true_positives / actual_malignant
    if predicted_malignant > 0:
        precision = true_positives / predicted_malignant
    if recall + precision > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return recall, precision, f1


def main():
    """Parse the arguments, load the dataset and the trained model, then
    predict the state of each patient and evaluate the predictions with
    the binary cross-entropy.
    """

    args = parse_args()

    df = load_data(args.dataset)
    model = load_model(args.model)

    params = {
        "norm_params": model["norm_params"],
        "label_state": model["label"]
    }
    x_valid, y = prepare_data(df, params)
    try:
        layers = rebuild_network(model["layers"], x_valid.shape[1],
                                 len(model["label"]))
    except ValueError as error:
        print(f"Error: invalid model '{args.model}': {error}",
              file=sys.stderr)
        sys.exit(1)
    print(f"x_valid shape : {x_valid.shape}\n")
    probs = forward_pass(layers, x_valid)
    acc = accuracy(probs, y)
    idx_malignant = model["label"].index("M")
    bce = binary_cross_entropy(probs[:, idx_malignant], y[:, idx_malignant])

    predicted = np.array(model["label"])[np.argmax(probs, axis=1)]
    if args.verbose:
        print_details(df, predicted, probs[:, idx_malignant])
    true = df[LABEL].to_numpy()
    n_correct = int((predicted == true).sum())
    matrix_conf = confusion_matrix(predicted, true)
    print_confusion(matrix_conf)
    print_metrics(*compute_metrics(matrix_conf))
    print_summary(len(df), n_correct, acc, bce)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nperceptron predict canceled.")
        sys.exit(130)
