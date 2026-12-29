"""Compare several trainings: plot their validation losses together."""

from srcs.model import (load_metrics)
from srcs.plots import (set_ax, set_axes_style)
from srcs.display import print_hyperparams
import argparse
import sys
import matplotlib.pyplot as plt
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments.

    Exit with an argparse error if a metrics file does not exist.
    """

    parser = argparse.ArgumentParser(
        description="Plot the validation loss of one or several trainings"
                    " on the same\ngraph, to compare them.",
        epilog="examples:\n"
               "  python3 compare.py relu_metrics.json"
               " sigmoid_metrics.json",
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("metrics", type=str, nargs="+",
                        help="metrics files saved by train.py with"
                             " --metrics,\n"
                             "one curve per file.")

    args = parser.parse_args()

    for metric in args.metrics:
        path = Path(metric)
        if not path.exists():
            parser.error(f"metrics: '{path}' does not exist.")

    return args


def main():
    """Load each metrics file and draw its validation loss per epoch.

    All the curves share one graph, labelled with the name of their file
    and their main hyperparameters. The full list is printed for each
    training. The trainings may have different numbers of epochs. The
    program waits until the window is closed.
    """

    args = parse_args()

    fig, ax = plt.subplots(figsize=(12, 5))
    for metrics in args.metrics:
        data = load_metrics(metrics)
        val_loss = [metric["val_loss"] for metric in data["metrics"]]
        epochs = [metric["epoch"] for metric in data["metrics"]]
        path = Path(metrics)
        hyperparams = data["hyperparams"]
        label = (f"{path.stem} ("
                 f"{hyperparams['optimizer']}, "
                 f"{hyperparams['activation']}, "
                 f"LR {hyperparams['learning_rate']}, "
                 f"batch {hyperparams['batch_size']})")
        print_hyperparams(hyperparams)
        set_ax(ax, val_loss, label, epochs, False)

    set_axes_style("Validation loss per epoch", ax, "val_loss")
    try:
        plt.show()
    except KeyboardInterrupt:
        print("\nPlot display closed.")
        sys.exit(130)


if __name__ == "__main__":
    main()
