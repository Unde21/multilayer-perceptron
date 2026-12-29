"""Save the trained network to a JSON file and load it back for predict.

Also save the metrics of a training and load them back for compare.
"""

import sys
import json
import math
from pathlib import Path
from srcs.data import (FEATURES)


LAYER_KEYS = ("weights", "bias", "activation")
METRIC_KEYS = ("loss", "val_loss", "acc", "val_acc", "epoch")
HYPERPARAMS_KEYS = (
    "epochs",
    "batch_size",
    "learning_rate",
    "hidden_sizes",
    "activation",
    "patience",
    "min_delta",
    "optimizer",
    "seed"
)
STATES = ("B", "M")


def save_model(params: dict, layers: list, path: str) -> None:
    """Write everything predict needs to redo the same computations.

    For each layer, in order: its weights, its bias and its activation
    name (the layer sizes are given by the shape of the weights). Also
    the normalization parameters of the training set and the order of
    the states, which tells which output column is which state. The
    numpy arrays are converted to lists, since JSON cannot store them.
    Exit with an error message if the file cannot be written.
    """

    all_layers = [
        {
            "weights": layer.weights.tolist(),
            "bias": layer.bias.tolist(),
            "activation": layer.activation_name
        }
        for layer in layers
    ]

    data = {
        "norm_params": params["norm_params"],
        "label": params["label_state"],
        "layers": all_layers
    }

    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
        print(f"> saving model '{path}' to disk...")

    except (PermissionError, IsADirectoryError, OSError) as error:
        print(f"Error: cannot write '{error.filename}': "
              f"{(error.strerror or str(error)).lower()}.",
              file=sys.stderr)
        sys.exit(1)


def save_metrics(metrics: list[dict], output: str,
                 hyperparams: dict) -> None:
    """Write the metrics of every epoch to the JSON file output.

    metrics holds one dictionary per epoch ("loss", "val_loss", "acc",
    "val_acc" and "epoch"). The hyperparameters are saved with them, to
    know which training the metrics come from. Exit with an error
    message if the file cannot be written.
    """

    data = {
        "hyperparams": hyperparams,
        "metrics": metrics
    }

    try:
        with open(output, "w") as f:
            json.dump(data, f, indent=4)
        print(f"> saving metrics to '{output}'...")

    except (PermissionError, IsADirectoryError, OSError) as error:
        print(f"Error: cannot write '{error.filename}': "
              f"{(error.strerror or str(error)).lower()}.",
              file=sys.stderr)
        sys.exit(1)


def check_hyperparams(hyperparams) -> None:
    """Raise a ValueError if hyperparams is not a dictionary, or if it has
    a missing key (see HYPERPARAMS_KEYS).
    """

    if not isinstance(hyperparams, dict) or not hyperparams:
        raise ValueError("'hyperparams' must be a non-empty dict.")
    for key in HYPERPARAMS_KEYS:
        if key not in hyperparams:
            raise ValueError(f"hyperparams has no '{key}'.")


def check_metrics(metrics) -> None:
    """Raise a ValueError if metrics is not a list of epochs, or if one of
    them has a missing key (see METRIC_KEYS).
    """

    if not isinstance(metrics, list) or not metrics:
        raise ValueError("'metrics' must be a non-empty list.")
    for i, metric in enumerate(metrics, start=1):
        if not isinstance(metric, dict):
            raise ValueError(f"metric {i} must be an object.")
        for key in METRIC_KEYS:
            if key not in metric:
                raise ValueError(f"metric {i} has no '{key}'.")


def load_metrics(filepath: str) -> dict:
    """Read a metrics file written by save_metrics and return its content:
    "hyperparams" and "metrics".

    Exit with an error message if the file cannot be read, is not valid
    JSON or does not have the expected structure.
    """

    path = Path(filepath)

    try:
        with open(path, "r") as f:
            metrics = json.load(f)
            if not isinstance(metrics, dict):
                raise ValueError(f"'{path}' invalid format.")
            required_keys = {"hyperparams", "metrics"}
            if not required_keys.issubset(metrics.keys()):
                raise ValueError(
                    f"'{path}' file is missing required parameters."
                )
            try:
                check_hyperparams(metrics["hyperparams"])
                check_metrics(metrics["metrics"])
            except ValueError as error:
                raise ValueError(f"invalid metrics '{path}': {error}")
            print(f"> loading metrics '{path}'...")
            return metrics
    except json.JSONDecodeError:
        print(f"Error: '{path}' is corrupted or malformed.", file=sys.stderr)
        sys.exit(1)

    except (PermissionError, FileNotFoundError,
            IsADirectoryError) as error:
        print(f"Error: cannot read '{error.filename}': "
              f"{(error.strerror or str(error)).lower()}.", file=sys.stderr)
        sys.exit(1)

    except (TypeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


def is_number(value) -> bool:
    """Return True if value is a finite int or float (bool excluded)."""

    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def check_layers(layers) -> None:
    """Check the structure of the saved layers, not their sizes.

    layers must be a non-empty list of dicts, each holding "weights",
    "bias" and an "activation" name. The sizes are checked when the
    network is rebuilt. Raise a ValueError naming the faulty layer.
    """

    if not isinstance(layers, list) or not layers:
        raise ValueError("'layers' must be a non-empty list.")
    for i, layer in enumerate(layers, start=1):
        if not isinstance(layer, dict):
            raise ValueError(f"layer {i} must be an object.")
        for key in LAYER_KEYS:
            if key not in layer:
                raise ValueError(f"layer {i} has no '{key}'.")
        if not isinstance(layer["activation"], str):
            raise ValueError(f"layer {i}: 'activation' must be a name.")


def check_states(label) -> None:
    """Check that label lists the states "B" and "M", once each.

    Its order gives the output column of each state. Raise a ValueError
    otherwise.
    """

    if (not isinstance(label, list) or len(label) != len(STATES)
            or sorted(map(str, label)) != sorted(STATES)):
        raise ValueError(f"'label' must list the states {list(STATES)}.")


def check_norm_params(norm_params) -> None:
    """Check the normalization parameters of every feature.

    norm_params must hold, for each feature, a finite "mean" and a
    finite "std" greater than 0 (it is used as a divisor). Raise a
    ValueError naming the faulty feature.
    """

    if not isinstance(norm_params, dict):
        raise ValueError("'norm_params' must be an object.")
    for feature in FEATURES:
        stats = norm_params.get(feature)
        if not isinstance(stats, dict):
            raise ValueError(f"no normalization parameters for '{feature}'.")
        if not is_number(stats.get("mean")):
            raise ValueError(f"invalid mean for '{feature}'.")
        if not is_number(stats.get("std")) or stats["std"] <= 0:
            raise ValueError(f"invalid std for '{feature}' (must be > 0).")


def load_model(filepath: str) -> dict:
    """Read the model file saved by the training.

    Return its content as a dict with the keys "norm_params" (mean and std
    of each feature), "label" (the states, in output order) and "layers"
    (weights, bias and activation name of each layer, from input to
    output). The structure of each part is checked; the layer sizes are
    checked later, when the network is rebuilt. Print an error message
    and exit with status 1 if the file cannot be read or is not a valid
    model.
    """

    path = Path(filepath)
    if not path.exists():
        print(f"Error: '{path}' not found.",
              file=sys.stderr)
        sys.exit(1)

    try:
        with open(path, "r") as f:
            model = json.load(f)
            if not isinstance(model, dict):
                raise ValueError(f"'{path}' invalid format.")
            required_keys = {"norm_params", "label", "layers"}
            if not required_keys.issubset(model.keys()):
                raise ValueError(
                    f"'{path}' file is missing required parameters."
                )
            try:
                check_layers(model["layers"])
                check_states(model["label"])
                check_norm_params(model["norm_params"])
            except ValueError as error:
                raise ValueError(f"invalid model '{path}': {error}")
            print(f"> loading model '{path}'...")
            return model
    except json.JSONDecodeError:
        print(f"Error: '{path}' is corrupted or malformed.", file=sys.stderr)
        sys.exit(1)

    except (PermissionError, FileNotFoundError,
            IsADirectoryError) as error:
        print(f"Error: cannot read '{error.filename}': "
              f"{(error.strerror or str(error)).lower()}.", file=sys.stderr)
        sys.exit(1)

    except (TypeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
