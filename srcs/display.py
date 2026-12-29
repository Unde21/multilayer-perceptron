"""Terminal colors shared by the programs."""

import sys

GREEN = "\033[32m"
RED = "\033[31m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def color(text: str, *codes: str) -> str:
    """Wrap text in color codes, only if the output is a terminal."""

    if not sys.stdout.isatty():
        return text
    return f"{''.join(codes)}{text}{RESET}"


def print_hyperparams(hyperparams: dict,
                      requested_batch: int | None = None) -> None:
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
    print(f"{'optimizer':<15}: {hyperparams['optimizer']}")
    print(f"{'patience':<15}: {hyperparams['patience']}")
    print(f"{'min_delta':<15}: {hyperparams['min_delta']}")

    seed = f"{hyperparams['seed']}"
    if hyperparams["seed"] is None:
        seed = 'random'
    print(f"{'seed':<15}: {seed}\n")
