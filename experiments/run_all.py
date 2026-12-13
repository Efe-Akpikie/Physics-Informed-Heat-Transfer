"""Run the scientific studies with reusable, matched GD/SGD trials."""

import argparse
from .common import add_arguments, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    execute(
        [
            "optimizer_comparison",
            "noise_sensitivity",
            "data_efficiency",
            "diffusivity_recovery",
            "supervised_comparison",
        ],
        **vars(args),
    )


if __name__ == "__main__":
    main()
