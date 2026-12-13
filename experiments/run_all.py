"""Run deduplicated scientific trials and short CPU scaling benchmarks."""
import argparse
from .common import add_arguments, execute
from .cpu_benchmark import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    execute(["optimizer_comparison", "noise_sensitivity", "data_efficiency",
             "diffusivity_recovery", "supervised_comparison"], **vars(args))
    benchmark(output=f"{args.root}/cpu_benchmark", iterations=100, repeats=3)


if __name__ == "__main__":
    main()
