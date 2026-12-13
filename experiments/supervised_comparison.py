"""Matched MLP trained on observations alone versus physics-informed training."""

from .common import entry

if __name__ == "__main__":
    entry("supervised_comparison")
