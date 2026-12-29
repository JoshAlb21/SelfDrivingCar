"""Train a selected algorithm. See --help for options."""
import sys
from rl_sd_car.benchmark import cli

if __name__ == "__main__":
    cli(["train", *sys.argv[1:]])
