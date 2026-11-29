"""Run the matched-budget topology-migration study."""

from argparse import ArgumentParser
from pathlib import Path

from creation_prime.migration_study import experiment


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/migration"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("--workers must be at least one")
    experiment(options.output, workers=options.workers, quick=options.quick)
