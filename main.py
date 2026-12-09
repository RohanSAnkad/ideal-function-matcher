"""
Command-line entry point.

Usage::

    python main.py --train data/train.csv --ideal data/ideal.csv \\
                   --test data/test.csv --db output/assignment.db \\
                   --plot output/plots.html
"""

import argparse
import logging
import sys

from ideal_matcher.database import DatabaseManager
from ideal_matcher.datasets import IdealFunctionsDataset, TestDataset, TrainingDataset
from ideal_matcher.exceptions import IdealMatcherError, MissingXValueError
from ideal_matcher.mapping import TestPointMapper
from ideal_matcher.selection import LeastSquaresSelector
from ideal_matcher.visualization import ResultPlotter

log = logging.getLogger("ideal_matcher")


def parse_args(argv=None):
    """Read the file paths from the command line."""
    parser = argparse.ArgumentParser(description="Match training/test data to ideal functions.")
    parser.add_argument("--train", default="data/train.csv", help="training CSV file")
    parser.add_argument("--ideal", default="data/ideal.csv", help="ideal functions CSV file")
    parser.add_argument("--test", default="data/test.csv", help="test CSV file")
    parser.add_argument("--db", default="output/assignment.db", help="SQLite output file")
    parser.add_argument("--plot", default="output/plots.html", help="Bokeh HTML output file")
    return parser.parse_args(argv)


def run(args):
    """
    Execute the whole workflow.

    :param args: parsed command-line arguments
    :return: tuple (list of FunctionMatch, list of MappingResult)
    """
    # 1. read CSV files
    training = TrainingDataset(args.train).data
    ideal = IdealFunctionsDataset(args.ideal).data
    test = TestDataset(args.test)
    log.info("Loaded %d training rows and %d ideal-function rows", len(training), len(ideal))

    # 2. store training data and ideal functions in SQLite
    db = DatabaseManager(args.db)
    db.save_training_data(training)
    db.save_ideal_functions(ideal)

    # 3. choose the four ideal functions
    matches = LeastSquaresSelector(training, ideal).select()
    for m in matches:
        log.info("%s -> %s  SSE=%.4f  max dev=%.4f  threshold=%.4f",
                 m.training_column, m.ideal_column, m.sse, m.max_deviation, m.threshold)

    # 4. map test data line by line and store every mapped point
    mapper = TestPointMapper(ideal, matches)
    results = []
    for x, y in test.iter_points():
        try:
            result = mapper.map_point(x, y)
        except MissingXValueError as exc:
            log.warning("Skipped test point: %s", exc)
            continue
        results.append(result)
        if result.is_mapped:
            db.save_mapping(x, y, result.delta_y, result.match.ideal_number)
    mapped = sum(r.is_mapped for r in results)
    log.info("Mapped %d of %d test points", mapped, len(results))

    # 5. visualise
    path = ResultPlotter(training, ideal, matches, results).save(args.plot)
    log.info("Plots written to %s", path)
    return matches, results


def main(argv=None):
    """Run the program and turn package errors into a clean exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run(parse_args(argv))
    except IdealMatcherError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
