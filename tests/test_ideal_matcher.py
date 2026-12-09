"""
Unit tests for the ideal_matcher package (run with ``python -m unittest``).

Small synthetic datasets are created in temporary folders, so the tests do
not need the real assignment data.
"""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ideal_matcher.database import DatabaseManager
from ideal_matcher.datasets import IdealFunctionsDataset, TestDataset, TrainingDataset
from ideal_matcher.exceptions import (DatasetError, IdealMatcherError,
                                      MissingXValueError, SelectionError)
from ideal_matcher.mapping import TestPointMapper
from ideal_matcher.selection import FunctionMatch, LeastSquaresSelector


def make_ideal(x):
    """Ideal functions where y{k}(x) = k * x, for k = 1..50."""
    return pd.DataFrame({"x": x, **{f"y{k}": k * x for k in range(1, 51)}})


def make_training(x):
    """Training functions equal to ideal y3, y7, y20, y42 plus a small offset."""
    return pd.DataFrame({"x": x, "y1": 3 * x + 0.1, "y2": 7 * x - 0.2,
                         "y3": 20 * x + 0.05, "y4": 42 * x})


class TempDirTestCase(unittest.TestCase):
    """Base test case that provides a temporary folder (inheritance in tests)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write_csv(self, name, frame):
        """Write a DataFrame to the temp folder and return the path."""
        path = self.tmp / name
        frame.to_csv(path, index=False)
        return path


class DatasetTests(TempDirTestCase):
    """Tests for the CSV dataset classes."""

    def test_training_loads_and_sorts(self):
        frame = make_training(np.array([2.0, 0.0, 1.0]))
        data = TrainingDataset(self.write_csv("t.csv", frame)).data
        self.assertEqual(list(data["x"]), [0.0, 1.0, 2.0])

    def test_column_names_are_normalised(self):
        frame = make_training(np.arange(3.0)).rename(columns={"x": " X ", "y1": "Y1"})
        data = TrainingDataset(self.write_csv("t.csv", frame)).data
        self.assertIn("x", data.columns)
        self.assertIn("y1", data.columns)

    def test_missing_file_raises(self):
        with self.assertRaises(DatasetError):
            TrainingDataset(self.tmp / "nope.csv").load()

    def test_missing_column_raises(self):
        frame = pd.DataFrame({"x": [1.0], "y1": [1.0]})
        with self.assertRaises(DatasetError) as ctx:
            TrainingDataset(self.write_csv("t.csv", frame)).load()
        self.assertIn("y2", str(ctx.exception))

    def test_non_numeric_raises(self):
        frame = pd.DataFrame({"x": [1.0], "y": ["abc"]})
        with self.assertRaises(DatasetError):
            TestDataset(self.write_csv("test.csv", frame)).load()

    def test_empty_file_raises(self):
        path = self.tmp / "empty.csv"
        path.write_text("")
        with self.assertRaises(DatasetError):
            TestDataset(path).load()

    def test_ideal_requires_fifty_functions(self):
        frame = make_ideal(np.arange(3.0)).drop(columns=["y50"])
        with self.assertRaises(DatasetError):
            IdealFunctionsDataset(self.write_csv("i.csv", frame)).load()

    def test_ideal_rejects_duplicate_x(self):
        frame = make_ideal(np.array([1.0, 1.0, 2.0]))
        with self.assertRaises(DatasetError):
            IdealFunctionsDataset(self.write_csv("i.csv", frame)).load()

    def test_test_data_is_read_line_by_line(self):
        frame = pd.DataFrame({"x": [3.0, 1.0], "y": [9.0, 1.0]})
        points = list(TestDataset(self.write_csv("test.csv", frame)).iter_points())
        self.assertEqual(points, [(3.0, 9.0), (1.0, 1.0)])  # file order is kept

    def test_custom_exception_is_package_error(self):
        self.assertTrue(issubclass(DatasetError, IdealMatcherError))


class SelectionTests(unittest.TestCase):
    """Tests for the least-squares selection."""

    def setUp(self):
        self.x = np.linspace(-5, 5, 21)
        self.matches = LeastSquaresSelector(make_training(self.x), make_ideal(self.x)).select()

    def test_correct_functions_are_chosen(self):
        self.assertEqual([m.ideal_column for m in self.matches], ["y3", "y7", "y20", "y42"])

    def test_sse_and_max_deviation(self):
        first = self.matches[0]  # constant offset of 0.1 at every x
        self.assertAlmostEqual(first.sse, len(self.x) * 0.1 ** 2)
        self.assertAlmostEqual(first.max_deviation, 0.1)

    def test_threshold_is_sqrt2_times_max_deviation(self):
        m = self.matches[1]
        self.assertAlmostEqual(m.threshold, m.max_deviation * math.sqrt(2))

    def test_ideal_number(self):
        self.assertEqual(self.matches[3].ideal_number, 42)

    def test_no_common_x_raises(self):
        with self.assertRaises(SelectionError):
            LeastSquaresSelector(make_training(np.arange(3.0)),
                                 make_ideal(np.arange(10.0, 13.0)))


class MappingTests(unittest.TestCase):
    """Tests for mapping test points with the sqrt(2) rule."""

    def setUp(self):
        x = np.linspace(-5, 5, 21)
        self.ideal = make_ideal(x)
        self.match = FunctionMatch("y1", "y3", sse=0.0, max_deviation=0.1)
        self.mapper = TestPointMapper(self.ideal, [self.match])

    def test_point_inside_threshold_is_mapped(self):
        result = self.mapper.map_point(1.0, 3.12)  # delta 0.12 < 0.1414
        self.assertTrue(result.is_mapped)
        self.assertAlmostEqual(result.delta_y, 0.12)

    def test_point_outside_threshold_is_not_mapped(self):
        result = self.mapper.map_point(1.0, 3.15)  # delta 0.15 > 0.1414
        self.assertFalse(result.is_mapped)
        self.assertIsNone(result.delta_y)

    def test_closest_function_wins(self):
        wide = [FunctionMatch("y1", "y3", 0.0, 10.0), FunctionMatch("y2", "y4", 0.0, 10.0)]
        result = TestPointMapper(self.ideal, wide).map_point(1.0, 3.9)
        self.assertEqual(result.match.ideal_column, "y4")

    def test_float_x_is_rounded_for_lookup(self):
        result = self.mapper.map_point(0.1 + 0.2 + 0.2, 1.5)  # 0.5000000000000001
        self.assertTrue(result.is_mapped)

    def test_unknown_x_raises(self):
        with self.assertRaises(MissingXValueError):
            self.mapper.map_point(99.0, 0.0)


class DatabaseTests(TempDirTestCase):
    """Tests for the SQLite persistence layer."""

    def setUp(self):
        super().setUp()
        self.db = DatabaseManager(str(self.tmp / "test.db"))

    def tearDown(self):
        self.db.close()
        super().tearDown()

    def test_training_table_has_five_columns(self):
        self.db.save_training_data(make_training(np.arange(3.0)))
        table = self.db.read_table(DatabaseManager.TRAINING_TABLE)
        self.assertEqual(list(table.columns),
                         ["X"] + [f"Y{i} (training func)" for i in range(1, 5)])

    def test_ideal_table_has_51_columns(self):
        self.db.save_ideal_functions(make_ideal(np.arange(3.0)))
        table = self.db.read_table(DatabaseManager.IDEAL_TABLE)
        self.assertEqual(len(table.columns), 51)

    def test_mapping_roundtrip(self):
        self.db.save_mapping(1.0, 3.1, 0.1, 3)
        self.db.save_mapping(-1.0, -3.0, 0.0, 3)
        rows = self.db.load_mappings()
        self.assertEqual([r.x for r in rows], [-1.0, 1.0])
        self.assertEqual(rows[1].ideal_function_no, 3)

    def test_result_table_column_names(self):
        self.db.save_mapping(1.0, 3.1, 0.1, 3)
        table = self.db.read_table("test_mapping")
        self.assertEqual(list(table.columns), ["X (test func)", "Y (test func)",
                                               "Delta Y (test func)", "No. of ideal func"])


if __name__ == "__main__":
    unittest.main()
