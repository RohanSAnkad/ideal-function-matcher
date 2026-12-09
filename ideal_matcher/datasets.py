"""
Classes for reading the three CSV inputs of the assignment.

The common behaviour (checking that the file exists, reading it with pandas,
normalising the column names, checking for missing values) lives in the
abstract base class :class:`CsvDataset`. The three subclasses only define
which columns they expect and add their own checks. This is the inheritance
hierarchy required by the task.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from .exceptions import DatasetError


class CsvDataset(ABC):
    """
    Abstract base class for a CSV file made of x-y value pairs.

    Subclasses must implement :attr:`expected_columns`.
    """

    def __init__(self, path):
        """
        Create a dataset object. The file is not read until :meth:`load`.

        :param path: path to the CSV file
        """
        self.path = Path(path)
        self._data = None

    @property
    @abstractmethod
    def expected_columns(self):
        """List of column names (lower case) the CSV file must contain."""

    def load(self):
        """
        Read the CSV file into a pandas DataFrame and validate it.

        :return: the validated DataFrame, sorted by x
        :raises DatasetError: if the file is missing, unreadable or invalid
        """
        if not self.path.is_file():
            raise DatasetError(self.path, "file not found")
        try:
            frame = pd.read_csv(self.path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            # standard exceptions from pandas are translated into our own one
            raise DatasetError(self.path, f"cannot be parsed ({exc})") from exc

        frame.columns = [str(c).strip().lower() for c in frame.columns]
        self._validate(frame)
        self._data = frame.sort_values("x").reset_index(drop=True)
        return self._data

    def _validate(self, frame):
        """
        Check the structure of a freshly read DataFrame.

        :param frame: DataFrame read from the CSV file
        :raises DatasetError: if columns are missing, values are missing or
                              values are not numeric
        """
        missing = [c for c in self.expected_columns if c not in frame.columns]
        if missing:
            raise DatasetError(self.path, f"missing column(s): {', '.join(missing)}")
        if frame.empty:
            raise DatasetError(self.path, "file contains no rows")
        subset = frame[self.expected_columns]
        if subset.isnull().values.any():
            raise DatasetError(self.path, "file contains empty values")
        if not all(pd.api.types.is_numeric_dtype(subset[c]) for c in subset.columns):
            raise DatasetError(self.path, "all values must be numeric")

    @property
    def data(self):
        """The loaded DataFrame (the file is read on first access)."""
        if self._data is None:
            self.load()
        return self._data

    @property
    def y_columns(self):
        """Names of all y-columns, i.e. every expected column except x."""
        return [c for c in self.expected_columns if c != "x"]

    def __len__(self):
        """Number of rows (x-values) in the dataset."""
        return len(self.data)


class TrainingDataset(CsvDataset):
    """The training data: one x-column and four training functions y1..y4."""

    @property
    def expected_columns(self):
        """x plus the four training functions."""
        return ["x", "y1", "y2", "y3", "y4"]


class IdealFunctionsDataset(CsvDataset):
    """The fifty ideal functions: one x-column and y1..y50."""

    NUMBER_OF_FUNCTIONS = 50

    @property
    def expected_columns(self):
        """x plus the fifty ideal functions."""
        return ["x"] + [f"y{i}" for i in range(1, self.NUMBER_OF_FUNCTIONS + 1)]

    def _validate(self, frame):
        """
        Run the general checks and additionally require unique x-values,
        because every test point is looked up by its x-value.
        """
        super()._validate(frame)
        if frame["x"].duplicated().any():
            raise DatasetError(self.path, "x-values must be unique")


class TestDataset(CsvDataset):
    """
    The test data: x-y pairs that are read and mapped one line at a time.

    The test file is intentionally not loaded into the database as a whole;
    :meth:`iter_points` yields the points line by line as the task requires.
    """

    __test__ = False  # stops pytest from treating this class as a test case

    @property
    def expected_columns(self):
        """x and y."""
        return ["x", "y"]

    def iter_points(self):
        """
        Yield the test points one line at a time, in file order.

        :return: generator of ``(x, y)`` tuples of floats
        :raises DatasetError: if the file is missing or a line is invalid
        """
        if not self.path.is_file():
            raise DatasetError(self.path, "file not found")
        reader = pd.read_csv(self.path, chunksize=1)  # one line per chunk
        for line_no, chunk in enumerate(reader, start=2):
            chunk.columns = [str(c).strip().lower() for c in chunk.columns]
            try:
                x = float(chunk["x"].iloc[0])
                y = float(chunk["y"].iloc[0])
            except (KeyError, ValueError) as exc:
                raise DatasetError(self.path, f"invalid line {line_no} ({exc})") from exc
            yield x, y
