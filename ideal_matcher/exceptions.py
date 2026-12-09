"""
User-defined exceptions of the ideal_matcher package.

All exceptions inherit from :class:`IdealMatcherError`, so a caller can catch
every error raised by this package with a single ``except`` clause while still
being able to react to specific problems.
"""


class IdealMatcherError(Exception):
    """Base class of all exceptions raised by the ideal_matcher package."""


class DatasetError(IdealMatcherError):
    """Raised when a CSV dataset is missing, unreadable or badly structured."""

    def __init__(self, path, reason):
        """
        Create the exception.

        :param path: path of the CSV file that caused the problem
        :param reason: human-readable description of the problem
        """
        self.path = str(path)
        self.reason = reason
        super().__init__(f"Problem with dataset '{self.path}': {reason}")


class DatabaseWriteError(IdealMatcherError):
    """Raised when data cannot be written to or read from the SQLite database."""


class SelectionError(IdealMatcherError):
    """Raised when no ideal function can be selected for a training function."""


class MissingXValueError(IdealMatcherError):
    """Raised when a test point's x-value does not exist in the ideal functions."""

    def __init__(self, x):
        """
        Create the exception.

        :param x: the x-value that could not be found
        """
        self.x = x
        super().__init__(f"x = {x} does not exist in the ideal functions table")
