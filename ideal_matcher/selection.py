"""
Selection of the four ideal functions with the least-squares criterion.

For a training function t and an ideal function k, the sum of squared
y-deviations over all n shared x-values is

    SSE(t, k) = sum_i (y_t(x_i) - y_k(x_i))^2

For every training function the ideal function with the smallest SSE is
chosen. The largest single deviation of that pair is kept as well, because it
defines the tolerance used later when mapping the test data.
"""

import math
from dataclasses import dataclass

import numpy as np

from .exceptions import SelectionError


@dataclass(frozen=True)
class FunctionMatch:
    """
    Result of the selection for one training function.

    :ivar training_column: name of the training function, e.g. ``"y1"``
    :ivar ideal_column: name of the chosen ideal function, e.g. ``"y42"``
    :ivar sse: sum of squared deviations of the pair
    :ivar max_deviation: largest absolute deviation of the pair
    """

    training_column: str
    ideal_column: str
    sse: float
    max_deviation: float

    TOLERANCE_FACTOR = math.sqrt(2)

    @property
    def ideal_number(self):
        """Number of the chosen ideal function as an int (``"y42"`` -> 42)."""
        return int(self.ideal_column.lstrip("y"))

    @property
    def threshold(self):
        """Largest allowed deviation of a test point: max_deviation * sqrt(2)."""
        return self.max_deviation * self.TOLERANCE_FACTOR


class LeastSquaresSelector:
    """Chooses the best-fitting ideal function for every training function."""

    def __init__(self, training, ideal):
        """
        :param training: DataFrame with x and the training functions
        :param ideal: DataFrame with x and the ideal functions
        :raises SelectionError: if the two tables share no x-values
        """
        self.training_columns = [c for c in training.columns if c != "x"]
        self.ideal_columns = [c for c in ideal.columns if c != "x"]
        # prefix the columns so that y1 of both tables can live side by side
        left = training.rename(columns=lambda c: c if c == "x" else f"train_{c}")
        right = ideal.rename(columns=lambda c: c if c == "x" else f"ideal_{c}")
        merged = left.merge(right, on="x")  # keep only x-values present in both
        if merged.empty:
            raise SelectionError("training data and ideal functions share no x-values")
        if len(merged) < len(training):
            raise SelectionError("some training x-values are missing in the ideal functions")
        self._train = merged[[f"train_{c}" for c in self.training_columns]].to_numpy()
        self._ideal = merged[[f"ideal_{c}" for c in self.ideal_columns]].to_numpy()

    def sse_matrix(self):
        """
        Compute the SSE of every training/ideal pair at once with NumPy
        broadcasting.

        :return: array of shape (number of training functions, number of
                 ideal functions)
        """
        # (n, T, 1) - (n, 1, K) -> (n, T, K), then sum over the n x-values
        diff = self._train[:, :, None] - self._ideal[:, None, :]
        return (diff ** 2).sum(axis=0)

    def select(self):
        """
        Pick the ideal function with the smallest SSE for every training
        function.

        :return: list of :class:`FunctionMatch`, one per training function
        """
        sse = self.sse_matrix()
        matches = []
        for t_index, t_name in enumerate(self.training_columns):
            k_index = int(np.argmin(sse[t_index]))
            deviations = np.abs(self._train[:, t_index] - self._ideal[:, k_index])
            matches.append(FunctionMatch(
                training_column=t_name,
                ideal_column=self.ideal_columns[k_index],
                sse=float(sse[t_index, k_index]),
                max_deviation=float(deviations.max()),
            ))
        return matches
