"""
Mapping of the test points to the four chosen ideal functions.

A test point (x, y) may be assigned to a chosen ideal function k if

    |y - y_k(x)| <= max_deviation_k * sqrt(2)

where max_deviation_k is the largest deviation between k and the training
function it was chosen for. If several functions qualify, the one with the
smallest deviation wins. If none qualifies, the point stays unassigned.
"""

from dataclasses import dataclass

from .exceptions import MissingXValueError


@dataclass(frozen=True)
class MappingResult:
    """
    Outcome of mapping a single test point.

    :ivar x: x-value of the test point
    :ivar y: y-value of the test point
    :ivar match: the :class:`~ideal_matcher.selection.FunctionMatch` it was
                 assigned to, or ``None`` if it was not assigned
    :ivar delta_y: absolute deviation from the assigned function (or ``None``)
    """

    x: float
    y: float
    match: object = None
    delta_y: float = None

    @property
    def is_mapped(self):
        """True if the point was assigned to an ideal function."""
        return self.match is not None


class TestPointMapper:
    """Decides for each test point whether and to which function it belongs."""

    __test__ = False  # stops pytest from treating this class as a test case

    def __init__(self, ideal, matches, decimals=6):
        """
        :param ideal: DataFrame of all ideal functions (x, y1..y50)
        :param matches: list of :class:`FunctionMatch` from the selector
        :param decimals: x-values are rounded to this many decimals before the
                         lookup, so that 0.30000000000000004 finds 0.3
        """
        self.matches = matches
        self.decimals = decimals
        columns = [m.ideal_column for m in matches]
        rounded = ideal.assign(x=ideal["x"].round(decimals))
        # dictionary {x: {"y42": value, ...}} gives O(1) lookups per test point
        self._lookup = rounded.set_index("x")[columns].to_dict(orient="index")

    def ideal_values_at(self, x):
        """
        Return the values of the chosen ideal functions at x.

        :raises MissingXValueError: if x is not in the ideal functions table
        """
        try:
            return self._lookup[round(x, self.decimals)]
        except KeyError:
            raise MissingXValueError(x) from None

    def map_point(self, x, y):
        """
        Map one test point.

        :param x: x-value of the test point
        :param y: y-value of the test point
        :return: :class:`MappingResult`
        """
        values = self.ideal_values_at(x)
        best_match, best_delta = None, None
        for match in self.matches:
            delta = abs(y - values[match.ideal_column])
            if delta <= match.threshold and (best_delta is None or delta < best_delta):
                best_match, best_delta = match, delta
        return MappingResult(x=x, y=y, match=best_match, delta_y=best_delta)
