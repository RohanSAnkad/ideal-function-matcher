"""
ideal_matcher
=============

A small object-oriented package that

1. loads training data, ideal functions and test data from CSV files,
2. stores them in an SQLite database via SQLAlchemy,
3. selects for every training function the ideal function with the smallest
   sum of squared y-deviations (least squares),
4. maps every test point to one of the selected ideal functions if its
   deviation does not exceed the largest training deviation by more than a
   factor of sqrt(2), and
5. visualises all data with Bokeh.

Course: DLMDSPWP01 - Programming with Python (IU International University).
"""

__version__ = "1.0.0"
