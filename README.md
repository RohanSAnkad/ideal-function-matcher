# Ideal Function Matcher

Written assignment for the course **Programming with Python (DLMDSPWP01)** at IU International University of Applied Sciences.

The program

1. loads four training functions, fifty ideal functions and a test dataset from CSV files,
2. stores them in an SQLite database using SQLAlchemy,
3. selects for each training function the ideal function with the smallest sum of squared deviations (least squares),
4. reads the test data line by line and assigns each point to a chosen ideal function if its deviation does not exceed the largest training deviation by more than a factor of √2,
5. visualises all data and deviations with Bokeh.

## Project structure

```
main.py                     command-line entry point
ideal_matcher/
    datasets.py             CSV loading (abstract base class + 3 subclasses)
    database.py             SQLite / SQLAlchemy layer
    selection.py            least-squares selection
    mapping.py              √2 tolerance rule for test points
    visualization.py        Bokeh plots
    exceptions.py           user-defined exceptions
tests/
    test_ideal_matcher.py   24 unit tests
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.13, pandas 3.0, NumPy 2.5, SQLAlchemy 2.1 and Bokeh 3.10.

## Usage

The folder `data/` contains the dataset provided for the course (`train.csv`, `ideal.csv`, `test.csv`). Run:

```bash
python main.py
```

Results are written to `output/assignment.db` (tables `training_data`, `ideal_functions`, `test_mapping`) and `output/plots.html`.
Other paths can be given with `--train`, `--ideal`, `--test`, `--db` and `--plot`.

## Results

The folder `output/` contains the results of the last run:

- `assignment.db`: SQLite database with the tables `training_data`, `ideal_functions` and `test_mapping`
- `plots.html`: interactive Bokeh plots (open in any web browser)

Chosen ideal functions: y1 → y13, y2 → y24, y3 → y36, y4 → y40. 34 of 100 test points were assigned.

## Tests

```bash
python -m unittest -v
```

## Author

Rohan Somashekhar Ankad
