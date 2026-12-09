"""
Persistence layer: everything that touches the SQLite database.

The training table (5 columns) and the ideal-functions table (51 columns) are
wide tables whose shape comes straight from the CSV files, so they are written
with ``pandas.DataFrame.to_sql`` through an SQLAlchemy engine.

The result table (Table 3 of the task) has a fixed structure and is therefore
modelled as an SQLAlchemy ORM class, :class:`TestMappingRecord`. Each mapped
test point is added through an ORM session.
"""

from pathlib import Path

import pandas as pd
from sqlalchemy import Float, Integer, create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .exceptions import DatabaseWriteError


class Base(DeclarativeBase):
    """Declarative base class for all ORM models of this project."""


class TestMappingRecord(Base):
    """
    One row of the result table: a test point, its deviation and the number
    of the ideal function it was assigned to.
    """

    __tablename__ = "test_mapping"
    __test__ = False  # stops pytest from treating this class as a test case

    # Exactly the four columns of Table 3. No surrogate id column is added;
    # the ORM identifies a row by (x, y) instead (see __mapper_args__).
    x: Mapped[float] = mapped_column("X (test func)", Float, nullable=False)
    y: Mapped[float] = mapped_column("Y (test func)", Float, nullable=False)
    delta_y: Mapped[float] = mapped_column("Delta Y (test func)", Float, nullable=False)
    ideal_function_no: Mapped[int] = mapped_column("No. of ideal func", Integer, nullable=False)

    __mapper_args__ = {"primary_key": [x, y]}

    def __repr__(self):
        """Readable representation, useful when debugging."""
        return (f"TestMappingRecord(x={self.x}, y={self.y}, "
                f"delta_y={self.delta_y:.4f}, ideal=y{self.ideal_function_no})")


class DatabaseManager:
    """Creates the SQLite file and reads/writes all tables."""

    TRAINING_TABLE = "training_data"
    IDEAL_TABLE = "ideal_functions"

    def __init__(self, db_path="assignment.db"):
        """
        Create (or open) the SQLite database file and the result table.

        :param db_path: path of the SQLite file; ":memory:" is allowed in tests
        :raises DatabaseWriteError: if the database cannot be created
        """
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.engine = create_engine(f"sqlite:///{db_path}")
            Base.metadata.drop_all(self.engine)  # start every run with a clean result table
            Base.metadata.create_all(self.engine)
        except SQLAlchemyError as exc:
            raise DatabaseWriteError(f"cannot create database '{db_path}': {exc}") from exc

    # ---- wide tables -------------------------------------------------------

    def _write_wide_table(self, frame, table, suffix):
        """
        Write a DataFrame whose first column is x and whose other columns are
        functions. The y-columns are renamed to match Tables 1 and 2 of the
        task, e.g. ``y1`` becomes ``Y1 (training func)``.

        :param frame: DataFrame with columns x, y1, y2, ...
        :param table: name of the database table
        :param suffix: text appended to each y-column name
        """
        renamed = frame.rename(columns=lambda c: "X" if c == "x" else f"{c.upper()} ({suffix})")
        try:
            renamed.to_sql(table, self.engine, if_exists="replace", index=False)
        except (SQLAlchemyError, ValueError) as exc:
            raise DatabaseWriteError(f"cannot write table '{table}': {exc}") from exc

    def save_training_data(self, frame):
        """Store the training data as a 5-column table (Table 1)."""
        self._write_wide_table(frame, self.TRAINING_TABLE, "training func")

    def save_ideal_functions(self, frame):
        """Store the ideal functions as a 51-column table (Table 2)."""
        self._write_wide_table(frame, self.IDEAL_TABLE, "ideal func")

    # ---- result table ------------------------------------------------------

    def save_mapping(self, x, y, delta_y, ideal_function_no):
        """
        Insert one mapped test point into the result table (Table 3).

        :param x: x-value of the test point
        :param y: y-value of the test point
        :param delta_y: absolute deviation from the assigned ideal function
        :param ideal_function_no: number of the ideal function, e.g. 42 for y42
        """
        record = TestMappingRecord(x=x, y=y, delta_y=delta_y,
                                   ideal_function_no=ideal_function_no)
        try:
            with Session(self.engine) as session:
                session.add(record)
                session.commit()
        except SQLAlchemyError as exc:
            raise DatabaseWriteError(f"cannot store test point x={x}: {exc}") from exc

    def load_mappings(self):
        """
        Read the result table back.

        :return: list of :class:`TestMappingRecord` objects ordered by x
        """
        with Session(self.engine) as session:
            stmt = select(TestMappingRecord).order_by(TestMappingRecord.x)
            return list(session.scalars(stmt))

    def close(self):
        """Release all database connections held by the engine."""
        self.engine.dispose()

    def __enter__(self):
        """Allow ``with DatabaseManager(...) as db:``."""
        return self

    def __exit__(self, exc_type, exc, traceback):
        """Close the connections when the ``with`` block ends."""
        self.close()

    def read_table(self, table):
        """
        Read any table of the database into a DataFrame.

        :param table: table name
        :raises DatabaseWriteError: if the table cannot be read
        """
        try:
            return pd.read_sql_table(table, self.engine)
        except (SQLAlchemyError, ValueError) as exc:
            raise DatabaseWriteError(f"cannot read table '{table}': {exc}") from exc
