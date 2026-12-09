"""
Bokeh visualisation of training data, chosen ideal functions and test points.

The output is a single standalone HTML file with three plots:

1. each training function with its chosen ideal function and tolerance band
   (ideal +/- max_deviation * sqrt(2));
2. all test points, coloured by the function they were assigned to;
3. the deviation of every assigned point as a share of its threshold
   (1.0 = exactly on the limit).
"""

from bokeh.io import output_file, save
from bokeh.layouts import column, gridplot
from bokeh.models import Range1d, Span
from bokeh.palettes import Category10
from bokeh.plotting import figure

COLORS = Category10[4]
TOOLS = "pan,wheel_zoom,box_zoom,reset,save"


class ResultPlotter:
    """Builds and saves all Bokeh figures for one run of the program."""

    def __init__(self, training, ideal, matches, results):
        """
        :param training: DataFrame with x, y1..y4
        :param ideal: DataFrame with x, y1..y50
        :param matches: list of FunctionMatch from the selector
        :param results: list of MappingResult for every test point
        """
        self.training = training
        self.ideal = ideal
        self.matches = matches
        self.results = results

    def training_figure(self, index, match):
        """Plot one training function with its chosen ideal function."""
        color = COLORS[index % len(COLORS)]
        x = self.ideal["x"]
        y = self.ideal[match.ideal_column]
        fig = figure(title=f"Training {match.training_column} → ideal {match.ideal_column}",
                     width=520, height=320, tools=TOOLS, x_axis_label="x", y_axis_label="y")
        fig.varea(x, y - match.threshold, y + match.threshold, fill_color=color, fill_alpha=0.15)
        fig.scatter(self.training["x"], self.training[match.training_column], size=3,
                    color="grey", alpha=0.6, legend_label="training data")
        fig.line(x, y, line_color=color, line_width=2, legend_label=f"ideal {match.ideal_column}")
        fig.legend.location = "top_left"
        return fig

    def test_figure(self):
        """Plot all test points, coloured by their assigned ideal function."""
        fig = figure(title="Test data assigned to the chosen ideal functions",
                     width=1040, height=420, tools=TOOLS, x_axis_label="x", y_axis_label="y")
        for index, match in enumerate(self.matches):
            color = COLORS[index % len(COLORS)]
            points = [r for r in self.results if r.match is match]
            fig.line(self.ideal["x"], self.ideal[match.ideal_column], line_color=color,
                     line_width=1.5, legend_label=match.ideal_column)
            fig.scatter([r.x for r in points], [r.y for r in points], size=7, color=color,
                        legend_label=match.ideal_column)
        unmapped = [r for r in self.results if not r.is_mapped]
        fig.scatter([r.x for r in unmapped], [r.y for r in unmapped], marker="x", size=8,
                    color="grey", legend_label="not assigned")
        fig.legend.click_policy = "hide"  # click a legend entry to hide it
        fig.add_layout(fig.legend[0], "right")
        return fig

    def deviation_figure(self):
        """Plot delta_y / threshold for every assigned test point."""
        fig = figure(title="Deviation of assigned test points relative to their threshold",
                     width=1040, height=300, tools=TOOLS, x_axis_label="x",
                     y_axis_label="deviation / threshold", y_range=Range1d(0, 1.1))
        for index, match in enumerate(self.matches):
            points = [r for r in self.results if r.match is match]
            fig.scatter([r.x for r in points], [r.delta_y / match.threshold for r in points],
                        size=7, color=COLORS[index % len(COLORS)], legend_label=match.ideal_column)
        fig.add_layout(Span(location=1.0, dimension="width", line_color="red",
                            line_dash="dashed", line_width=2))  # the limit
        fig.add_layout(fig.legend[0], "right")
        return fig

    def save(self, path="plots.html"):
        """
        Write all plots into one standalone HTML file.

        :param path: output file name
        :return: the path that was written
        """
        training = gridplot([self.training_figure(i, m) for i, m in enumerate(self.matches)], ncols=2)
        layout = column(training, self.test_figure(), self.deviation_figure())
        # mode="inline" embeds BokehJS, so the HTML file also opens offline
        output_file(path, title="DLMDSPWP01 - ideal function matching", mode="inline")
        save(layout)
        return path
