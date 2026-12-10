# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                           documentation
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Test the class MultipleScatter plotting variable y_i versus a variable x."""

from __future__ import annotations

import pytest
from gemseo.dataset import Dataset
from matplotlib import pyplot as plt
from numpy import array

from gemseo_calibration.post.multiple_scatter import MultipleScatter
from gemseo_calibration.post.multiple_scatter_settings import MultipleScatter_Settings


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """A dataset containing 3 samples of variables x, y and z (dim(z)=2)."""
    sample1 = [0.0, 0.0, 1.0, 0.25]
    sample2 = [0.5, 0.5, 0.75, 0.75]
    sample3 = [1.0, 1.0, 0.25, 1.0]
    data_array = array([sample1, sample2, sample3])
    variable_names_to_n_components = {"x": 1, "y1": 1, "y2": 2}
    return Dataset.from_array(
        data_array,
        variable_names=["x", "y1", "y2"],
        variable_name_to_n_components=variable_names_to_n_components,
    )


# The test parameters, mapping a test name to the settings of MultipleScatter.
TEST_PARAMETERS = {
    "default": MultipleScatter_Settings(x="x", y="y1"),
    "with_color": MultipleScatter_Settings(x="x", y=["y1"], color="red"),
    "with_2_outputs": MultipleScatter_Settings(x="x", y=["y1", "y2"]),
    "with_2_outputs_and_color": MultipleScatter_Settings(
        x="x", y=["y1", "y2"], color="red"
    ),
    "with_2_outputs_and_colors": MultipleScatter_Settings(
        x="x", y=["y1", "y2"], color=["red", "blue"]
    ),
    "with_2_outputs_components": MultipleScatter_Settings(
        x="x", y=["y1", "y2"], y_comp={"y2": 1}
    ),
    "with_style": MultipleScatter_Settings(
        x="x",
        y=["y1", "y2"],
        xmin=-0.5,
        xmax=1.5,
        ymin=-0.5,
        ymax=1.5,
        marker=["s", "^"],
        linestyle="-",
        legend_location="upper left",
        font_size=14,
    ),
}


@pytest.mark.parametrize(
    "settings",
    TEST_PARAMETERS.values(),
    ids=TEST_PARAMETERS.keys(),
)
@pytest.mark.parametrize("fig_and_axes", [False, True])
def test_plot(settings, dataset, fig_and_axes, snapshot_matplotlib):
    """Test images created by MultipleScatter._plot against references."""
    plot = MultipleScatter(dataset, settings.model_copy(deep=True))
    fig, axes = (
        (None, None)
        if not fig_and_axes
        else plt.subplots(figsize=plot.settings.fig_size)
    )
    plot.execute(save=False, show=False, fig=fig, ax=axes)
