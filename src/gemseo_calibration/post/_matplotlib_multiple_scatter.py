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
"""A matplotlib-based implementation of `MultipleScatter`.."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gemseo.post.dataset.plot._matplotlib.plot import MatplotlibPlot

from gemseo_calibration.post.multiple_scatter_settings import MultipleScatter_Settings

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from gemseo.util.typing import RealArray
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class MultipleScatter(MatplotlibPlot[MultipleScatter_Settings]):
    """Overlay several scatter y_i versus x."""

    def _create_figures(
        self,
        fig: Figure | None,
        axes: Axes | None,
        bounds: tuple[float, float],
        reference: RealArray,
        y: Iterable[str],
        y_comp: Mapping[str, int],
    ) -> list[Figure]:
        """
        Args:
            bounds: The lower and upper bounds of the reference values.
            reference: The reference values.
            y: The names of the variables on the y-axis.
            y_comp: The components of these variables.
        """  # noqa: D205 D212
        settings = self._settings
        fig, axes = self._get_figure_and_axes(fig, axes)
        axes.plot(bounds, bounds, color="gray", linestyle="--", marker="o")
        settings.set_colors(settings.color)
        settings.set_linestyles(settings.linestyle or "")
        settings.set_markers(settings.marker or "o")
        for index, name in enumerate(y):
            axes.plot(
                reference,
                self._common_dataset.get_view(variable_names=name).to_numpy()[
                    :, y_comp[name]
                ],
                color=settings.color[index],
                marker=settings.marker[index],
                linestyle=settings.linestyle[index],
                label=settings.labels.get(name, name),
            )
        if settings.xmin is not None or settings.xmax is not None:
            axes.set_xlim(settings.xmin, settings.xmax)

        if settings.ymin is not None or settings.ymax is not None:
            axes.set_ylim(settings.ymin, settings.ymax)

        axes.grid(visible=settings.grid)
        font_size = settings.font_size
        axes.tick_params(labelsize=font_size)
        axes.set_xlabel(settings.xlabel, fontsize=font_size)
        axes.set_ylabel(settings.ylabel, fontsize=font_size)
        axes.set_title(settings.title, fontsize=font_size * 1.2)
        axes.legend(loc=settings.legend_location, fontsize=font_size)
        return [fig]
