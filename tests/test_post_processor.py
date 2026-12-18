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
"""Test the class CalibrationPostProcessor."""

from __future__ import annotations

from gemseo.post.core.base_post import BasePost
from gemseo.post.core.base_post_settings import BasePostSettings
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from numpy import array
from numpy import zeros

from gemseo_calibration.post_processor import CalibrationPostProcessor


class NewCalibrationPostProcessorSettings(BasePostSettings): ...


class NewCalibrationPostProcessor(
    CalibrationPostProcessor[NewCalibrationPostProcessorSettings]
):
    """A new calibration post processor."""

    def _plot(self, settings: NewCalibrationPostProcessorSettings) -> None:
        return


def test_post():
    """Test that the base class CalibrationPostProcessor is correctly initialized."""
    opt_problem = Rosenbrock()
    opt_problem.bind_functions()
    opt_problem.evaluate_functions(zeros(2))
    reference_data = {"y": array([[1.0]])}
    prior_model_data = {"y": array([[2.0]])}
    posterior_model_data = {"y": array([[3.0]])}
    post = NewCalibrationPostProcessor(
        opt_problem, reference_data, prior_model_data, posterior_model_data
    )
    assert post.optimization_problem == opt_problem
    assert isinstance(post, BasePost)
    assert post._reference_data is reference_data
    assert post._prior_model_data is prior_model_data
    assert post._posterior_model_data is posterior_model_data
