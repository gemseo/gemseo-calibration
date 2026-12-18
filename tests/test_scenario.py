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
"""Test the class CalibrationScenario."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gemseo.discipline import AutoPyDiscipline
from gemseo.optimization import NLOPT_COBYLA_Settings
from gemseo.post import OptHistoryView
from gemseo.post import OptHistoryView_Settings
from gemseo.space import DesignSpace
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy.testing import assert_equal

from gemseo_calibration.calibrator import Calibrator
from gemseo_calibration.metrics.settings import CalibrationMetricSettings
from gemseo_calibration.post.data_versus_model.post import DataVersusModel
from gemseo_calibration.post.data_versus_model.settings import DataVersusModel_Settings
from gemseo_calibration.scenario import CalibrationScenario

if TYPE_CHECKING:
    from gemseo.discipline import Discipline


@pytest.fixture
def calibration_space() -> DesignSpace:
    """The space of the parameters to calibrate."""
    space = DesignSpace()
    space.add_variable("a", lower_bound=0.0, upper_bound=1.0, value=0.5)
    space.add_variable("b", lower_bound=0.0, upper_bound=1.0, value=0.5)
    return space


@pytest.fixture
def calibration_scenario(
    metric_factory,
    discipline: Discipline,
    calibration_space: DesignSpace,
) -> CalibrationScenario:
    """The scenario to calibrate the discipline with the reference input data."""
    scenario = CalibrationScenario(
        discipline,
        "x",
        CalibrationMetricSettings(output_name="y", metric_name="MetricObj"),
        calibration_space,
        name="calib",
    )
    scenario.add_constraint(
        [
            CalibrationMetricSettings(output_name="y", metric_name="MetricCstr"),
            CalibrationMetricSettings(output_name="z", metric_name="MetricCstr"),
        ],
        "ineq",
        value=0.05,
    )
    return scenario


def test_init(calibration_scenario):
    """Check the initialization of the CalibrationScenario + add of the constraint."""
    assert calibration_scenario.formulation_name == "DisciplinaryOpt"
    assert len(calibration_scenario.disciplines) == 1
    assert isinstance(calibration_scenario.disciplines[0], Calibrator)
    assert list(calibration_scenario.design_space.variables) == ["a", "b"]
    assert calibration_scenario.name == "calib"
    assert isinstance(calibration_scenario.calibrator, Calibrator)
    assert calibration_scenario.formulation.problem.minimize_objective is False


@pytest.mark.parametrize("list_of_disciplines", [False, True])
@pytest.mark.parametrize("list_of_inputs", [False, True])
@pytest.mark.parametrize("list_of_outputs", [False, True])
@pytest.mark.parametrize("list_of_constraints", [False, True])
def test_init_list(
    metric_factory,
    discipline,
    calibration_space,
    list_of_disciplines,
    list_of_inputs,
    list_of_outputs,
    list_of_constraints,
):
    """Check the instantiation of a scenario with or without lists of variables."""
    disciplines = [discipline] if list_of_disciplines else discipline
    inputs = ["x"] if list_of_inputs else "x"
    output = CalibrationMetricSettings(output_name="y", metric_name="MetricObj")
    outputs = [output] if list_of_outputs else output
    constraint = CalibrationMetricSettings(output_name="z", metric_name="MetricCstr")
    constraints = [constraint] if list_of_constraints else constraint
    scenario = CalibrationScenario(disciplines, inputs, outputs, calibration_space)
    scenario.add_constraint(constraints)
    assert list(scenario.calibrator.scenario.input_space.variables) == ["x"]
    assert scenario.calibrator.scenario.formulation.problem.function_names == ["y", "z"]


def test_calibration_adapter(calibration_scenario):
    """Check the calibrator after initialization + add of the constraint."""
    names_to_metrics = calibration_scenario.calibrator._Calibrator__names_to_metrics
    assert sorted(names_to_metrics.keys()) == [
        "0.5*MetricCstr[y]+0.5*MetricCstr[z]",
        "MetricObj[y]",
    ]


def test_constraint(calibration_scenario):
    """Test the constraint added to the inner optimization problem.

    with the reference input data.
    """
    constraints = calibration_scenario.formulation.problem.constraints
    assert len(constraints) == 1
    assert str(constraints[0]) == "0.5*MetricCstr[y]+0.5*MetricCstr[z](a, b) <= 0.05"


def _check_calibration(calibration_scenario, reference_data) -> None:
    """Check the calibration scenario after its execution.

    Args:
        calibration_scenario: The executed calibration scenario.
        reference_data: The reference data used for the calibration.
    """
    assert calibration_scenario.calibrator.reference_data is reference_data
    assert calibration_scenario.prior_parameters == {
        "a": array([0.5]),
        "b": array([0.5]),
    }
    assert (
        calibration_scenario.posterior_parameters
        != calibration_scenario.prior_parameters
    )
    assert set(calibration_scenario.posterior_parameters.keys()) == {"a", "b"}


def test_execute_with_reference_data(calibration_scenario, reference_data):
    """Check the execution with the reference data passed to execute()."""
    calibration_scenario.execute(
        NLOPT_COBYLA_Settings(max_iter=10), reference_data=reference_data
    )
    _check_calibration(calibration_scenario, reference_data)


def test_execute_after_set_reference_data(calibration_scenario, reference_data):
    """Check the execution with the reference data set beforehand."""
    calibration_scenario.set_reference_data(reference_data)
    calibration_scenario.execute(NLOPT_COBYLA_Settings(max_iter=10))
    _check_calibration(calibration_scenario, reference_data)


def test_add_constraint_after_set_reference_data(
    metric_factory, discipline, calibration_space, reference_data
):
    """Check that a constraint added after the reference data uses them."""
    scenario = CalibrationScenario(
        discipline,
        "x",
        CalibrationMetricSettings(output_name="y", metric_name="MetricObj"),
        calibration_space,
    )
    scenario.set_reference_data(reference_data)
    scenario.add_constraint(
        CalibrationMetricSettings(output_name="z", metric_name="MSE")
    )
    scenario.execute(NLOPT_COBYLA_Settings(max_iter=1))
    # At the prior b=0.5, z=[0.25, 0.5] while the reference is [-1, -2].
    assert scenario.calibrator.io.output_data["MSE[z]"][0] == pytest.approx(3.90625)


def test_add_constraint_on_output_missing_from_reference_data(
    metric_factory, discipline, calibration_space, reference_data
):
    """Check a constraint on an output missing from the current reference data."""
    scenario = CalibrationScenario(
        discipline,
        "x",
        CalibrationMetricSettings(output_name="y", metric_name="MSE"),
        calibration_space,
    )
    scenario.set_reference_data({"x": reference_data["x"], "y": reference_data["y"]})
    scenario.add_constraint(
        CalibrationMetricSettings(output_name="z", metric_name="MSE")
    )
    scenario.execute(NLOPT_COBYLA_Settings(max_iter=1), reference_data=reference_data)
    assert scenario.calibrator.io.output_data["MSE[z]"][0] == pytest.approx(3.90625)


def test_execute_without_reference_data(calibration_scenario, snapshot):
    """Check that executing without reference data raises an error."""
    with assert_exception(ValueError, snapshot):
        calibration_scenario.execute(NLOPT_COBYLA_Settings(max_iter=10))


def test_posts(calibration_scenario):
    """Check the list of available post-processings."""
    posts = calibration_scenario.posts
    assert "OptHistoryView" in posts
    assert "DataVersusModel" in posts


@pytest.mark.parametrize(
    ("settings", "post_class"),
    [
        (OptHistoryView_Settings(save=False, show=False), OptHistoryView),
        (
            DataVersusModel_Settings(output="y", save=False, show=False),
            DataVersusModel,
        ),
    ],
    ids=["gemseo_post", "calibration_post"],
)
def test_post_process(calibration_scenario, reference_data, settings, post_class):
    """Check the post-processing of a calibration scenario."""
    calibration_scenario.execute(
        NLOPT_COBYLA_Settings(max_iter=2), reference_data=reference_data
    )
    assert isinstance(calibration_scenario.post_process(settings), post_class)


def test_post_process_after_set_reference_data(calibration_scenario, reference_data):
    """Check that the post-processing uses the reference data of the last execution."""
    calibration_scenario.execute(
        NLOPT_COBYLA_Settings(max_iter=2), reference_data=reference_data
    )
    calibration_scenario.set_reference_data({
        name: value.repeat(2, axis=0) for name, value in reference_data.items()
    })
    post = calibration_scenario.post_process(
        DataVersusModel_Settings(output="y", save=False, show=False)
    )
    assert_equal(post._reference_data, reference_data)


def f(x: float, p: float) -> float:
    y = x + p
    return y  # noqa: RET504


def test_float_calibration_parameter():
    """Check that CalibrationScenario supports disciplines with float arguments."""
    discipline = AutoPyDiscipline(f)

    calibration_space = DesignSpace()
    calibration_space.add_variable("p", lower_bound=-1.0, upper_bound=1.0, value=-1.0)

    reference_data = {
        "x": array([[0.5], [1.0]]),
        "y": array([[1.0], [1.5]]),
    }

    scenario = CalibrationScenario(
        discipline,
        "x",
        CalibrationMetricSettings(output_name="y", metric_name="MSE"),
        calibration_space,
    )
    scenario.execute(NLOPT_COBYLA_Settings(max_iter=10), reference_data=reference_data)
    assert scenario.optimization_result.x_opt == 0.5
