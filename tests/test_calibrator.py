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
"""Test the class Calibrator."""

from __future__ import annotations

import pytest
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy.testing import assert_equal

from gemseo_calibration.calibrator import Calibrator
from gemseo_calibration.metrics.settings import CalibrationMetricSettings

CSTR_NAME = "0.5*MetricCstr[y]+0.5*MetricCstr[z]"


@pytest.fixture
def adapter(metric_factory, discipline) -> Calibrator:
    """The calibration adapter to compute calibration metrics from reference data."""
    discipline = Calibrator(
        discipline,
        ["x"],
        CalibrationMetricSettings(output_name="y", metric_name="MetricObj"),
        ["a", "b"],
    )
    discipline.default_input_data = {"a": array([0.5]), "b": array([0.5])}
    discipline.add_metric([
        CalibrationMetricSettings(output_name="y", metric_name="MetricCstr"),
        CalibrationMetricSettings(output_name="z", metric_name="MetricCstr"),
    ])
    return discipline


def test_init_objective(adapter):
    """Check the value of the objective name after initialization."""
    assert adapter.name == "Calibrator"
    assert adapter.objective_name == "MetricObj[y]"


def test_init_metrics(adapter):
    """Check the value of the metrics after initialization."""
    names_to_metrics = adapter._Calibrator__names_to_metrics
    assert str(names_to_metrics["MetricObj[y]"]) == "MetricObj[y]"
    assert str(names_to_metrics[CSTR_NAME]) == CSTR_NAME


def test_init_data(adapter):
    """Check that there is no reference data after initialization."""
    assert adapter.reference_data == {}


def test_init_grammars(adapter):
    """Check the value of the input and output grammars after initialization."""
    assert sorted(adapter.io.input_grammar.names) == ["a", "b"]
    assert sorted(adapter.io.output_grammar.names) == [
        "0.5*MetricCstr[y]+0.5*MetricCstr[z]",
        "MetricObj[y]",
    ]


def test_maximize(adapter):
    """Check the property 'maximize_objective_metric' after initialization."""
    assert adapter.maximize_objective_metric is True


def test_set_reference_data(adapter, reference_data):
    """Check that the reference data are correctly passed."""
    adapter.set_reference_data(reference_data)
    algorithm_settings = adapter.scenario._algorithm_settings
    assert algorithm_settings.target_class_name == "CustomDOE"
    assert algorithm_settings.samples.shape == (2, 1)
    for metric in adapter._Calibrator__metrics:
        assert len(metric._reference_data) == 2

    assert_equal(adapter.reference_data, reference_data)


def test_execute_default(adapter, reference_data):
    """Check the execution of the Calibrator with default input data."""
    adapter.set_reference_data(reference_data)
    adapter.execute()
    assert adapter.io.output_data["MetricObj[y]"][0] == pytest.approx(0.25)
    assert adapter.io.output_data[CSTR_NAME][0] == pytest.approx(0.5)


def test_execute(adapter, reference_data):
    """Check the execution of the Calibrator with custom input data."""
    adapter.set_reference_data(reference_data)
    adapter.execute({"a": array([0.25])})
    assert adapter.io.output_data["MetricObj[y]"][0] == pytest.approx(0.125)
    assert adapter.io.output_data[CSTR_NAME][0] == pytest.approx(0.25)
    adapter.execute({"a": array([0.75])})
    assert adapter.io.output_data["MetricObj[y]"][0] == pytest.approx(0.375)
    assert adapter.io.output_data[CSTR_NAME][0] == pytest.approx(0.75)


def test_execute_without_reference_data(adapter, snapshot):
    """Check that executing the Calibrator without reference data raises an error."""
    with assert_exception(ValueError, snapshot):
        adapter.execute()


def test_execute_after_new_reference_data(adapter, reference_data):
    """Check that new reference data invalidate the cached metric values."""
    adapter.set_reference_data(reference_data)
    adapter.execute({"a": array([0.25])})
    adapter.set_reference_data({
        name: 2 * value for name, value in reference_data.items()
    })
    adapter.execute({"a": array([0.25])})
    assert adapter.io.output_data["MetricObj[y]"][0] == pytest.approx(0.25)


def test_execute_after_add_metric(adapter, reference_data):
    """Check that a metric added after an execution is computed at the next one."""
    adapter.set_reference_data(reference_data)
    adapter.execute()
    adapter.add_metric(CalibrationMetricSettings(output_name="z", metric_name="MSE"))
    adapter.execute()
    # At b=0.5, z=[0.25, 0.5] while the reference is [-1, -2].
    assert adapter.io.output_data["MSE[z]"][0] == pytest.approx(3.90625)


def test_execute_without_cache(adapter, reference_data):
    """Check that a calibrator without cache sets reference data and adds metrics."""
    adapter.set_cache(adapter.CacheType.NONE)
    adapter.set_reference_data(reference_data)
    adapter.add_metric(CalibrationMetricSettings(output_name="z", metric_name="MSE"))
    adapter.execute()
    assert adapter.io.output_data["MSE[z]"][0] == pytest.approx(3.90625)
