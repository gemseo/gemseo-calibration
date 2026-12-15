<!--
Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

<!--
Changelog titles are:
- Added: for new features.
- Changed: for changes in existing functionality.
- Deprecated: for soon-to-be removed features.
- Removed: for now removed features.
- Fixed: for any bug fixes.
- Security: in case of vulnerabilities.
-->

# Changelog

All notable changes of this project will be documented here.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.0.0)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- Support for Python 3.14.
- [CalibrationScenario.set_reference_data][gemseo_calibration.scenario.CalibrationScenario.set_reference_data]
  sets the reference data used for the calibration.
- [MultipleScatter_Settings][gemseo_calibration.post.multiple_scatter_settings.MultipleScatter_Settings]
  defines the settings of
  [MultipleScatter][gemseo_calibration.post.multiple_scatter.MultipleScatter].

### Changed

- Support for GEMSEO 7.
- [Calibrator][gemseo_calibration.calibrator.Calibrator]
  and [CalibrationScenario][gemseo_calibration.scenario.CalibrationScenario]
  take the MDO formulation settings as a settings model
  through the `formulation_settings` argument,
  instead of `formulation_settings_model` and `**formulation_settings`.
- [CalibrationScenario.execute][gemseo_calibration.scenario.CalibrationScenario.execute]
  takes the algorithm settings as a settings model
  and the reference data through the `reference_data` argument,
  e.g. `scenario.execute(NLOPT_COBYLA_Settings(max_iter=10), reference_data=data)`
  instead of `scenario.execute(algo_name="NLOPT_COBYLA", reference_data=data, max_iter=10)`.
  [CalibrationScenario.set_algorithm][gemseo.scenario.mdo.MDOScenario.set_algorithm]
  no longer takes the reference data.
- [CalibrationScenario.post_process][gemseo.scenario.mdo.MDOScenario.post_process]
  and [CalibrationPostFactory.execute][gemseo_calibration.post.factory.CalibrationPostFactory.execute]
  take the post-processing settings as a settings model,
  e.g. `scenario.post_process(DataVersusModel_Settings(output="y"))`
  instead of `scenario.post_process(post_name="DataVersusModel", output="y")`.
- [Calibrator][gemseo_calibration.calibrator.Calibrator]
  derives from
  [EvaluationScenarioAdapter][gemseo.scenario.adapter.evaluation.EvaluationScenarioAdapter]
  instead of `MDOScenarioAdapter`
  and samples the disciplines with an
  [EvaluationScenario][gemseo.scenario.evaluation.EvaluationScenario]
  instead of a `DOEScenario`.
- [BaseCalibrationMetric][gemseo_calibration.metrics.base_calibration_metric.BaseCalibrationMetric]
  derives from
  [ArrayFunction][gemseo.core.function.array_function.ArrayFunction]
  instead of `MDOFunction`,
  and its `f_type` argument is an
  [ArrayFunction.FunctionType][gemseo.core.function.array_function.ArrayFunction.FunctionType].
- `DataVersusModelSettings` is renamed
  [DataVersusModel_Settings][gemseo_calibration.post.data_versus_model.settings.DataVersusModel_Settings].
- The class attribute `Settings` of
  [DataVersusModel][gemseo_calibration.post.data_versus_model.post.DataVersusModel]
  is renamed `settings_class`.
- [MultipleScatter][gemseo_calibration.post.multiple_scatter.MultipleScatter]
  takes its settings as a
  [MultipleScatter_Settings][gemseo_calibration.post.multiple_scatter_settings.MultipleScatter_Settings],
  e.g. `MultipleScatter(dataset, MultipleScatter_Settings(x="x", y=["y1", "y2"]))`
  instead of `MultipleScatter(dataset, x="x", y=["y1", "y2"])`.

### Removed

- Support for Python 3.10.

### Fixed

- [Calibrator.set_reference_data][gemseo_calibration.calibrator.Calibrator.set_reference_data]
  clears the cache of the calibrator,
  so that executing it again with the same parameter values
  computes the calibration metrics from the new reference data.
- [MultipleScatter][gemseo_calibration.post.multiple_scatter.MultipleScatter]
  applies its settings `xmin`, `xmax`, `ymin`, `ymax`, `marker`, `linestyle`,
  `grid`, `font_size` and `legend_location`,
  which it ignored before.
- Executing a [Calibrator][gemseo_calibration.calibrator.Calibrator]
  or a [CalibrationScenario][gemseo_calibration.scenario.CalibrationScenario]
  without reference data raises a `ValueError` that says how to pass them.
- A metric added with
  [Calibrator.add_metric][gemseo_calibration.calibrator.Calibrator.add_metric]
  after
  [Calibrator.set_reference_data][gemseo_calibration.calibrator.Calibrator.set_reference_data]
  receives the reference data at the next execution,
  while it kept empty reference data before.

## Version 4.0.1 (October 2025)

### Added

- Support for Python 3.13.

### Removed

- Support for Python 3.9.

## Version 4.0.0 (August 2025)

### Added

- The [signal][gemseo_calibration.signal] package
  proposes new features to facilitate the calibration of a signal generator,
  such as an [ODEDiscipline][gemseo.discipline.ode].
- The package [problems.signal][gemseo_calibration.problems.signal]
  proposes problems to illustrate the features of the [signal][gemseo_calibration.signal] package.
- [Calibrator][gemseo_calibration.calibrator.Calibrator]
  has a `formulation_settings_model` argument and keyword arguments `**formulation_settings`
  (use either one or the other).
- [CalibrationScenario][gemseo_calibration.scenario.CalibrationScenario]
  has a `formulation_settings_model` argument and keyword arguments `**formulation_settings`
  (use either one or the other).

### Changed

- [DataVersusModel][gemseo_calibration.post.data_versus_model.post.DataVersusModel]
  displays data on a grid.
- [MultipleScatter][gemseo_calibration.post.multiple_scatter.MultipleScatter]
  displays data on a grid.
- API CHANGES:
    - `BaseCalibrationMetric.mesh` renamed to [CalibrationMetricSettings.mesh_name][gemseo_calibration.metrics.settings.CalibrationMetricSettings].
    - use the expression _calibration metric_ rather the _calibration measure_,
      to be consistent with [gemseo.util.metric][gemseo.util.metric].
    - rename `measures` package to [metrics][gemseo_calibration.metrics].
    - rename `gemseo_calibration.measure.CalibrationMeasure` to [gemseo_calibration.metrics.base_calibration_metric.BaseCalibrationMetric][gemseo_calibration.metrics.base_calibration_metric.BaseCalibrationMetric].
    - `gemseo_calibration.calibrator.CalibrationMeasure`:
        - rename it to [gemseo_calibration.metrics.settings.CalibrationMetricSettings][gemseo_calibration.metrics.settings.CalibrationMetricSettings].
        - [CalibrationMetricSettings][gemseo_calibration.metrics.settings.CalibrationMetricSettings] is a Pydantic model and so the arguments must be set as keyword arguments.
        - move it to [gemseo_calibration.metrics.settings][gemseo_calibration.metrics.settings].
        - rename its field `measure` to `metric`.
        - rename its field `mesh` to `mesh_name`.
        - rename its field `output` to `output_name`.
    - rename `IntegratedMeasure` to [BaseIntegratedMetric][gemseo_calibration.metrics.base_integrated_metric.BaseIntegratedMetric].
    - rename `MeanMeasure` to [BaseMeanMetric][gemseo_calibration.metrics.base_mean_metric.BaseMeanMetric].
    - [Calibrator][gemseo_calibration.calibrator.Calibrator]:
        - rename its `maximize_objective_measure` attribute to [maximize_objective_metric][gemseo_calibration.calibrator.Calibrator.maximize_objective_metric].
        - rename its `add_measure` method to [add_metric][gemseo_calibration.calibrator.Calibrator.add_metric].
        - rename its `formulation` argument to `formulation_name`
        - rename its `control_outputs` argument to `metric_settings_models`.
    - `CalibrationMeasureFactory`:
        - rename it to [CalibrationMetricFactory][gemseo_calibration.metrics.factory.CalibrationMetricFactory].
        - remove its `measures` property; use `class_names` instead.
        - rename its method `is_integrated_measure` to [is_integrated_metric][gemseo_calibration.metrics.factory.CalibrationMetricFactory.is_integrated_metric].
    - remove the `formulation` argument of [CalibrationScenario][gemseo_calibration.scenario.CalibrationScenario]; use `formulation_name` instead.
    - rename the `control_outputs` argument of [CalibrationScenario][gemseo_calibration.scenario.CalibrationScenario] to `metric_settings_models`.

## Version 3.0.0 (November 2024)

### Added

- Support GEMSEO v6.
- Support for Python 3.12.

## Version 2.0.2 (December 2023)

### Added

- Support for Python 3.11.

### Removed

- Support for Python 3.8.

## Version 2.0.1 (September 2023)

### Fixed

- Compatibility with recent versions of NumPy.

## Version 2.0.0 (June 2023)

- Support GEMSEO v5.

### Changed

- Data are `dict[str, ndarray]` objects a `{variable_name: variable_values}` instead of
  [Dataset][gemseo.dataset.Dataset].
- Use `""` as empty value of `str` and `str | Path` arguments, instead of `"None"`.
- [BaseCalibrationMetric][gemseo_calibration.metrics.base_calibration_metric.BaseCalibrationMetric]:
  the type of `f_type` is [FunctionType][gemseo.core.function.array_function.ArrayFunction.FunctionType].

## Version 1.0.0 (July 2022)

First release.
