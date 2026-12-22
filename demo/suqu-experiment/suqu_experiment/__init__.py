"""suqu-experiment: describe transmon calibration experiments, compile them to
Suqu IR, run the Suqu engine, and post-process/plot the results.

Quick start::

    import suqu_experiment as sx

    device = sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)
    result = sx.Rabi(device, amplitudes=sx.linspace(0.05, 0.6, 25), duration=100.0).run()
    result.plot()

QCIS front end::

    cal = sx.build_qcis_calibration(device)
    result = sx.run_qcis("X Q01\nB Q01\nM Q01\n", calibration=cal)
    result.measurements["measurement_Q01_1"]

Generic ``suqu`` namespace and AshN path::

    import suqu_experiment as sx

    cal = sx.build_ashn_calibration({"Q01": device, "Q02": device})
    program = sx.AshnProgram().b("Q01", "Q02").barrier("Q01", "Q02").measure("Q01", "Q02")
    result = sx.suqu.run_program(
        program, target="ashn", calibration=cal
    )
    result.measurements["measurement_Q01_Q02_00"]
"""

from . import results, units
from .circuit import circuit_from_terms, compiler_hamiltonian
from .device import Device, Transmon, TwoLevel, eigen_decomposition
from .compiled_drive import CompiledDriveResult, build_drive_spec, run_compiled_drive
from . import suqu
from .ashn import AshnError, AshnFormatError, AshnProgram, build_ashn_calibration
from .suqu import (
    AUTO,
    ALLOWED_FORMAT_TARGETS,
    SUPPORTED_FORMATS,
    SUPPORTED_TARGETS,
    AbstractProgram,
    CompiledProgram,
    ProgramResult,
    SuquCompileError,
    UnsupportedSelection,
    allowed_targets,
    compile_program,
    run_program,
    validate_selection,
)
from .cz_calibration import (
    CzCalibrationPoint,
    CzCalibrationResult,
    build_cz_coupler_entry,
    circular_distance,
    extract_cz_metrics,
    measure_cz_pulse,
    select_cz_calibration_point,
    sweep_cz_calibration,
    verify_cz_calibration,
)
from .qcis import (
    QCIS_DEFERRED_OPCODES,
    QCIS_GATES,
    QcisCoupler,
    QcisError,
    QcisFormatError,
    QcisProgram,
    QcisResult,
    build_calibration as build_qcis_calibration,
    format_qcis,
    make_envelope,
    run_qcis,
)
from .experiment import Echo, Experiment, Rabi, Ramsey, Spectroscopy, T1
from .ir import Program, decode_complex
from .results import (
    fit_exponential,
    fit_gaussian_decay,
    fit_rabi_period,
    fit_ramsey_frequency,
    fit_sinusoid,
    fit_t2_envelope,
)
from . import plotting
from .plotting import (
    plot_heatmap,
    plot_populations,
    plot_rabi,
    plot_ramsey,
    plot_spectroscopy,
    plot_trace,
)
from .measure import (
    MeasurementError,
    expectation,
    expectation_z,
    populations,
    trace_populations,
)
from .pulse import SHAPES, Envelope, Sequence
from .readout import (
    RNG_CLASS,
    MeasurementRecord,
    ReadoutConsistency,
    ReadoutError,
    ReadoutModel,
    confused_probabilities,
    make_rng,
    measure,
    measure_record,
    post_measurement_density,
)
from .results import ExperimentResult, fit_sinusoid
from .run import (
    Engine,
    EngineNotFound,
    SuquEngineError,
    SuquError,
    SuquInvalidProgram,
    SuquResult,
)
from .units import (
    TWO_PI,
    Frequency,
    Time,
    UnitMismatch,
    angular_ghz_to_hz,
    check_consistent,
    check_seconds_used_by_mistake,
    ghz,
    hz,
    mhz,
    ns,
    ns_per_period,
    period_ns,
    require_2pi_ghz,
    require_ns,
    require_plausible_ns,
    s,
    to_2pi_ghz,
    to_ns,
    us,
)

__version__ = "0.1.0"

import numpy as _np

#: Convenience sweep helper so callers never need a bare numpy import for the
#: common case (``sx.linspace(0.05, 0.9, 25)``).
linspace = _np.linspace

__all__ = [
    "CompiledDriveResult",
    "Device",
    "eigen_decomposition",
    "build_drive_spec",
    "build_qcis_calibration",
    "build_ashn_calibration",
    "CzCalibrationPoint",
    "CzCalibrationResult",
    "build_cz_coupler_entry",
    "circular_distance",
    "extract_cz_metrics",
    "measure_cz_pulse",
    "select_cz_calibration_point",
    "sweep_cz_calibration",
    "verify_cz_calibration",
    "AshnError",
    "AshnFormatError",
    "AshnProgram",
    "AbstractProgram",
    "CompiledProgram",
    "ProgramResult",
    "SuquCompileError",
    "UnsupportedSelection",
    "AUTO",
    "ALLOWED_FORMAT_TARGETS",
    "SUPPORTED_FORMATS",
    "SUPPORTED_TARGETS",
    "allowed_targets",
    "compile_program",
    "run_program",
    "suqu",
    "validate_selection",
    "format_qcis",
    "make_envelope",
    "run_qcis",
    "QcisCoupler",
    "QcisError",
    "QcisFormatError",
    "QCIS_DEFERRED_OPCODES",
    "QCIS_GATES",
    "QcisProgram",
    "QcisResult",
    "circuit_from_terms",
    "compiler_hamiltonian",
    "Ramsey",
    "Spectroscopy",
    "T1",
    "MeasurementError",
    "expectation_z",
    "populations",
    "expectation",
    "trace_populations",
    "Engine",
    "fit_rabi_period",
    "fit_ramsey_frequency",
    "fit_sinusoid",
    "fit_t2_envelope",
    "plotting",
    "plot_populations",
    "plot_trace",
    "plot_rabi",
    "plot_ramsey",
    "plot_spectroscopy",
    "plot_heatmap",
    "EngineNotFound",
    "Envelope",
    "Echo",
    "Experiment",
    "ExperimentResult",
    "Frequency",
    "Program",
    "MeasurementRecord",
    "ReadoutConsistency",
    "ReadoutError",
    "ReadoutModel",
    "RNG_CLASS",
    "make_rng",
    "confused_probabilities",
    "measure",
    "measure_record",
    "post_measurement_density",
    "Rabi",
    "SHAPES",
    "Sequence",
    "SuquEngineError",
    "SuquError",
    "SuquInvalidProgram",
    "SuquResult",
    "TWO_PI",
    "Time",
    "Transmon",
    "TwoLevel",
    "UnitMismatch",
    "__version__",
    "angular_ghz_to_hz",
    "check_consistent",
    "check_seconds_used_by_mistake",
    "decode_complex",
    "ghz",
    "hz",
    "linspace",
    "mhz",
    "ns",
    "ns_per_period",
    "period_ns",
    "require_plausible_ns",
    "require_2pi_ghz",
    "require_ns",
    "run_compiled_drive",
    "results",
    "s",
    "to_2pi_ghz",
    "to_ns",
    "units",
    "us",
]
