#!/usr/bin/env python3
"""Export independent NumPy/SciPy fixtures for the QCIS v1 compiler.

Ground truth is computed directly from the physical transmon Hamiltonians
(workspace nlevel+8, explicit truncation, independent scipy.linalg.eigh)
and integrated with scipy.integrate.solve_ivp(DOP853).  No engine output is
used to generate or calibrate these fixtures.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import scipy.linalg
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance

ROOT = Path(__file__).resolve().parents[1]
CHARGE = 1.602176634e-19
HBAR = 1.054571817e-34


def cjson(z):
    z = complex(z)
    if abs(z.imag) <= 1e-15:
        return float(z.real)
    return {"re": float(z.real), "im": float(z.imag)}


def mat_json(matrix):
    return [[cjson(value) for value in row] for row in np.asarray(matrix, dtype=complex)]


def vec_json(vector):
    return [cjson(value) for value in np.asarray(vector, dtype=complex)]


def ej_phi(ej0, flux, ratio):
    ej0 = np.asarray(ej0, dtype=float)
    flux = np.asarray(flux, dtype=float)
    ratio = np.asarray(ratio, dtype=float)
    result = np.zeros_like(ej0)
    for i in range(ej0.shape[0]):
        for j in range(ej0.shape[1]):
            angle = math.pi * float(flux[i, j])
            cosine = abs(math.cos(angle))
            tangent = math.tan(angle)
            correction = 1.0 + ((ratio[i, j] - 1.0) * tangent / (ratio[i, j] + 1.0)) ** 2
            result[i, j] = ej0[i, j] * cosine * math.sqrt(correction)
    return result


def circuit_parameters(spec):
    """Independent circuit quantization for all-grounded structure [1,...]."""
    structure = list(spec["structure_index"])
    if any(item != 1 for item in structure):
        raise ValueError("independent fixture exporter supports grounded structure_index 1 only")
    count = len(structure)
    capacitance = np.asarray(spec["capacitance"], dtype=float)
    inductance = np.asarray(spec["inductance"], dtype=float)
    resistance = np.asarray(spec["resistance"], dtype=float)
    mc = -capacitance.copy()
    for mode in range(count):
        mc[mode, mode] = -mc[mode].sum()
    ml = -1.0 / inductance
    for mode in range(count):
        ml[mode, mode] = -ml[mode].sum()
    ec = CHARGE**2 * np.linalg.inv(mc) / (2.0 * HBAR * 1e9)
    el = (HBAR / CHARGE) ** 2 * ml / (4.0 * HBAR * 1e9)
    ej0_diag = 280e-9 * 1000.0 / np.diag(resistance) / (2.0 * CHARGE * 1e9)
    ej0 = np.diag(ej0_diag)
    # Matrix-valued flux and junction-ratio inputs project to the retained diagonal.
    flux_diag = np.diag(np.diag(np.asarray(spec["flux"], dtype=float)))
    ratio_diag = np.diag(np.diag(np.asarray(spec["junc_ratio"], dtype=float)))
    ej = ej_phi(ej0, flux_diag, ratio_diag)
    return ec, el, ej


def kron_factors(dims, factors):
    result = np.array([[1.0 + 0.0j]])
    for mode, dim in enumerate(dims):
        local = factors.get(mode)
        if local is None:
            local = np.eye(dim, dtype=complex)
        else:
            local = np.asarray(local, dtype=complex)
            if local.shape != (dim, dim):
                raise ValueError(f"local factor shape {local.shape} does not match dim {dim}")
        result = np.kron(result, local)
    return result


def ladder(n):
    a = np.zeros((n, n), dtype=complex)
    for index in range(1, n):
        a[index - 1, index] = math.sqrt(index)
    return a


def local_charge(n):
    a = ladder(n)
    return -0.5j * (a - a.conj().T)


def local_phase(n):
    a = ladder(n)
    return a + a.conj().T


def local_number(n):
    return np.diag(np.arange(n, dtype=float)).astype(complex)


def workspace_operators(nlevel):
    """Local workspace operators and truncated blocks for each mode."""
    operators = []
    for dim in nlevel:
        workspace_dim = dim + 8
        a = ladder(workspace_dim)
        phase = a + a.conj().T
        charge = -0.5j * (a - a.conj().T)
        number = local_number(workspace_dim)
        phase_powers = {1: phase.copy()}
        for power in (2, 4, 6, 8):
            phase_powers[power] = np.linalg.matrix_power(phase, power)
        operators.append(
            {
                "dim": dim,
                "workspace_dim": workspace_dim,
                "number_block": number[:dim, :dim].copy(),
                "charge_block": charge[:dim, :dim].copy(),
                "phase_blocks": {
                    power: phase_powers[power][:dim, :dim].copy()
                    for power in (1, 2, 4, 6, 8)
                },
            }
        )
    return operators


class TruncatedPhysicalModel:
    """Exact physical transmon Hamiltonian truncated to model.nlevel."""

    def __init__(self, spec, nlevel):
        self.spec = spec
        self.nlevel = [int(value) for value in nlevel]
        self.count = len(self.nlevel)
        self.dim = int(np.prod(self.nlevel))
        self.ec, self.el, self.ej0 = circuit_parameters(spec)
        self.operators = workspace_operators(self.nlevel)
        self.number_blocks = []
        self.charge_blocks = []
        self.phase_blocks = []
        for mode, local in enumerate(self.operators):
            self.number_blocks.append(local["number_block"])
            self.charge_blocks.append(local["charge_block"])
            self.phase_blocks.append(local["phase_blocks"])

    def embedded_number(self, mode):
        return kron_factors(self.nlevel, {mode: self.number_blocks[mode]})

    def embedded_charge(self, mode):
        return kron_factors(self.nlevel, {mode: self.charge_blocks[mode]})

    def embedded_phase(self, mode, power=1):
        return kron_factors(self.nlevel, {mode: self.phase_blocks[mode][power]})

    def embedded_pair_phase(self, left, right):
        return kron_factors(
            self.nlevel,
            {left: self.phase_blocks[left][1], right: self.phase_blocks[right][1]},
        )

    def embedded_pair_charge(self, left, right):
        return kron_factors(
            self.nlevel,
            {left: self.charge_blocks[left], right: self.charge_blocks[right]},
        )

    def hamiltonian(self, ej=None, charges=None):
        ej = self.ej0 if ej is None else np.asarray(ej, dtype=float)
        charges = np.zeros(self.count) if charges is None else np.asarray(charges, dtype=float)
        harmonic = np.zeros(self.count)
        ns_scale = np.zeros(self.count)
        phi_scale = np.zeros(self.count)
        for mode in range(self.count):
            ec = self.ec[mode, mode]
            el = self.el[mode, mode]
            ejj = ej[mode, mode]
            harmonic[mode] = math.sqrt(8.0 * ec * (el + ejj)) if (el + ejj) > 0 else 0.0
            ns_scale[mode] = ((el + ejj) / (2.0 * ec)) ** 0.25 if (el + ejj) > 0 else 0.0
            phi_scale[mode] = math.sqrt(4.0 * ec / harmonic[mode]) if harmonic[mode] > 0 else 0.0
        hamiltonian = np.zeros((self.dim, self.dim), dtype=complex)
        for mode in range(self.count):
            ec = self.ec[mode, mode]
            el = self.el[mode, mode]
            ejj = ej[mode, mode]
            phi = phi_scale[mode]
            hamiltonian += harmonic[mode] * self.embedded_number(mode)
            hamiltonian -= (ejj / 24.0) * (phi**4) * self.embedded_phase(mode, 4)
            hamiltonian += (ejj / 720.0) * (phi**6) * self.embedded_phase(mode, 6)
            hamiltonian -= (ejj / 40320.0) * (phi**8) * self.embedded_phase(mode, 8)
            _ = (ec, el)
        identity = np.eye(self.dim, dtype=complex)
        for mode in range(self.count):
            if charges[mode] != 0.0:
                hamiltonian += harmonic[mode] * charges[mode] * identity
                hamiltonian -= 2.0 * harmonic[mode] * charges[mode] * ns_scale[mode] * self.embedded_charge(mode)
                hamiltonian += harmonic[mode] * (charges[mode] * ns_scale[mode]) ** 2 * identity
        for left in range(self.count):
            for right in range(left + 1, self.count):
                pair_ec = 4.0 * (self.ec[left, right] + self.ec[right, left])
                if abs(pair_ec) > 0.0:
                    operator = (
                        ns_scale[left]
                        * ns_scale[right]
                        * self.embedded_pair_charge(left, right)
                    )
                    left_charge = self.embedded_charge(left)
                    right_charge = self.embedded_charge(right)
                    offset = (
                        -charges[left] * ns_scale[left] * right_charge
                        - charges[right] * ns_scale[right] * left_charge
                        + charges[left] * charges[right] * ns_scale[left] * ns_scale[right] * identity
                    )
                    hamiltonian += pair_ec * (operator + offset)
                if abs(self.el[left, right]) > 0.0:
                    hamiltonian += (
                        self.el[left, right]
                        * phi_scale[left]
                        * phi_scale[right]
                        * self.embedded_pair_phase(left, right)
                    )
                if abs(ej[left, right]) > 0.0:
                    delta = (
                        phi_scale[left] * self.embedded_phase(left, 1)
                        - phi_scale[right] * self.embedded_phase(right, 1)
                    )
                    d2 = delta @ delta
                    d4 = d2 @ d2
                    d6 = d4 @ d2
                    d8 = d4 @ d4
                    hamiltonian += ej[left, right] * (
                        0.5 * d2 - (1.0 / 24.0) * d4 + (1.0 / 720.0) * d6 - (1.0 / 40320.0) * d8
                    )
        return hamiltonian


def local_mode_basis(ec, el, ej, nlevel):
    workspace_dim = nlevel + 8
    a = ladder(workspace_dim)
    phase = a + a.conj().T
    number = local_number(workspace_dim)
    harmonic = math.sqrt(8.0 * ec * (el + ej))
    phi_scale = math.sqrt(4.0 * ec / harmonic)
    hamiltonian = harmonic * number
    hamiltonian = hamiltonian - (ej / 24.0) * (phi_scale**4) * np.linalg.matrix_power(phase, 4)
    hamiltonian = hamiltonian + (ej / 720.0) * (phi_scale**6) * np.linalg.matrix_power(phase, 6)
    hamiltonian = hamiltonian - (ej / 40320.0) * (phi_scale**8) * np.linalg.matrix_power(phase, 8)
    truncated = hamiltonian[:nlevel, :nlevel]
    eigenvalues, eigenvectors = scipy.linalg.eigh(truncated)
    return eigenvalues, eigenvectors


def envelope_dict(calibration, qubit_name, gate):
    qubit = next(item for item in calibration["qubits"] if item["name"] == qubit_name)
    if gate in ("X", "Y"):
        env = dict(qubit["pi"])
    elif gate in ("X2P", "X2M", "Y2P", "Y2M"):
        env = dict(qubit["pi_half"])
    else:
        raise ValueError(f"unknown gate {gate}")
    env.setdefault("shape", "cosine")
    env.setdefault("sigma", env["duration_ns"] / 4.0)
    env.setdefault("drag_coeff", 0.0)
    return env


GATE_PHASE = {"X": 0.0, "X2P": 0.0, "Y": 0.5 * math.pi, "Y2P": 0.5 * math.pi, "X2M": math.pi, "Y2M": -0.5 * math.pi}


def envelope_value(env, t):
    duration = float(env["duration_ns"])
    if t < 0.0 or t > duration:
        return 0.0
    peak = float(env["peak_amp"])
    shape = env["shape"]
    if shape == "cosine":
        base = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / duration))
    elif shape == "gaussian":
        sigma = float(env["sigma"])
        mu = duration / 2.0
        base = math.exp(-0.5 * ((t - mu) / sigma) ** 2)
    elif shape == "square":
        base = 1.0
    elif shape == "triangle":
        base = max(0.0, 1.0 - 2.0 * abs(t - duration / 2.0) / duration)
    else:
        raise ValueError(f"unknown envelope shape {shape}")
    return peak * base


def envelope_integral(env):
    duration = float(env["duration_ns"])
    shape = env["shape"]
    if shape == "cosine":
        return float(env["peak_amp"]) * 0.5 * duration
    if shape == "gaussian":
        sigma = float(env["sigma"])
        from math import erf, sqrt

        return (
            float(env["peak_amp"])
            * sigma
            * sqrt(2.0 * math.pi)
            * erf(duration / (2.0 * sqrt(2.0) * sigma))
        )
    if shape == "square":
        return float(env["peak_amp"]) * duration
    if shape == "triangle":
        return float(env["peak_amp"]) * 0.5 * duration
    raise ValueError(shape)


def parse_instructions(program_text):
    instructions = []
    for line_number, raw in enumerate(program_text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        opcode = tokens[0]
        if opcode in ("X", "Y", "X2P", "X2M", "Y2P", "Y2M"):
            instructions.append({"opcode": opcode, "qubit": tokens[1], "line": line_number})
        elif opcode == "I":
            instructions.append(
                {"opcode": "I", "qubit": tokens[1], "duration_ns": float(tokens[2]), "line": line_number}
            )
        elif opcode == "CZ":
            instructions.append({"opcode": "CZ", "coupler": tokens[1], "line": line_number})
        elif opcode == "B":
            instructions.append({"opcode": "B", "targets": tokens[1:], "line": line_number})
        elif opcode == "M":
            instructions.append({"opcode": "M", "qubits": tokens[1:], "line": line_number})
        else:
            raise ValueError(f"unsupported QCIS opcode {opcode}")
    return instructions


def schedule_program(program_text, calibration, virtual_z_ops=None):
    """Independent QCIS block scheduler for the supported subset."""
    instructions = parse_instructions(program_text)
    virtual_z_ops = list(virtual_z_ops or [])
    virtual_z = {
        item["name"]: 0.0 for item in calibration["qubits"]
    }
    # Instruction indices count every parsed instruction (including barrier),
    # matching Qcis.program.instructions.
    ops_by_index = {}
    for op in virtual_z_ops:
        ops_by_index.setdefault(int(op["at_instruction_index"]), []).append(op)
    blocks = []
    current = []
    measurement = None
    for index, instruction in enumerate(instructions):
        for op in ops_by_index.get(index, []):
            virtual_z[op["qubit"]] += float(op["radians"])
        if instruction["opcode"] == "B":
            blocks.append(current)
            current = []
            continue
        if instruction["opcode"] == "M":
            measurement = {"qubits": list(instruction["qubits"])}
            current.append({"kind": "Measure", "instruction": instruction, "duration_ns": 0.0})
            continue
        if instruction["opcode"] == "I":
            current.append(
                {
                    "kind": "Idle",
                    "qubit": instruction["qubit"],
                    "duration_ns": instruction["duration_ns"],
                    "instruction": instruction,
                }
            )
            continue
        if instruction["opcode"] == "CZ":
            coupler_name = instruction["coupler"]
            coupler = next(item for item in calibration["couplers"] if item["name"] == coupler_name)
            duration = float(coupler["flux"]["duration_ns"])
            current.append(
                {
                    "kind": "Flux",
                    "coupler": coupler_name,
                    "duration_ns": duration,
                    "instruction": instruction,
                }
            )
            continue
        qubit_name = instruction["qubit"]
        env = envelope_dict(calibration, qubit_name, instruction["opcode"])
        phase = GATE_PHASE[instruction["opcode"]] + virtual_z[qubit_name]
        current.append(
            {
                "kind": "Gate",
                "gate": instruction["opcode"],
                "qubit": qubit_name,
                "duration_ns": float(env["duration_ns"]),
                "envelope": env,
                "phase_rad": phase,
                "instruction": instruction,
            }
        )
    if current:
        blocks.append(current)
    for op in ops_by_index.get(len(instructions), []):
        virtual_z[op["qubit"]] += float(op["radians"])
    result_blocks = []
    offset = 0.0
    for events in blocks:
        duration = max((event["duration_ns"] for event in events), default=0.0)
        result_blocks.append(
            {
                "start_ns": offset,
                "duration_ns": duration,
                "events": events,
            }
        )
        offset += duration
    return {
        "blocks": result_blocks,
        "total_duration_ns": offset,
        "measurement": measurement,
        "instructions": instructions,
        "virtual_z": virtual_z,
    }


def integrate_linear(psi0, t0, t1, hamiltonian_function):
    if t1 <= t0:
        return psi0
    solution = solve_ivp(
        lambda t, y: -1j * (hamiltonian_function(t) @ y),
        (t0, t1),
        psi0.astype(complex),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    if not solution.success:
        raise RuntimeError(f"DOP853 failed: {solution.message}")
    return solution.y[:, -1]


def integrate_schedule(psi0, schedule, static_hamiltonian, block_hamiltonian):
    """Integrate blocks, splitting at every event endpoint inside a block."""
    psi = np.asarray(psi0, dtype=complex)
    for block in schedule["blocks"]:
        start = block["start_ns"]
        duration = block["duration_ns"]
        ends = sorted({event["duration_ns"] for event in block["events"] if event["duration_ns"] > 0.0})
        ends.append(duration)
        cursor = 0.0
        for end in ends:
            if end <= cursor + 1e-15:
                continue
            def h(t, block=block, cursor=cursor, end=end, start=start):
                local = t - start
                return block_hamiltonian(static_hamiltonian, block, local, t)
            psi = integrate_linear(psi, start + cursor, start + end, h)
            cursor = end
    return psi


def single_model_data(spec, nlevel):
    tm = TruncatedPhysicalModel(spec, nlevel)
    hamiltonian = tm.hamiltonian()
    eigenvalues, eigenvectors = scipy.linalg.eigh(hamiltonian)
    n = int(nlevel[0])
    charge = local_charge(n).astype(complex)
    charge_rot = eigenvectors.conj().T @ charge @ eigenvectors
    band_plus = np.zeros_like(charge_rot)
    for i in range(n - 1):
        band_plus[i, i + 1] = charge_rot[i, i + 1]
    band_minus = band_plus.conj().T
    quadrature_x = band_plus + band_minus
    quadrature_y = 1j * (band_minus - band_plus)
    return {
        "model": tm,
        "hamiltonian": hamiltonian,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "charge": charge,
        "quadrature_x": quadrature_x,
        "quadrature_y": quadrature_y,
        "nlevel": n,
    }


def single_result(spec, nlevel, calibration, program_text, frame, virtual_z_ops=None):
    data = single_model_data(spec, nlevel)
    n = data["nlevel"]
    tm = data["model"]
    qubit = calibration["qubits"][0]
    omega = 2.0 * math.pi * float(qubit["f01_ghz"])
    schedule = schedule_program(program_text, calibration, virtual_z_ops)
    if frame == "rotating":
        static = np.diag(data["eigenvalues"] - omega * np.arange(n, dtype=float)).astype(complex)
        psi = np.zeros(n, dtype=complex)
        psi[0] = 1.0
        for block in schedule["blocks"]:
            for event in block["events"]:
                if event["kind"] == "Gate" and event["qubit"] != qubit["name"]:
                    raise ValueError("single-mode fixture case targets unknown qubit")
            events = [event for event in block["events"] if event["kind"] == "Gate"]
            if len(events) > 1:
                raise ValueError("multiple single-qubit gates in one block")
        def block_hamiltonian(static, block, local, global_t):
            h = static.copy()
            for event in block["events"]:
                if event["kind"] != "Gate":
                    continue
                if local > event["duration_ns"] + 1e-12:
                    continue
                env = event["envelope"]
                peak = envelope_value(env, local)
                phase = event["phase_rad"]
                x = 0.5 * peak * math.cos(phase)
                y = -0.5 * peak * math.sin(phase)
                h = h + x * data["quadrature_x"] + y * data["quadrature_y"]
            return h
        psi = integrate_schedule(psi, schedule, static, block_hamiltonian)
        probabilities = {"0": float(abs(psi[0]) ** 2), "1": float(abs(psi[1]) ** 2)}
        return {
            "schedule": schedule,
            "psi": psi,
            "measurements": {
                f"measurement_{qubit['name']}_0": probabilities["0"],
                f"measurement_{qubit['name']}_1": probabilities["1"],
            },
            "populations": [float(abs(value) ** 2) for value in psi],
            "data": data,
        }
    # lab frame: engine omits initial_state so starts in lowest eigenvector.
    psi = data["eigenvectors"][:, 0].astype(complex)
    static = data["hamiltonian"].astype(complex)
    def block_hamiltonian(static, block, local, global_t):
        h = static.copy()
        for event in block["events"]:
            if event["kind"] != "Gate":
                continue
            if local > event["duration_ns"] + 1e-12:
                continue
            env = event["envelope"]
            peak = envelope_value(env, local)
            theta = omega * global_t + event["phase_rad"]
            h = h + peak * math.cos(theta) * data["charge"]
        return h
    psi = integrate_schedule(psi, schedule, static, block_hamiltonian)
    probabilities = {"0": float(abs(psi[0]) ** 2), "1": float(abs(psi[1]) ** 2)}
    return {
        "schedule": schedule,
        "psi": psi,
        "measurements": {
            f"measurement_{qubit['name']}_0": probabilities["0"],
            f"measurement_{qubit['name']}_1": probabilities["1"],
        },
        "populations": [float(abs(value) ** 2) for value in psi],
        "data": data,
    }


SINGLE_SPEC = {
    "structure_index": [1],
    "capacitance": [[80e-15]],
    "inductance": [[1e20]],
    "resistance": [[10000.0]],
    "flux": [[0.125]],
    "trunc_ener_level": [6],
    "junc_ratio": [[1.2]],
}

COUPLED_SPEC = {
    "structure_index": [1, 1],
    "capacitance": [[85e-15, -2e-17], [-2e-17, 95e-15]],
    "inductance": [[1e20, 1e20], [1e20, 1e20]],
    "resistance": [[10000.0, 10500.0], [10500.0, 11000.0]],
    "flux": [[0.125, 0.0], [0.0, -0.08]],
    "trunc_ener_level": [3, 3],
    "junc_ratio": [[1.2, 1.0], [1.0, 1.1]],
}


def build_single_calibration(spec, nlevel):
    data = single_model_data(spec, nlevel)
    energies = data["eigenvalues"]
    f01 = float((energies[1] - energies[0]) / (2.0 * math.pi))
    anharmonicity = float(((energies[2] - energies[1]) - (energies[1] - energies[0])) / (2.0 * math.pi))
    coupling = abs(data["quadrature_x"][0, 1])
    pi_env = {
        "shape": "cosine",
        "duration_ns": 20.0,
        "peak_amp": float(math.pi / (coupling * 10.0)),
        "sigma": 5.0,
        "drag_coeff": 0.0,
    }
    half_sigma = 3.0
    half_duration = 12.0
    from math import erf, sqrt

    half_integral = half_sigma * sqrt(2.0 * math.pi) * erf(half_duration / (2.0 * sqrt(2.0) * half_sigma))
    pi_half_env = {
        "shape": "gaussian",
        "duration_ns": half_duration,
        "peak_amp": float((0.5 * math.pi) / (coupling * half_integral)),
        "sigma": half_sigma,
        "drag_coeff": 0.0,
    }
    calibration = {
        "frame": "rotating",
        "qubits": [
            {
                "name": "Q01",
                "mode": 0,
                "f01_ghz": f01,
                "anharmonicity_ghz": anharmonicity,
                "pi": pi_env,
                "pi_half": pi_half_env,
            }
        ],
        "couplers": [],
    }
    metrics = {
        "eigenvalues_2pi_ghz": [float(value) for value in energies],
        "f01_ghz": f01,
        "anharmonicity_ghz": anharmonicity,
        "quadrature_coupling": float(coupling),
    }
    return calibration, metrics


def build_coupled_calibration(spec, nlevel):
    tm = TruncatedPhysicalModel(spec, nlevel)
    f01_values = []
    anharm_values = []
    for mode in range(len(nlevel)):
        energies, _ = local_mode_basis(
            tm.ec[mode, mode], tm.el[mode, mode], tm.ej0[mode, mode], nlevel[mode]
        )
        f01_values.append(float((energies[1] - energies[0]) / (2.0 * math.pi)))
        anharm_values.append(
            float(((energies[2] - energies[1]) - (energies[1] - energies[0])) / (2.0 * math.pi))
        )
    # Use a modest pi pulse amplitude calibrated against the local charge coupling.
    energies0, vectors0 = local_mode_basis(tm.ec[0, 0], tm.el[0, 0], tm.ej0[0, 0], nlevel[0])
    del energies0
    charge0 = local_charge(nlevel[0])
    charge_rot0 = vectors0.conj().T @ charge0 @ vectors0
    coupling0 = abs(charge_rot0[0, 1])
    energies1, vectors1 = local_mode_basis(tm.ec[1, 1], tm.el[1, 1], tm.ej0[1, 1], nlevel[1])
    del energies1
    charge_rot1 = vectors1.conj().T @ local_charge(nlevel[1]) @ vectors1
    coupling1 = abs(charge_rot1[0, 1])
    pi_env = {
        "shape": "cosine",
        "duration_ns": 20.0,
        "peak_amp": float(math.pi / (coupling0 * 10.0)),
        "sigma": 5.0,
        "drag_coeff": 0.0,
    }
    half_sigma = 3.0
    half_duration = 12.0
    from math import erf, sqrt

    half_integral = half_sigma * sqrt(2.0 * math.pi) * erf(half_duration / (2.0 * sqrt(2.0) * half_sigma))
    pi_half_env = {
        "shape": "gaussian",
        "duration_ns": half_duration,
        "peak_amp": float((0.5 * math.pi) / (coupling0 * half_integral)),
        "sigma": half_sigma,
        "drag_coeff": 0.0,
    }
    pi_half_env_q02 = {
        "shape": "gaussian",
        "duration_ns": half_duration,
        "peak_amp": float((0.5 * math.pi) / (coupling1 * half_integral)),
        "sigma": half_sigma,
        "drag_coeff": 0.0,
    }
    flux_env = {
        "shape": "cosine",
        "duration_ns": 20.0,
        "peak_amp": 0.05,
        "sigma": 5.0,
        "drag_coeff": 0.0,
    }
    calibration = {
        "frame": "rotating",
        "qubits": [
            {
                "name": "Q01",
                "mode": 0,
                "f01_ghz": f01_values[0],
                "anharmonicity_ghz": anharm_values[0],
                "pi": pi_env,
                "pi_half": pi_half_env,
            },
            {
                "name": "Q02",
                "mode": 1,
                "f01_ghz": f01_values[1],
                "anharmonicity_ghz": anharm_values[1],
                "pi": pi_env,
                "pi_half": pi_half_env_q02,
            },
        ],
        "couplers": [
            {
                "name": "G0102",
                "qubits": ["Q01", "Q02"],
                "target_mode": 0,
                "flux": flux_env,
            }
        ],
    }
    metrics = {
        "f01_ghz": f01_values,
        "anharmonicity_ghz": anharm_values,
    }
    return calibration, metrics


class MultiPhysics:
    """Independent coupled multi-mode physical model for QCIS compilation."""

    def __init__(self, spec, nlevel, calibration):
        self.spec = spec
        self.nlevel = [int(value) for value in nlevel]
        self.calibration = calibration
        self.tm = TruncatedPhysicalModel(spec, self.nlevel)
        self.H_bare = self.tm.hamiltonian().astype(complex)
        self.H_bare = 0.5 * (self.H_bare + self.H_bare.conj().T)
        local_vectors = []
        self.local_eigenvalues = []
        for mode in range(len(self.nlevel)):
            energies, vectors = local_mode_basis(
                self.tm.ec[mode, mode],
                self.tm.el[mode, mode],
                self.tm.ej0[mode, mode],
                self.nlevel[mode],
            )
            self.local_eigenvalues.append(energies)
            local_vectors.append(vectors)
        self.V = np.array([[1.0 + 0.0j]])
        for vectors in local_vectors:
            self.V = np.kron(self.V, vectors.astype(complex))
        self.Vdag = self.V.conj().T
        h_rot = self.Vdag @ self.H_bare @ self.V
        for qubit in calibration["qubits"]:
            mode = int(qubit["mode"])
            omega = 2.0 * math.pi * float(qubit["f01_ghz"])
            # P85/P94/P95 convention: the rotating-frame shift is the diagonal
            # local dressed-level number operator in the local eigenbasis.
            number = self.tm.embedded_number(mode)
            h_rot = h_rot - omega * number
        self.H_rot_static = 0.5 * (h_rot + h_rot.conj().T)
        self.H_lab_static = self.H_bare
        self.drive_ops = {}
        for qubit in calibration["qubits"]:
            mode = int(qubit["mode"])
            n = self.nlevel[mode]
            a = ladder(n)
            charge = -0.5j * a + 0.5j * a.conj().T
            phase = a + a.conj().T
            drive_x_bare = kron_factors(self.nlevel, {mode: charge})
            drive_y_bare = kron_factors(self.nlevel, {mode: -0.5 * phase})
            self.drive_ops[qubit["name"]] = {
                "lab": drive_x_bare,
                "rotating_x": self.Vdag @ drive_x_bare @ self.V,
                "rotating_y": self.Vdag @ drive_y_bare @ self.V,
                "omega": 2.0 * math.pi * float(qubit["f01_ghz"]),
                "mode": mode,
            }
        self.flux_ops = {}
        for coupler in calibration["couplers"]:
            target_mode = int(coupler["target_mode"])
            ec = self.tm.ec[target_mode, target_mode]
            el = self.tm.el[target_mode, target_mode]
            ej = self.tm.ej0[target_mode, target_mode]
            harmonic = math.sqrt(8.0 * ec * (el + ej))
            phi_scale = math.sqrt(4.0 * ec / harmonic)
            local = self.tm.operators[target_mode]
            # Full linear Ej dependence of the truncated Hamiltonian: the
            # harmonic coefficient, phi_scale scaling, and pair-scaling terms
            # as well as the explicit Ej polynomial coefficients.
            denom = el + ej
            number = (harmonic / (2.0 * denom)) * self.tm.embedded_number(target_mode)
            truncated = number.astype(complex)
            coefficients = (
                (4, (-1.0 / 24.0) * (1.0 - ej / denom)),
                (6, 1.0 / 720.0 - ej / (480.0 * denom)),
                (8, -1.0 / 40320.0 + ej / (20160.0 * denom)),
            )
            for power, coefficient in coefficients:
                local_block = (phi_scale**power) * local["phase_blocks"][power]
                truncated += coefficient * kron_factors(
                    self.nlevel, {target_mode: local_block}
                )
            ns_target = (denom / (2.0 * ec)) ** 0.25
            for other in range(len(self.nlevel)):
                if other == target_mode:
                    continue
                pair_ec = self.tm.ec[target_mode, other] + self.tm.ec[other, target_mode]
                if pair_ec != 0.0:
                    ns_other = (
                        (self.tm.el[other, other] + self.tm.ej0[other, other])
                        / (2.0 * self.tm.ec[other, other])
                    ) ** 0.25
                    charge_pair = kron_factors(
                        self.nlevel,
                        {
                            target_mode: local["charge_block"],
                            other: self.tm.operators[other]["charge_block"],
                        },
                    )
                    truncated += (pair_ec * ns_target * ns_other / denom) * charge_pair
                pair_el = self.tm.el[target_mode, other]
                if pair_el != 0.0:
                    phi_other = math.sqrt(
                        4.0
                        * self.tm.ec[other, other]
                        / math.sqrt(
                            8.0
                            * self.tm.ec[other, other]
                            * (self.tm.el[other, other] + self.tm.ej0[other, other])
                        )
                    )
                    phase_pair = kron_factors(
                        self.nlevel,
                        {
                            target_mode: local["phase_blocks"][1],
                            other: self.tm.operators[other]["phase_blocks"][1],
                        },
                    )
                    truncated += (
                        pair_el * phi_other * phi_scale * (-1.0 / (4.0 * denom))
                    ) * phase_pair
            self.flux_ops[coupler["name"]] = {
                "lab": truncated,
                "rotating": self.Vdag @ truncated @ self.V,
            }

    def initial_state(self, frame):
        if frame == "rotating":
            e0 = np.zeros(self.tm.dim, dtype=complex)
            e0[0] = 1.0
            return self.Vdag @ e0
        _, vectors = scipy.linalg.eigh(self.H_bare)
        return vectors[:, 0].astype(complex)

    def measurement_probabilities(self, psi, measured_qubits, frame):
        if frame == "rotating":
            fock = self.V @ psi
        else:
            fock = psi
        amplitudes = fock.reshape(tuple(self.nlevel))
        measured_modes = []
        for name in measured_qubits:
            qubit = next(item for item in self.calibration["qubits"] if item["name"] == name)
            measured_modes.append(int(qubit["mode"]))
        if len(set(measured_modes)) != len(measured_modes):
            raise ValueError("duplicate measured mode")
        results = {}
        bitstrings = [""]
        for _ in measured_modes:
            bitstrings = [prefix + bit for prefix in bitstrings for bit in ("0", "1")]
        for bits in bitstrings:
            selected = []
            for mode in range(len(self.nlevel)):
                if mode in measured_modes:
                    position = measured_modes.index(mode)
                    selected.append(int(bits[position]))
                else:
                    selected.append(slice(None))
            sub = amplitudes[tuple(selected)]
            probability = float(np.sum(np.abs(sub) ** 2))
            if len(measured_qubits) == 1:
                label = f"measurement_{measured_qubits[0]}_{bits}"
            else:
                label = "measurement_" + "_".join(measured_qubits) + "_" + bits
            results[label] = probability
        return results


def coupled_result(spec, nlevel, calibration, program_text, frame, virtual_z_ops=None):
    physics = MultiPhysics(spec, nlevel, calibration)
    schedule = schedule_program(program_text, calibration, virtual_z_ops)
    static = physics.H_rot_static if frame == "rotating" else physics.H_lab_static
    psi = physics.initial_state(frame)

    def block_hamiltonian(static, block, local, global_t):
        h = static.copy()
        for event in block["events"]:
            if local > event["duration_ns"] + 1e-12:
                continue
            kind = event["kind"]
            if kind == "Gate":
                qubit = event["qubit"]
                ops = physics.drive_ops[qubit]
                env = event["envelope"]
                peak = envelope_value(env, local)
                phase = event["phase_rad"]
                if frame == "rotating":
                    x = 0.5 * peak * math.cos(phase)
                    y = -0.5 * peak * math.sin(phase)
                    h = h + x * ops["rotating_x"] + y * ops["rotating_y"]
                else:
                    theta = ops["omega"] * global_t + phase
                    h = h + peak * math.cos(theta) * ops["lab"]
            elif kind == "Flux":
                coupler_name = event["coupler"]
                coupler = next(item for item in calibration["couplers"] if item["name"] == coupler_name)
                env = dict(coupler["flux"])
                env.setdefault("shape", "cosine")
                env.setdefault("sigma", env["duration_ns"] / 4.0)
                env.setdefault("drag_coeff", 0.0)
                peak = envelope_value(env, local)
                op = physics.flux_ops[coupler_name]
                matrix = op["rotating"] if frame == "rotating" else op["lab"]
                h = h + (2.0 * math.pi * peak) * matrix
        return h

    psi = integrate_schedule(psi, schedule, static, block_hamiltonian)
    measurement = schedule["measurement"]
    measured = measurement["qubits"] if measurement else []
    measurements = {}
    if measured:
        measurements = physics.measurement_probabilities(psi, measured, frame)
    return {
        "schedule": schedule,
        "psi": psi,
        "measurements": measurements,
        "physics": physics,
    }


def build_cases(single_cal, coupled_cal):
    cases = []
    gate_programs = {
        "x": "X Q01\nB Q01\nM Q01\n",
        "y": "Y Q01\nB Q01\nM Q01\n",
        "x2p": "X2P Q01\nB Q01\nM Q01\n",
        "x2m": "X2M Q01\nB Q01\nM Q01\n",
        "y2p": "Y2P Q01\nB Q01\nM Q01\n",
        "y2m": "Y2M Q01\nB Q01\nM Q01\n",
    }
    for gate_name, program in gate_programs.items():
        result = single_result(SINGLE_SPEC, SINGLE_SPEC["trunc_ener_level"], single_cal, program, "rotating")
        cases.append(
            {
                "name": f"single_{gate_name}_rotating",
                "description": f"Calibrated {gate_name.upper()} gate in the rotating frame; independent DOP853 truth on the physical transmon model.",
                "model": "single",
                "frame": "rotating",
                "program": program,
                "expected": {
                    "measurements": result["measurements"],
                    "populations": result["populations"],
                    "total_duration_ns": result["schedule"]["total_duration_ns"],
                },
                "tolerance": {"absolute": 2e-3, "relative": 2e-3},
            }
        )
    # Phase-sensitive sequence exercising relative phases and all gate families.
    sequence_program = (
        "X2P Q01\nB Q01\nY2P Q01\nB Q01\nX2M Q01\nB Q01\nY2M Q01\nB Q01\nX Q01\nB Q01\nM Q01\n"
    )
    result = single_result(
        SINGLE_SPEC, SINGLE_SPEC["trunc_ener_level"], single_cal, sequence_program, "rotating"
    )
    cases.append(
        {
            "name": "single_phase_sequence_rotating",
            "description": "Sequence X2P, Y2P, X2M, Y2M, X testing calibrated drive phases and block barriers.",
            "model": "single",
            "frame": "rotating",
            "program": sequence_program,
            "expected": {
                "measurements": result["measurements"],
                "populations": result["populations"],
                "total_duration_ns": result["schedule"]["total_duration_ns"],
            },
            "tolerance": {"absolute": 4e-3, "relative": 4e-3},
        }
    )
    # Lab-frame cases: continuous analytic carrier vs engine sampled lowering.
    for gate_name, program in (("x", gate_programs["x"]), ("phase_sequence", sequence_program)):
        result = single_result(
            SINGLE_SPEC, SINGLE_SPEC["trunc_ener_level"], single_cal, program, "lab"
        )
        cases.append(
            {
                "name": f"single_{gate_name}_lab",
                "description": "Single-qubit gate lowering in the lab frame with calibrated carrier and envelope.",
                "model": "single",
                "frame": "lab",
                "program": program,
                "expected": {
                    "measurements": result["measurements"],
                    "populations": result["populations"],
                    "total_duration_ns": result["schedule"]["total_duration_ns"],
                },
                "tolerance": {"absolute": 3e-2, "relative": 3e-2},
            }
        )
    # Barrier/idle timing and idle equivalence.
    idle_a = "I Q01 15\nB Q01\nX Q01\nB Q01\nM Q01\n"
    idle_b = "I Q01 5\nB Q01\nI Q01 10\nB Q01\nX Q01\nB Q01\nM Q01\n"
    for name, program in (("idle_single", idle_a), ("idle_split_equivalent", idle_b)):
        result = single_result(
            SINGLE_SPEC, SINGLE_SPEC["trunc_ener_level"], single_cal, program, "rotating"
        )
        cases.append(
            {
                "name": f"single_{name}_rotating",
                "description": "Explicit I idle block before a gate; split idle blocks are equivalent.",
                "model": "single",
                "frame": "rotating",
                "program": program,
                "expected": {
                    "measurements": result["measurements"],
                    "populations": result["populations"],
                    "total_duration_ns": result["schedule"]["total_duration_ns"],
                },
                "tolerance": {"absolute": 2e-3, "relative": 2e-3},
                "equivalence_group": "single_idle_15ns",
            }
        )
    barrier_program = "X Q01\nB Q01\nX2P Q01\nB Q01\nM Q01\n"
    result = single_result(
        SINGLE_SPEC, SINGLE_SPEC["trunc_ener_level"], single_cal, barrier_program, "rotating"
    )
    cases.append(
        {
            "name": "single_barrier_zero_duration",
            "description": "Barrier B closes blocks without adding physical time; total duration is the sum of calibrated gate envelopes.",
            "model": "single",
            "frame": "rotating",
            "program": barrier_program,
            "expected": {
                "measurements": result["measurements"],
                "populations": result["populations"],
                "total_duration_ns": result["schedule"]["total_duration_ns"],
            },
            "tolerance": {"absolute": 2e-3, "relative": 2e-3},
        }
    )
    # Coupled multi-mode: CZ flux pulse against independent lab-frame integrator.
    cz_program = (
        "X2P Q01\nB Q01\nCZ G0102\nB Q01 Q02\nX2P Q01\nB Q01\nM Q01 Q02\n"
    )
    for frame in ("lab", "rotating"):
        result = coupled_result(
            COUPLED_SPEC, COUPLED_SPEC["trunc_ener_level"], coupled_cal, cz_program, frame
        )
        cases.append(
            {
                "name": f"coupled_cz_{frame}",
                "description": "Calibrated CZ flux pulse on the coupler target mode between two X2P pulses, converting the flux-induced relative phase into joint terminal probabilities.",
                "model": "coupled",
                "frame": frame,
                "program": cz_program,
                "expected": {
                    "measurements": result["measurements"],
                    "populations": [float(abs(value) ** 2) for value in result["psi"]],
                    "total_duration_ns": result["schedule"]["total_duration_ns"],
                },
                "tolerance": {"absolute": 1e-2, "relative": 1e-2},
            }
        )
    parallel_program = "X Q01\nB Q01\nY Q02\nB Q01 Q02\nM Q01 Q02\n"
    result = coupled_result(
        COUPLED_SPEC, COUPLED_SPEC["trunc_ener_level"], coupled_cal, parallel_program, "rotating"
    )
    cases.append(
        {
            "name": "coupled_parallel_gates_rotating",
            "description": "Two independent qubit gates in one parallel block; terminal joint measurement.",
            "model": "coupled",
            "frame": "rotating",
            "program": parallel_program,
            "expected": {
                "measurements": result["measurements"],
                "populations": [float(abs(value) ** 2) for value in result["psi"]],
                "total_duration_ns": result["schedule"]["total_duration_ns"],
            },
            "tolerance": {"absolute": 4e-3, "relative": 4e-3},
        }
    )
    single_outcome_program = "X Q01\nB Q01\nM Q02\n"
    result = coupled_result(
        COUPLED_SPEC, COUPLED_SPEC["trunc_ener_level"], coupled_cal, single_outcome_program, "rotating"
    )
    cases.append(
        {
            "name": "coupled_unmeasured_mode_projector",
            "description": "Terminal M on only Q02; Q01 is traced out with identity projector.",
            "model": "coupled",
            "frame": "rotating",
            "program": single_outcome_program,
            "expected": {
                "measurements": result["measurements"],
                "populations": [float(abs(value) ** 2) for value in result["psi"]],
                "total_duration_ns": result["schedule"]["total_duration_ns"],
            },
            "tolerance": {"absolute": 4e-3, "relative": 4e-3},
        }
    )
    return cases


def build_timing(single_cal, coupled_cal):
    programs = {
        "barrier_zero": "X Q01\nB Q01\nX2P Q01\nB Q01\nM Q01\n",
        "idle_block": "I Q01 15\nB Q01\nX Q01\nB Q01\nM Q01\n",
        "idle_split": "I Q01 5\nB Q01\nI Q01 10\nB Q01\nX Q01\nB Q01\nM Q01\n",
        "virtual_z": "X Q01\nB Q01\nY Q01\nB Q01\nM Q01\n",
    }
    timing = {}
    for name, program in programs.items():
        virtual_ops = (
            [{"at_instruction_index": 2, "qubit": "Q01", "radians": 0.7}]
            if name == "virtual_z"
            else None
        )
        schedule = schedule_program(program, single_cal, virtual_ops)
        timing[name] = {
            "program": program,
            "virtual_z_ops": virtual_ops or [],
            "total_duration_ns": schedule["total_duration_ns"],
            "block_durations_ns": [block["duration_ns"] for block in schedule["blocks"]],
            "block_starts_ns": [block["start_ns"] for block in schedule["blocks"]],
            "virtual_z": schedule["virtual_z"],
            "measurement_qubits": schedule["measurement"]["qubits"] if schedule["measurement"] else [],
        }
    # Virtual-Z drive phase expected in row space: Y pulse after +0.7 rad virtual Z.
    timing["virtual_z"]["expected_gate_phases"] = {
        "first": GATE_PHASE["X"],
        "second": GATE_PHASE["Y"] + 0.7,
    }
    return timing


def build_truncation(single_cal_reference):
    entries = []
    program = "X Q01\nB Q01\nM Q01\n"
    for nlevel in (6, 7, 8):
        cal = json.loads(json.dumps(single_cal_reference))
        result = single_result(SINGLE_SPEC, [nlevel], cal, program, "rotating")
        entries.append(
            {
                "nlevel": nlevel,
                "program": program,
                "frame": "rotating",
                "expected": {
                    "measurements": result["measurements"],
                    "populations": result["populations"],
                },
            }
        )
    return entries

def build_rejections():
    return [
        {
            "name": "cz_unknown_coupler",
            "model": "coupled",
            "program": "CZ G0102\nM Q01 Q02\n",
            "calibration_mutation": "drop_coupler",
            "error_contains": "G0102",
        },
        {
            "name": "multi_qubit_m_without_multi_model",
            "model": "single",
            "program": "M Q01 Q02\n",
            "error_contains": "line 1",
        },
        {
            "name": "unsupported_rz",
            "model": "single",
            "program": "RZ Q01\n",
            "error_contains": "RZ",
        },
        {
            "name": "overlap_same_block",
            "model": "single",
            "program": "X Q01\nY Q01\n",
            "error_contains": "overlap",
        },
        {
            "name": "instruction_after_measurement",
            "model": "single",
            "program": "M Q01\nX Q01\n",
            "error_contains": "line 2",
        },
        {
            "name": "duplicate_measurement",
            "model": "coupled",
            "program": "M Q01 Q01\n",
            "error_contains": "Q01",
        },
        {
            "name": "invalid_frame",
            "model": "single",
            "frame": "fourier",
            "program": "X Q01\n",
            "error_contains": "frame",
        },
        {
            "name": "cz_without_circuit_model",
            "model": "coupled",
            "omit_circuit": True,
            "program": "CZ G0102\nB Q01 Q02\nM Q01 Q02\n",
            "error_contains": "multi-qubit QCIS with CZ",
        },
    ]


def build_agreement(cases):
    by_name = {case["name"]: case for case in cases}
    pairs = [
        ("single_x_lab", "single_x_rotating", 2e-2),
        ("single_phase_sequence_lab", "single_phase_sequence_rotating", 3e-2),
        ("coupled_cz_lab", "coupled_cz_rotating", 3e-2),
    ]
    result = []
    for lab_name, rotating_name, tolerance in pairs:
        lab = by_name[lab_name]["expected"]["measurements"]
        rot = by_name[rotating_name]["expected"]["measurements"]
        difference = max(abs(lab[key] - rot[key]) for key in lab)
        if difference > tolerance:
            raise AssertionError(
                f"lab/rotating reference mismatch for {lab_name}/{rotating_name}: {difference} > {tolerance}"
            )
        result.append(
            {
                "lab_case": lab_name,
                "rotating_case": rotating_name,
                "tolerance_absolute": tolerance,
                "expected_max_abs_difference": difference,
                "description": "Independent lab-frame integrator and rotating-frame RWA reference agree at the expected RWA level.",
            }
        )
    return result


def calibration_to_schema(calibration):
    """Convert internal calibration list form into the CLI calibration schema."""
    qubits = {}
    for qubit in calibration["qubits"]:
        entry = {key: value for key, value in qubit.items() if key != "name"}
        qubits[qubit["name"]] = entry
    couplers = {}
    for coupler in calibration.get("couplers", []):
        entry = {key: value for key, value in coupler.items() if key != "name"}
        couplers[coupler["name"]] = entry
    schema = {
        "frame": calibration.get("frame", "rotating"),
        "qubits": qubits,
    }
    if couplers:
        schema["couplers"] = couplers
    return schema


def build_fixture():
    single_cal, single_metrics = build_single_calibration(SINGLE_SPEC, SINGLE_SPEC["trunc_ener_level"])
    coupled_cal, coupled_metrics = build_coupled_calibration(
        COUPLED_SPEC, COUPLED_SPEC["trunc_ener_level"]
    )
    cases = build_cases(single_cal, coupled_cal)
    return {
        "schema": "suqu.p96-qcis-v1-fixtures.v1",
        "provenance": trusted_provenance(
            "Independent NumPy/SciPy physical transmon Hamiltonian assembly and scipy.integrate.solve_ivp DOP853 integration for QCIS v1 programs.",
            extra={
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "python_version": platform.python_version(),
            },
        ),
        "tolerance": {
            "relative": 2e-2,
            "absolute": 2e-2,
            "rationale": "Engine uses sampled piecewise-linear envelopes and RK4; independent truth is continuous DOP853 integration on the physical model.",
        },
        "models": {
            "single": {
                "circuit": SINGLE_SPEC,
                "calibration": calibration_to_schema(single_cal),
                "metrics": single_metrics,
            },
            "coupled": {
                "circuit": COUPLED_SPEC,
                "calibration": calibration_to_schema(coupled_cal),
                "metrics": coupled_metrics,
            },
        },
        "cases": cases,
        "timing": build_timing(single_cal, coupled_cal),
        "truncation": build_truncation(single_cal),
        "lab_rotating_agreement": build_agreement(cases),
        "rejections": build_rejections(),
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False) + "\n"


def numerical_content(document):
    document = json.loads(json.dumps(document))
    provenance = document.get("provenance")
    if isinstance(provenance, dict):
        for key in ("numpy_version", "scipy_version", "python_version"):
            provenance.pop(key, None)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tests/fixtures/qcis_v1.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(
                f"Fixture differs from generated numerical content: {args.output}"
            )
        print(f"P96 QCIS fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent P96 QCIS fixtures: {args.output}")


if __name__ == "__main__":
    main()
