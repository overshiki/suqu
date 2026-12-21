# Device models: circuit-QED transmon (and an ideal two-level system).
#
# The transmon Hamiltonian follows Suqu's Eigen-basis assembly (see
# ``suqu/lib/hamiltonian.ml``) so that numbers produced here agree with the
# compiler's ``--hamiltonian`` output:
#
#   harmonic = sqrt(8*Ec*(El+Ej)) * N
#   phi_scale = sqrt(4*Ec/harmonic)          scaled_phase = phi_scale * (a+a^dag)
#   ns_scale = ((El+Ej)/(2*Ec))**0.25        charge = -i(a-a^dag)/2
#   H = harmonic - (Ej/24) phi^4 + (Ej/720) phi^6 - (Ej/40320) phi^8
#
# and the operators are built in a ``nlevel+8`` workspace then truncated to
# ``nlevel`` (leading rectangular projection), matching pysuqu.
"""Device models (transmon, ideal two-level system)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .units import Frequency, TWO_PI, ghz

__all__ = ["Device", "TwoLevel", "Transmon", "TransmonError"]

DEFAULT_WORKSPACE_PADDING = 8


class TransmonError(ValueError):
    pass


def _annihilation(dimension: int) -> np.ndarray:
    """Bosonic annihilation operator truncated to ``dimension`` Fock levels."""
    return np.diag(np.sqrt(np.arange(1, dimension, dtype=float)), k=1).astype(complex)


def _charge(dimension: int) -> np.ndarray:
    """Normalized charge ``-i (a - a^dag)/2``."""
    a = _annihilation(dimension)
    return -0.5j * (a - a.conj().T)


def _phase(dimension: int) -> np.ndarray:
    """Normalized phase ``a + a^dag``."""
    a = _annihilation(dimension)
    return a + a.conj().T


def truncate(matrix: np.ndarray, nlevel: Sequence[int]) -> np.ndarray:
    """Leading rectangular projection of a tensor-product operator."""
    nlevel = list(nlevel)
    full = [level + DEFAULT_WORKSPACE_PADDING for level in nlevel]
    keep = [int(np.ravel_multi_index(idx, full)) for idx in np.ndindex(*nlevel)]
    return matrix[np.ix_(keep, keep)]


def eigen_decomposition(hamiltonian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition with a fixed eigenvector-phase convention.

    ``np.linalg.eigh`` returns eigenvectors whose signs (and, in a degenerate
    subspace, whose whole basis) are whatever the LAPACK backend happened to
    choose.  That is a pure gauge freedom -- populations cannot see it -- but
    anything comparing *states* can, so two independent decompositions of the
    same Hamiltonian can disagree about which way a drive rotates.

    Every caller must therefore go through this function.  The convention is:
    for each eigenvector, the component with the largest absolute value is
    rotated to be real and positive.  A degenerate subspace is still arbitrary
    within itself, which is why gauge-sensitive code should also avoid
    comparing states across a degeneracy -- but away from degeneracies the
    result is deterministic and reproducible to the last bit.
    """
    values, vectors = np.linalg.eigh(hamiltonian)
    pivot = np.argmax(np.abs(vectors), axis=0)
    chosen = vectors[pivot, np.arange(vectors.shape[1])]
    phases = np.where(np.abs(chosen) > 0.0, chosen / np.abs(chosen), 1.0 + 0.0j)
    return values, vectors / phases


class Device:
    """A device provides a Hamiltonian, a drive operator and collapse ops."""

    levels: int

    def hamiltonian_2pi_ghz(self) -> np.ndarray:  # pragma: no cover - interface
        """Static Hamiltonian in 2*pi*GHz (subclasses implement)."""
        raise NotImplementedError

    def drive_operator(self) -> np.ndarray:  # pragma: no cover - interface
        """Hermitian drive coupling operator multiplied by the sampled drive."""
        raise NotImplementedError

    def collapse_operators(self) -> list[np.ndarray]:
        """Lindblad operators in sqrt(rate) form; empty means closed system."""
        return []

    def eigenbasis(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(eigenvalues, eigenvectors)`` of the static Hamiltonian.

        The device is driven in this basis: a truncated transmon's Fock basis
        is not its energy basis, so experiments transform the drive operator
        with these eigenvectors before emitting IR.  The decomposition goes
        through :func:`eigen_decomposition`, so the eigenvector phases follow a
        fixed convention rather than whatever LAPACK chose.
        """
        return eigen_decomposition(self.hamiltonian_2pi_ghz())

    def drive_operator_eigenbasis(self) -> np.ndarray:
        """Drive operator transformed into the energy (eigen) basis."""
        _, vectors = self.eigenbasis()
        return vectors.conj().T @ self.drive_operator() @ vectors

    def quadrature_operator_eigenbasis(self) -> np.ndarray:
        """The drive's Hermitian partner: the same couplings, 90 degrees rotated.

        The transmon drive is ``i*S`` with ``S`` real and antisymmetric, i.e. a
        ``Y``-like axis.  Its conjugate partner is ``|S|`` -- symmetric, hence
        Hermitian, and with *identical* matrix elements.  The equal magnitudes
        matter: a pure phase rotation must not change the coupling strength, or
        a phi=pi/2 pulse would rotate at a different Rabi frequency.
        """
        drive = self.drive_operator_eigenbasis()
        return np.abs(-1j * drive).astype(complex)

    # -- derived quantities ------------------------------------------------
    def eigenvalues_2pi_ghz(self) -> np.ndarray:
        """Eigenvalues of the static Hamiltonian (ascending, 2*pi*GHz)."""
        return np.linalg.eigvalsh(self.hamiltonian_2pi_ghz())

    @property
    def f01(self) -> Frequency:
        """|0> -> |1> transition frequency (2*pi*GHz Hartree units)."""
        levels = self.eigenvalues_2pi_ghz()
        if len(levels) < 2:
            raise TransmonError("device needs at least two levels to define f01")
        return Frequency(float(levels[1] - levels[0]))

    @property
    def anharmonicity(self) -> Frequency:
        """|1> -> |2> detuning from |0> -> |1> (negative for a transmon)."""
        levels = self.eigenvalues_2pi_ghz()
        if len(levels) < 3:
            raise TransmonError("device needs at least three levels for anharmonicity")
        return Frequency(float((levels[2] - levels[1]) - (levels[1] - levels[0])))


@dataclass
class TwoLevel(Device):
    """An ideal two-level system, optionally with a bare frequency.

    ``t1_ns``/``t2_ns`` add the same Lindblad channels as :class:`Transmon`, so
    decoherence experiments can be validated against closed-form expressions on
    a qubit with no leakage.
    """

    frequency: Frequency = field(default_factory=lambda: ghz(5.0))
    t1_ns: float | None = None
    t2_ns: float | None = None
    levels: int = field(default=2, init=False)

    def hamiltonian_2pi_ghz(self) -> np.ndarray:
        """Diagonal 2-level Hamiltonian with ground energy 0."""
        return np.diag([0.0, self.frequency.value_2pi_ghz]).astype(complex)

    def drive_operator(self) -> np.ndarray:
        """X coupling between |0> and |1>."""
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

    def collapse_operators(self) -> list[np.ndarray]:
        """T1 lowering plus T2 dephasing channels (same normalization as Transmon)."""
        # Same conventions as Transmon: T1 is the |0>-|1> transition only, and
        # the dephasing generator needs g = 2/Tphi because the |0>-|1>
        # coherence decays at g (n1 - n0)^2 / 2 = g/2.
        import math

        ops: list[np.ndarray] = []
        if self.t1_ns is not None:
            if self.t1_ns <= 0.0:
                raise ValueError("t1_ns must be positive")
            lowering = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
            ops.append(math.sqrt(1.0 / self.t1_ns) * lowering)
        if self.t2_ns is not None:
            if self.t2_ns <= 0.0:
                raise ValueError("t2_ns must be positive")
            rate = (
                1.0 / self.t2_ns - 1.0 / (2.0 * self.t1_ns)
                if self.t1_ns is not None
                else 1.0 / self.t2_ns
            )
            rate = max(0.0, rate)
            if rate > 0.0:
                numbers = np.diag([0.0, 1.0]).astype(complex)
                ops.append(math.sqrt(2.0 * rate) * numbers)
        return ops


@dataclass
class Transmon(Device):
    """A grounded/floating transmon in the Eigen (Fock) basis.

    ``ec``, ``ej`` and ``el`` are angular frequencies in 2*pi*GHz; use
    ``units.ghz(value)`` to build them from ordinary GHz numbers.
    ``t1_ns`` / ``t2_ns`` add Lindblad collapse operators (rate per ns).
    ``ng`` is a charge offset in units of 2e.
    """

    ec: Frequency
    ej: Frequency
    el: Frequency | None = None
    levels: int = 3
    ng: float = 0.0
    t1_ns: float | None = None
    t2_ns: float | None = None
    #: Rate of the |2>->|1> channel relative to the |1>->|0> rate 1/t1_ns.
    #: A transmon's |2>->|1> matrix element is sqrt(2) times the |1>->|0> one,
    #: so the physically expected value is 2.0. Set to 0.0 to disable the
    #: channel (then a state in |2> never relaxes); this only matters for
    #: levels >= 3.
    f_decay_ratio: float = 2.0
    #: Reduced flux through the SQUID loop, in units of Phi0 (0 = sweet spot).
    flux: float = 0.0
    #: Junction asymmetry r = Ej1/Ej2; 1.0 means a symmetric SQUID.
    junc_ratio: float = 1.0

    def __post_init__(self) -> None:
        """Validate physical parameters before any matrix is built."""
        if self.levels < 2:
            raise TransmonError("a transmon needs at least two levels")
        if self.ec.value_2pi_ghz <= 0.0:
            raise TransmonError("Ec must be positive")
        if self.levels < 3 and self.ng != 0.0:
            raise TransmonError("charge offset needs at least three levels")
        if self.el is not None and self.el.value_2pi_ghz < 0.0:
            raise TransmonError("El must be non-negative")
        if not math.isfinite(self.flux):
            raise TransmonError("flux must be finite")
        if self.junc_ratio < 0.0:
            raise TransmonError("junc_ratio must be non-negative")
        if not math.isfinite(self.f_decay_ratio):
            raise TransmonError("f_decay_ratio must be finite")
        if self.f_decay_ratio <= 0.0:
            # gamma_21 = f_decay_ratio / T1; a non-positive value would mean the
            # second excited state never relaxes, which silently breaks reset.
            raise TransmonError("f_decay_ratio must be positive")

    # -- assembly ---------------------------------------------------------
    @property
    def ej_effective(self) -> Frequency:
        """Flux- and asymmetry-adjusted Josephson energy.

        Equivalent to the compiler's ``Ej(Phi, r)``:
        ``Ej0*|cos(pi*Phi)|*sqrt(1 + ((r-1)*tan(pi*Phi)/(r+1))**2)``.
        At a singular ratio ``(r = -1)`` the result is NaN, matching NumPy.
        """
        phi = math.pi * self.flux
        tan_phi = math.tan(phi)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (self.junc_ratio - 1.0) / (self.junc_ratio + 1.0)
            factor = math.sqrt(1.0 + (ratio * tan_phi) ** 2)
        return Frequency(self.ej.value_2pi_ghz * abs(math.cos(phi)) * factor)

    def _terms(self) -> tuple[float, float, float]:
        """Return (Ec, El, flux/asymmetry-adjusted Ej) in 2*pi*GHz."""
        ec = self.ec.value_2pi_ghz
        el = 0.0 if self.el is None else self.el.value_2pi_ghz
        ej = self.ej.value_2pi_ghz
        if self.flux != 0.0 or self.junc_ratio != 1.0:
            ej = self.ej_effective.value_2pi_ghz
        return ec, el, ej

    def hamiltonian_2pi_ghz(self) -> np.ndarray:
        """Transmon Hamiltonian truncated to ``levels`` (workspace levels+8)."""
        ec, el, ej = self._terms()
        dim = self.levels + DEFAULT_WORKSPACE_PADDING
        number = np.diag(np.arange(dim, dtype=float)).astype(complex)
        harmonic_coefficient = math.sqrt(max(0.0, 8.0 * ec * (el + ej)))
        phi_scale = math.sqrt(4.0 * ec / harmonic_coefficient)
        ns_scale = ((el + ej) / (2.0 * ec)) ** 0.25
        phase = phi_scale * _phase(dim)
        charge = _charge(dim) / ns_scale
        if self.ng != 0.0:
            charge = charge - (self.ng / ns_scale) * np.eye(dim, dtype=complex)

        ham = harmonic_coefficient * number
        ham = ham - (ej / 24.0) * phase @ phase @ phase @ phase
        ham = ham + (ej / 720.0) * np.linalg.matrix_power(phase, 6)
        ham = ham - (ej / 40320.0) * np.linalg.matrix_power(phase, 8)
        return truncate(ham, [self.levels])

    def drive_operator(self) -> np.ndarray:
        """Dimensionless charge coupling ``-i(a-a^dag)/2`` in the truncated basis."""
        return truncate(_charge(self.levels + DEFAULT_WORKSPACE_PADDING), [self.levels])

    def collapse_operators(self) -> list[np.ndarray]:
        """Lindblad operators: |1>->|0> T1, optional |2>->|1>, and pure dephasing
        normalized so |0>-|1> coherence decays at 1/T2."""
        ops: list[np.ndarray] = []
        if self.t1_ns is not None:
            if self.t1_ns <= 0.0:
                raise TransmonError("t1_ns must be positive")
            # T1 is defined for the |1> -> |0> transition. Using the full
            # lowering operator sqrt(gamma)*a gives L^dag L = gamma*diag(0,1,2),
            # which decays |1> at 2*gamma and |2> at 3*gamma - i.e. the wrong
            # rate. Only the |0><1| transition belongs to the qubit's T1.
            lowering = np.zeros((self.levels, self.levels), dtype=complex)
            lowering[0, 1] = 1.0
            ops.append(math.sqrt(1.0 / self.t1_ns) * lowering)
            # |2>->|1> : the transmon's larger matrix element makes this faster
            # than |1>->|0>. Kept as a separate channel (not the full lowering
            # operator) so each transition's rate is explicit and testable.
            if self.levels >= 3:
                f_lowering = np.zeros((self.levels, self.levels), dtype=complex)
                f_lowering[1, 2] = 1.0
                ops.append(math.sqrt(self.f_decay_ratio / self.t1_ns) * f_lowering)
        if self.t2_ns is not None:
            if self.t2_ns <= 0.0:
                raise TransmonError("t2_ns must be positive")
            if self.t1_ns is not None:
                dephasing_rate = max(0.0, 1.0 / self.t2_ns - 1.0 / (2.0 * self.t1_ns))
            else:
                dephasing_rate = 1.0 / self.t2_ns
            if dephasing_rate > 0.0:
                # The engine integrates d(rho)/dt = -i[H,rho]
                #   + sum_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho}).
                # For L = sqrt(g)*n_hat with n_hat = diag(0,1,2,...) the
                # |0>-|1> coherence obeys d(rho_01)/dt = -g (n1-n0)^2 / 2 * rho_01
                # = -g/2 * rho_01, so a decay exp(-t/Tphi) needs g = 2/Tphi.
                # (Using g = 1/Tphi would make T2 twice too long.)
                gamma_phi = 2.0 * dephasing_rate
                numbers = np.diag(np.arange(self.levels, dtype=float)).astype(complex)
                ops.append(math.sqrt(gamma_phi) * numbers)
        return ops
