# quantum_math.py
import numpy as np
from sympy import Matrix, sqrt, I, init_printing

init_printing()  # pretty printing for symbolic expressions


class QuantumMath:
    """
    A symbolic quantum computing math toolbox.

    This class provides all essential linear-algebra operations needed to build
    quantum states, apply gates, perform measurements, construct QFT matrices,
    implement diffusion operators for Grover, and manipulate multi-qubit systems.

    Everything uses SymPy for exact symbolic math (radicals instead of floats).
    """

    # ----------------------------------------------------------------------
    # Basic ket vectors
    # ----------------------------------------------------------------------

    @staticmethod
    def ket0():
        """
        Returns |0> = [1, 0]^T.

        Used as the computational basis ground state.
        """
        return Matrix([1, 0])

    @staticmethod
    def ket1():
        """
        Returns |1> = [0, 1]^T.

        Used as the computational basis excited state.
        """
        return Matrix([0, 1])

    @staticmethod
    def ket(a, b):
        """
        Constructs a 1-qubit state |ψ> = [a, b]^T.

        Parameters:
            a, b : symbolic or numeric amplitudes

        NOTE: This does not automatically normalize.
        """
        return Matrix([a, b])

    # ----------------------------------------------------------------------
    # Inner/Outer products and normalization
    # ----------------------------------------------------------------------

    @staticmethod
    def inner(phi, psi):
        """
        Computes the inner product ⟨phi|psi⟩.

        Inputs:
            phi : bra state (column vector)
            psi : ket state (column vector)

        Returns:
            SymPy scalar.

        Used constantly for:
        - measurement probabilities
        - checking orthogonality
        - gate action validation
        """
        return (phi.conjugate().T * psi)[0]

    @staticmethod
    def outer(psi, phi):
        """
        Outer product |ψ⟩⟨φ|.

        Used to construct:
        - projectors
        - density matrices
        - reflection operators (Grover diffusion)
        """
        return psi * phi.conjugate().T

    @staticmethod
    def norm(psi):
        """
        Returns the norm ||ψ|| = sqrt(⟨ψ|ψ⟩).

        Useful for sanity checks and normalization.
        """
        return sqrt((psi.conjugate().T * psi)[0])

    @staticmethod
    def normalize(psi):
        """
        Normalizes |ψ⟩ so that its total probability is 1.

        Returns:
            normalized state vector.
        """
        return psi / QuantumMath.norm(psi)

    # ----------------------------------------------------------------------
    # Tensor products
    # ----------------------------------------------------------------------

    @staticmethod
    def tensor(a, b):
        """
        Tensor product a ⊗ b.

        Used for constructing multi-qubit states and gates.

        Example: |0>⊗|1> = [0, 1, 0, 0]^T
        """
        return Matrix(np.kron(np.array(a).astype(object),
                              np.array(b).astype(object)))

    @staticmethod
    def kpow(vec, n):
        """
        Tensor power vec^(⊗n).

        Example:
            kpow(|0>, 3) = |000>

        Very useful for:
            - initializing all-zero registers
            - building uniform superposition seeds
        """
        result = vec
        for _ in range(n - 1):
            result = QuantumMath.tensor(result, vec)
        return result

    # ----------------------------------------------------------------------
    # Gate application & unitary checking
    # ----------------------------------------------------------------------

    @staticmethod
    def apply(U, psi):
        """
        Applies a gate to a state: U|ψ⟩.

        U : unitary matrix
        psi : state vector

        Returns:
            resulting state vector.
        """
        return U * psi

    @staticmethod
    def is_unitary(U):
        """
        Checks whether a matrix U is unitary: U†U = I.

        Important for:
        - validating user-defined gates
        - modular exponentiation operators in Shor
        """
        return (U.H * U).equals(Matrix.eye(U.shape[0]))

    # ----------------------------------------------------------------------
    # Standard single-qubit gates
    # ----------------------------------------------------------------------

    H = (1/sqrt(2)) * Matrix([[1, 1],
                              [1, -1]])
    """Hadamard gate: creates/undoes superpositions."""

    X = Matrix([[0, 1],
                [1, 0]])
    """Pauli-X (bit flip)."""

    Y = Matrix([[0, -I],
                [I, 0]])
    """Pauli-Y."""

    Z = Matrix([[1, 0],
                [0, -1]])
    """Pauli-Z (phase flip)."""

    @staticmethod
    def phase(theta):
        """
        Phase gate R(θ):

            [[1,         0],
             [0, e^{iθ}] ]

        Used extensively in:
        - quantum Fourier transform
        - controlled phase rotations
        """
        return Matrix([[1, 0],
                       [0, np.exp(1j * theta)]])

    # ----------------------------------------------------------------------
    # Two-qubit controlled gates
    # ----------------------------------------------------------------------

    CNOT = Matrix([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]
    ])
    """Controlled-NOT."""

    @staticmethod
    def controlled(U):
        """
        Builds a controlled-U gate:

            |0><0| ⊗ I + |1><1| ⊗ U

        For general U matrices.

        Needed for:
        - controlled-phase rotations (QFT)
        - modular exponentiation in Shor
        """
        n = U.shape[0]
        return Matrix.block_diag(Matrix.eye(n), U)

    # ----------------------------------------------------------------------
    # Measurement
    # ----------------------------------------------------------------------

    @staticmethod
    def prob_zero(psi):
        """
        Probability of measuring 0: |⟨0|ψ⟩|².
        """
        return abs(QuantumMath.inner(QuantumMath.ket0(), psi))**2

    @staticmethod
    def prob_one(psi):
        """
        Probability of measuring 1: |⟨1|ψ⟩|².
        """
        return abs(QuantumMath.inner(QuantumMath.ket1(), psi))**2

    @staticmethod
    def probs(psi):
        """
        Returns a probability distribution over amplitudes:

            [|a0|^2, |a1|^2, ..., |aN|^2]

        Useful for plotting and debugging state evolution.
        """
        return [(abs(c)**2).simplify() for c in psi]

    @staticmethod
    def measure_collapse(psi):
        """
        Performs a simulated measurement and returns:
            (collapsed state, probability)

        This is stochastic, using Python RNG.

        NOTE: Only implemented for 1 qubit for simplicity.
        """
        p0 = float(QuantumMath.prob_zero(psi))
        if np.random.rand() < p0:
            return QuantumMath.ket0(), p0
        else:
            return QuantumMath.ket1(), 1 - p0

    # ----------------------------------------------------------------------
    # Projectors
    # ----------------------------------------------------------------------

    @staticmethod
    def projector(bit):
        """
        Projector onto |bit> subspace:
            P0 = |0><0|
            P1 = |1><1|
        """
        if bit == 0:
            return QuantumMath.outer(QuantumMath.ket0(), QuantumMath.ket0())
        else:
            return QuantumMath.outer(QuantumMath.ket1(), QuantumMath.ket1())

    # ----------------------------------------------------------------------
    # Multi-qubit basis states
    # ----------------------------------------------------------------------

    @staticmethod
    def basis(n_qubits, index):
        """
        Returns the computational basis state |index> for n qubits.

        Example:
            basis(3, 5) = |101>

        Useful for:
            - initializing registers
            - manually constructing oracle states
        """
        dim = 2**n_qubits
        v = [0] * dim
        v[index] = 1
        return Matrix(v)

    # ----------------------------------------------------------------------
    # Quantum Fourier Transform
    # ----------------------------------------------------------------------

    @staticmethod
    def qft(n):
        """
        Quantum Fourier Transform matrix for n qubits.

        Constructed as:
            F[j,k] = ω^(jk) / sqrt(2^n)
            where ω = e^(2πi / 2^n)

        Used in:
            - Shor's algorithm (period finding)
            - phase estimation
        """
        dim = 2**n
        omega = np.exp(2j * np.pi / dim)
        return Matrix([
            [omega ** (j * k) / sqrt(dim) for k in range(dim)]
            for j in range(dim)
        ])

    @staticmethod
    def iqft(n):
        """
        Inverse QFT = QFT†.
        """
        return QuantumMath.qft(n).H

    # ----------------------------------------------------------------------
    # Grover Diffusion Operator
    # ----------------------------------------------------------------------

    @staticmethod
    def grover_diffusion(n_qubits):
        """
        Constructs the diffusion operator:

            D = 2|s><s| - I

        where |s> is the uniform superposition.

        Used as the "inversion about the mean" in Grover's algorithm.
        """
        dim = 2**n_qubits
        s = Matrix([1] * dim) / sqrt(dim)
        return 2 * QuantumMath.outer(s, s) - Matrix.eye(dim)
