from quantum.quantum_math import QuantumMath as QM
from sympy import sqrt

psi = QM.ket(1/sqrt(2), -1/sqrt(2))
phi = QM.ket(1/sqrt(2), 1/sqrt(2))

print("Inner product:", QM.inner(phi, psi))

print("Apply H to |0>:")
print(QM.apply(QM.H, QM.ket0()))

print("Tensor |0>⊗|1>:")
print(QM.tensor(QM.ket0(), QM.ket1()))