"""Differentiable BdG spectroscopy for known impurity sites and spin directions."""

import numpy as np
import scipy.sparse as sp
import torch
from torch import Tensor

from bernd.hamiltonian import BdGParams, build_hamiltonian
from bernd.impurities.impurity import Impurity
from bernd.lattice import Lattice
from bernd.spectrum.greens import greens_block

LOWER, UPPER = 0.45, 1.65


class Spectrometer:
    """Compute electron LDOS at two measurement sites and one blind probe."""

    def __init__(self) -> None:
        self.lattice = Lattice(13, 9, "open")
        self.params = BdGParams(mu=-3.48, delta=0.17)
        self.impurities = (Impurity(4, 4), Impurity(8, 4, theta=0.85))
        self.sites = (
            self.lattice.index(4, 4),
            self.lattice.index(8, 4),
            self.lattice.index(7, 5),
        )
        self.energies = np.linspace(-0.23, 0.23, 41)
        self.eta = 0.018
        clean = build_hamiltonian(self.lattice, self.params, (), 0.0)
        self.clean = greens_block(clean, self.sites, self.energies, self.eta)
        operators = []
        for i, imp in enumerate(self.impurities):
            sx, _, sz = imp.spin
            particle = np.asarray([[sz, sx], [sx, -sz]])
            block = np.zeros((12, 12))
            block[4 * i : 4 * i + 2, 4 * i : 4 * i + 2] = particle
            block[4 * i + 2 : 4 * i + 4, 4 * i + 2 : 4 * i + 4] = -particle
            operators.append(block)
        self.operators = np.stack(operators)
        self.electron_indices = np.asarray([[0, 1], [4, 5], [8, 9]])
        self.clean_tensor = torch.from_numpy(self.clean)
        self.operators_tensor = torch.from_numpy(self.operators).to(torch.complex128)

    def predict(self, strengths: Tensor) -> Tensor:
        """Return retarded electron LDOS, differentiable in both strengths."""
        potential = torch.einsum(
            "...k,kij->...ij", strengths.to(torch.complex128), self.operators_tensor
        )
        green = torch.linalg.solve(
            torch.eye(12) - self.clean_tensor @ potential[..., None, :, :],
            self.clean_tensor,
        )
        diagonal = green.diagonal(dim1=-2, dim2=-1)
        ldos: Tensor = -diagonal[..., self.electron_indices].imag.sum(dim=-1).mT / np.pi
        return ldos

    def numpy_spectra(self, strengths: np.ndarray) -> np.ndarray:
        """Evaluate the same scattering equation for numerical inversion."""
        potential = np.einsum("...k,kij->...ij", strengths, self.operators)
        green = np.linalg.solve(
            np.eye(12) - self.clean @ potential[..., None, :, :], self.clean
        )
        diagonal = np.diagonal(green, axis1=-2, axis2=-1)
        return np.asarray(
            -diagonal[..., self.electron_indices].imag.sum(axis=-1).swapaxes(-1, -2)
            / np.pi
        )

    def exact_spectra(self, strengths: np.ndarray) -> np.ndarray:
        """Cross-check the scattering model with independent full-lattice LU."""
        clean = build_hamiltonian(self.lattice, self.params, (), 0.0)
        full = clean.copy()
        for strength, impurity in zip(strengths, self.impurities, strict=True):
            full += (
                build_hamiltonian(
                    self.lattice, self.params, (impurity,), float(strength)
                )
                - clean
            )
        green = greens_block(sp.csr_matrix(full), self.sites, self.energies, self.eta)
        diagonal = np.diagonal(green, axis1=-2, axis2=-1)
        return np.asarray(
            -diagonal[:, self.electron_indices].imag.sum(axis=-1).T / np.pi
        )
