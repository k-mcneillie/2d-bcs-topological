"""Selected clean Green blocks through the hard-open lattice image sum."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.fft import ifft2

from bernd.hamiltonian import BdGParams
from bernd.lattice import Lattice

type Positions = Sequence[tuple[int, int]]
type ComplexArray = NDArray[np.complex128]
type RealArray = NDArray[np.float64]


class OpenSubstrate:
    """Uniform fixed-pairing substrate with zero fields beyond the lattice edges."""

    def __init__(self, lattice: Lattice, params: BdGParams) -> None:
        if lattice.bc != "open":
            raise ValueError("inverse design requires hard-open boundaries")
        self.lattice = lattice
        self.params = params
        self.gap = abs(params.delta)
        kx = np.pi * np.arange(2 * (lattice.nx + 1)) / (lattice.nx + 1)
        ky = np.pi * np.arange(2 * (lattice.ny + 1)) / (lattice.ny + 1)
        xi = 2 * params.t * (np.cos(kx)[None, :] + np.cos(ky)[:, None]) - params.mu
        self._xi = xi
        self._energy_squared = xi**2 + self.gap**2

    def indices(self, positions: Positions) -> NDArray[np.intp]:
        """Validate lattice coordinates and return their one-based x and y arrays."""
        points = np.asarray(positions)
        if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "iu":
            raise ValueError("positions must be a non-empty sequence of lattice sites")
        sites = [self.lattice.index(int(x), int(y)) for x, y in points]
        if len(set(sites)) != len(sites):
            raise ValueError("positions must not repeat")
        return np.asarray(points.T + 1, dtype=np.intp)

    def kernel(self, z: complex) -> ComplexArray:
        """Transform the two scalar coefficients of the periodic BdG resolvent."""
        denominator = z**2 - self._energy_squared
        if np.any(denominator == 0):
            raise ValueError("shift lies on the extended clean lattice spectrum")
        coefficients = np.stack((1 / denominator, self._xi / denominator))
        return np.asarray(ifft2(coefficients), dtype=np.complex128)

    def project(
        self,
        z: complex,
        kernel: ComplexArray,
        rows: NDArray[np.intp],
        cols: NDArray[np.intp],
    ) -> ComplexArray:
        """Project a kernel to selected one-based sites in site-major Nambu order."""
        x, y = rows[:, :, None]
        u, v = cols[:, None, :]
        scalar, dispersion = (
            kernel[:, y - v, x - u]
            - kernel[:, y + v, x - u]
            - kernel[:, y - v, x + u]
            + kernel[:, y + v, x + u]
        )
        nr, nc = scalar.shape
        blocks = np.zeros((nr, 4, nc, 4), dtype=np.complex128)
        diagonal = np.arange(4)
        blocks[:, diagonal, :, diagonal] = (
            z * scalar + np.array([1, 1, -1, -1])[:, None, None] * dispersion
        )
        delta = self.params.delta
        blocks[:, 0, :, 3] = delta * scalar
        blocks[:, 1, :, 2] = -delta * scalar
        blocks[:, 2, :, 1] = -delta.conjugate() * scalar
        blocks[:, 3, :, 0] = delta.conjugate() * scalar
        return blocks.reshape(4 * nr, 4 * nc)
