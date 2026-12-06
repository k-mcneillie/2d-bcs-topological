"""Differentiable hard-open BdG stencils and exact clean sine propagation."""

import numpy as np
import torch
from scipy.fft import dstn
from torch import Tensor
from torch.nn import functional

from bcs_pinn.experiments.cases import Case, ComplexArray


def majorana_transform() -> Tensor:
    """Map real Majorana coordinates to the site-ordered Nambu basis."""
    identity = torch.eye(2, dtype=torch.complex128)
    return (
        torch.cat(
            (
                torch.cat((identity, 1j * identity), dim=1),
                torch.cat((identity, -1j * identity), dim=1),
            )
        )
        / 2**0.5
    )


def apply_hamiltonian(field: Tensor, onsite: Tensor, hopping: float) -> Tensor:
    """Apply uniform nearest-neighbour hopping and exact on-site BdG blocks.

    The field has shape (ny, nx, 4, rhs), with zero values beyond the boundary.
    """
    padded = functional.pad(field, (0, 0, 0, 0, 1, 1, 1, 1))
    neighbours = (
        padded[1:-1, :-2] + padded[1:-1, 2:] + padded[:-2, 1:-1] + padded[2:, 1:-1]
    )
    tau_z = field.real.new_tensor([1, 1, -1, -1]).reshape(1, 1, 4, 1)
    return onsite @ field + hopping * tau_z * neighbours


def clean_inverse(case: Case, z: complex) -> ComplexArray:
    """Return the exact 4x4 resolvent at each hard-open sine mode."""
    ny, nx = case.shape
    kx = np.pi * np.arange(1, nx + 1) / (nx + 1)
    ky = np.pi * np.arange(1, ny + 1) / (ny + 1)
    dispersion = 2 * case.params.t * (np.cos(kx)[None, :] + np.cos(ky)[:, None])
    tau_z = np.diag([1, 1, -1, -1])
    shifted = z * np.eye(4) - case.clean_onsite - dispersion[..., None, None] * tau_z
    return np.linalg.inv(shifted)


def apply_clean(field: ComplexArray, inverse: ComplexArray) -> ComplexArray:
    """Apply the clean resolvent to one or more Nambu columns using SciPy."""
    sine = dstn(field, type=1, norm="ortho", axes=(0, 1))
    return np.asarray(
        dstn(inverse @ sine, type=1, norm="ortho", axes=(0, 1)), dtype=np.complex128
    )


def _sine_transform(field: Tensor) -> Tensor:
    """Apply the orthonormal DST-I with differentiable complex FFTs."""
    for axis in (0, 1):
        n = field.shape[axis]
        zero = torch.zeros_like(field.narrow(axis, 0, 1))
        odd = torch.cat((zero, field, zero, -field.flip((axis,))), dim=axis)
        field = torch.fft.fft(odd, dim=axis).narrow(axis, 1, n)
        field = field * (1j / (2 * (n + 1)) ** 0.5)
    return field


def apply_clean_torch(field: Tensor, inverse: Tensor) -> Tensor:
    """Apply the same clean resolvent while retaining gradients on the input."""
    return _sine_transform(inverse @ _sine_transform(field))
