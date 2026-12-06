"""Verify the inverse PINN's differentiable Green-function decoder."""

import numpy as np
import torch
from torch import nn

from bcs_pinn.experiments.physics_pinns.inverse import _predict
from bcs_pinn.experiments.physics_pinns.spectrometer import Spectrometer


def test_decoder_values_and_gradients() -> None:
    apparatus = Spectrometer()
    strengths = torch.tensor([0.81, 1.27], dtype=torch.float64, requires_grad=True)
    spectra = apparatus.predict(strengths)
    reference = apparatus.exact_spectra(strengths.detach().numpy())
    np.testing.assert_allclose(spectra.detach(), reference, atol=2e-12)
    derivative = torch.autograd.grad(spectra[2, 19], strengths)[0]
    eps = 1e-5
    directions = np.eye(2) * eps
    centered = strengths.detach().numpy()
    fd = (
        apparatus.numpy_spectra(centered + directions)[:, 2, 19]
        - apparatus.numpy_spectra(centered - directions)[:, 2, 19]
    ) / (2 * eps)
    np.testing.assert_allclose(derivative, fd, atol=1e-8, rtol=1e-5)


def test_missing_probe_is_hidden_from_inverse_model() -> None:
    model = nn.Linear(2 * 41 + 2, 2)
    first = torch.zeros((2, 41), dtype=torch.float64)
    second = first.clone()
    second[1] = 2
    torch.testing.assert_close(_predict(model, first)[0], _predict(model, second)[0])
