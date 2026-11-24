"""Smoke tests for the bcs_pinn package."""

import bcs_pinn


def test_package_importable() -> None:
    assert bcs_pinn.__version__


def test_version_is_semver_like() -> None:
    parts = bcs_pinn.__version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)
