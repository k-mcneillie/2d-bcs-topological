"""Fit models using scalar physics objectives and score held-out objectives."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from loguru import logger
from torch import Tensor, nn

from bcs_pinn.experiments.reporting import plot_training, write_table


def fit(
    model: nn.Module,
    training: Callable[[int], Tensor],
    validation: Callable[[int], Tensor],
    sizes: tuple[int, int],
    *,
    epochs: int,
    seed: int,
    out: Path,
    learning_rate: float = 0.002,
    polish: int = 0,
    loss_label: str = "Physics loss",
    signed: bool = False,
) -> None:
    """Run AdamW and optional full-pool L-BFGS using only physics objectives."""
    out.mkdir(parents=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    best = float("inf")
    checkpoint = out / "model.pt"
    n_train, n_valid = sizes
    quasi_newton = torch.optim.LBFGS(
        model.parameters(), max_iter=4, history_size=12, line_search_fn="strong_wolfe"
    )

    def closure() -> Tensor:
        quasi_newton.zero_grad()
        value = 0.0
        for j in range(n_train):
            loss = training(j) / n_train
            loss.backward()
            value += loss.detach().item()
        return torch.tensor(value, dtype=torch.float64)

    for epoch in range(1, epochs + polish + 1):
        start = perf_counter()
        model.train()
        losses, norms = [], []
        learning_rate_epoch: float = optimizer.param_groups[0]["lr"]
        if epoch <= epochs:
            for index in rng.permutation(n_train):
                optimizer.zero_grad(set_to_none=True)
                loss = training(int(index))
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                losses.append(loss.item())
                norms.append(norm.item())
            schedule.step()
        else:
            quasi_newton.step(closure)
            losses.append(closure().item())
            norms.append(
                nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
            )
            learning_rate_epoch = 1.0
        model.eval()
        with torch.no_grad():
            valid = sum(validation(j).item() for j in range(n_valid)) / n_valid
        row = {
            "epoch": float(epoch),
            "train": float(np.mean(losses)),
            "validation": valid,
            "gradient_norm": float(np.mean(norms)),
            "learning_rate": learning_rate_epoch,
            "seconds": perf_counter() - start,
        }
        if not all(np.isfinite(value) for value in row.values()):
            raise RuntimeError(f"Non-finite physics objective or gradient in {out}")
        history.append(row)
        if valid < best:
            best = valid
            torch.save(model.state_dict(), checkpoint)
        if epoch == 1 or epoch % 5 == 0 or epoch >= epochs:
            logger.info(
                "{} | {} {}/{} | train {:.6g} | validation {:.6g}",
                out.name,
                "AdamW" if epoch <= epochs else "L-BFGS",
                epoch,
                epochs + polish,
                row["train"],
                valid,
            )
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    write_table(out / "history.csv", history)
    plot_training(history, out, loss_label=loss_label, signed=signed)
