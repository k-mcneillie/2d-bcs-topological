# Plan: an energy-based JEPA with a physics-constrained readout for 2D chiral p+ip superconductors

*Status: design plan, nothing implemented yet. Companion to [`docs/jepa_physics_readout_literature.md`](jepa_physics_readout_literature.md), which holds the evidence behind the design choices. When a choice rests on a cited result it says so. Everything else is our own design judgement and is listed as a hypothesis to test.*

> **Scope note:** this plan was written before reading `docs/pinns.md`. It targets a self-consistent, spinless chiral p+ip model in k-space. That differs from this repository's ground truth, a real-space, non-self-consistent s-wave BCS model with magnetic impurities solved by `src/bernd`. The plan's package layout (`src/bcs_jepa/`) also doesn't follow the repo's `src/bcs_pinn/experiments/` structure. Reconcile it with `docs/pinns.md` before implementing anything.

---

## 1. Goal and scope

Build a latent world model for a 2D spinless chiral p-wave (p+ip) superconductor on a square lattice. The model is a JEPA, read as an energy-based model. On top of its latent predictor sits a physics-constrained readout whose energy term comes from the BdG mean-field free energy and the pairing equations of motion.

### Questions the project should answer

1. **Q1 Physics vs collapse.** Does a physics energy term help, hurt, or not interact with JEPA collapse prevention (VICReg plus EMA)? This is open in the literature: PI-JEPA, the only attempt, was withdrawn.
2. **Q2 Degenerate ground states in z.** Can a capacity-limited latent z represent degenerate ground states, namely p+ip vs p−ip chirality and the global U(1) phase, with energy minimization over z recovering the correct branch?
3. **Q3 Topology through dynamics.** Does the model respect topology? Specifically: is the pseudospin winding number conserved across quench dynamics, and are phase boundaries placed correctly where the gap closes?
4. **Q4 Better than a probe.** Does the physics-constrained readout beat a plain probe on a frozen latent? The literature suggests frozen probes are fragile and that latent alignment is needed.

### Out of scope for v1

- Real-space inhomogeneous BdG (vortices, disorder) and gauge-coupled TDGL. They are kept for phase 4 (§11).
- Spinful models, such as Rashba plus Zeeman plus s-wave. The same machinery applies later.
- Comparing against experimental data.

---

## 2. Physical system

Throughout: t = 1, ħ = 1, lattice constant 1, and an L × L k-grid over the Brillouin zone with periodic boundary conditions.

### 2.1 Model

Spinless fermions with nearest-neighbour attraction V, at the mean-field level:

```
H = Σ_k ξ_k c†_k c_k  +  ½ Σ_k ( Δ_k c†_k c†_{−k} + h.c. )

ξ_k = −2t (cos k_x + cos k_y) − μ
Δ_k = Δ_x sin k_x + Δ_y sin k_y          (odd in k, as Fermi statistics requires)
E_k = sqrt( ξ_k² + |Δ_k|² )
```

- **Order parameter:** two complex amplitudes, (Δ_x, Δ_y) ∈ ℂ².
- **Chiral states:** Δ_y = ±iΔ_x (p ± ip). Both are fully gapped and degenerate in free energy.
- **Nodal state:** p_x, with Δ_y = 0.
- **Symmetries of Ω:** global U(1), Δ → e^{iφ}Δ, and the chirality flip.

### 2.2 Free energy and gap equation

Mean-field grand potential per site:

```
Ω[Δ_x, Δ_y; μ, T] / N = (|Δ_x|² + |Δ_y|²) / V
                        + (1/2N) Σ_k [ ξ_k − E_k − 2T ln(1 + e^{−E_k/T}) ]
```

Setting ∂Ω/∂Δ_α* = 0 gives the gap equation (since d/dE[−E − 2T ln(1+e^{−E/T})] = −tanh(E/2T)):

```
Δ_α = (V/N) Σ_k  sin k_α · Δ_k / (4 E_k) · tanh(E_k / 2T)
```

The normalization of V is a convention. It is fixed once in `physics/gap.py` and unit-tested. Two consequences matter for the design:

- **The gap equation is exactly the stationarity condition of Ω.** So autodiff of Ω gives the gap-equation residual for free.
- **Δ = 0 always satisfies the gap equation.** In the ordered phase it is a maximum of Ω, not a minimum. A residual-only physics loss is therefore satisfied by the normal state. This is the "trivial physics minimum" failure. **The physics term for equilibrium states must use the value of Ω, not just its stationarity residual.**

### 2.3 Topology

The BdG Hamiltonian at each k is H_k = **d**_k · **τ**, with **d**_k = (Re Δ_k, −Im Δ_k, ξ_k); the sign convention is fixed in code. The Chern number is the winding of d̂:

```
C = (1/4π) ∫_BZ d̂ · (∂_kx d̂ × ∂_ky d̂) d²k
```

**How to compute it:** on the grid, use the solid-angle triangulation sum, as in Berg–Lüscher. Split each plaquette into two triangles and sum their signed solid angles. The result is an exact integer whenever no d̂ vanishes and the grid resolves the texture. Fukui–Hatsugai–Suzuki on the BdG eigenvectors serves as a cross-check.

**Expected phase diagram** for the chiral state with Δ ≠ 0. Gap closings sit where ξ_k = 0 at a TRIM point (all sin k_α = 0):

| μ range | Gap closes at | C |
|---|---|---|
| μ < −4t | — | 0 |
| −4t < μ < 0 | k = (0, 0) when μ = −4t | ±1 |
| 0 < μ < 4t | (0, π) and (π, 0) when μ = 0 | ∓1 (opposite sign to −4t < μ < 0) |
| μ > 4t | (π, π) when μ = 4t | 0 |

Flipping the chirality flips the sign of C. The exact signs are fixed by unit tests, not by this table.

### 2.4 Dynamics (pseudospin / Anderson form)

**Equation of motion.** Define pseudospins **S**_k from the Nambu spinor Ψ_k = (c_k, c†_{−k}). The mean-field dynamics after a parameter change (a "quench") is

```
d S_k / dt = 2 b_k(t) × S_k,     b_k(t) = ( Re Δ_k(t), −Im Δ_k(t), ξ_k )
Δ_α(t) = self-consistent functional of {S_k(t)}   (form fixed in physics/dynamics.py)
```

**Conventions are checked by tests, not by hand:**
- an equilibrium state must be stationary, i.e. b_k ∥ S_k for all k;
- the mean-field energy must be conserved to integrator tolerance.

**Invariants the model must respect.** These are the test targets for Q3:
- |**S**_k| is conserved per k. It equals ½ at T = 0 and ½ tanh(E_k/2T) for a thermal initial state.
- The total mean-field energy is conserved after the quench, which is closed dynamics.
- **The pseudospin winding number Q is conserved.** Q is the Chern-type winding of Ŝ_k. Each Ŝ_k evolves by a continuous rotation, so Q cannot change while every |S_k| > 0. For a T = 0 ground state, Q matches the equilibrium C up to sign convention.
  - **Known physics, which should be confirmed against the literature before relying on it:** quench studies of p+ip superfluids (Foster, Dzero, Gurarie, Yuzbashyan and others) report that Q is conserved while the topology of the time-averaged effective Hamiltonian can change.
  - **The trap this sets:** a model that predicts the "new" equilibrium C after a quench is physically wrong.

**Known dynamical regimes.** After an interaction or μ quench, |Δ(t)| either decays, relaxes to a constant, or oscillates persistently, depending on quench strength. These regimes are a natural diversity axis for the dataset and a probe target.

---

## 3. Ground-truth solver and data

### 3.1 Solver (`physics/`)

| Module | Contents |
|---|---|
| `lattice.py` | k-grid, ξ_k, form factors sin k_α, symmetry helpers |
| `bdg.py` | H_k, E_k, BdG eigenvectors (batched over parameters, GPU-capable) |
| `free_energy.py` | Ω[Δ_x, Δ_y; μ, T], written in torch so it is differentiable |
| `gap.py` | self-consistent solver: minimize Ω by L-BFGS over (Δ_x, Δ_y) from several random starts (catches the Δ = 0 maximum and both chiralities), then polish with fixed-point iteration |
| `dynamics.py` | pseudospin EOM, RK4 or Magnus integrator, energy functional |
| `topology.py` | solid-angle Chern/winding for d̂_k and Ŝ_k, FHS cross-check, gap minimum min_k E_k |

**Unit tests (`tests/physics/`)** are mandatory before any ML work:
- Ω stationarity matches the gap equation (autodiff vs closed form).
- On the ordered side, the chiral state has lower Ω than both p_x and Δ = 0.
- Ω is invariant under U(1) rotation and under chirality flip.
- C comes out as {0, ±1, ∓1, 0} across the four μ windows, and the sign flips with chirality.
- Stationarity: equilibrium states don't evolve.
- Energy, |S_k| and Q are conserved under dynamics to tolerance.
- Results converge in L (32 → 64 → 128) for Δ and C, away from the gap closings.

### 3.2 Datasets (`data/generate.py`)

| Set | Contents | Purpose |
|---|---|---|
| **D-eq** | equilibrium states over (μ, T, V); μ ∈ [−5, 5], T from 0 to about 1.2 T_c(μ); both chiralities and random U(1) phases | static JEPA, phase-diagram probes, Ω energy term |
| **D-quench** | trajectories {S_k(t_n)} after μ_i → μ_f quenches (plus some V quenches), across all dynamical regimes | action-conditioned JEPA dynamics |
| **D-obs** (optional) | partial or noisy observables derived from D-eq and D-quench: masked k-regions, noise added, momentum-resolved spectral data | robustness, inverse problems |

Sampling and splits:

- **Oversample near gap closings.** Draw μ with extra density near {−4, 0, 4} and T near T_c, because that is where the physics is stiff (Q3).
- **Hold out parameter regions:**
  - one μ window strip touching a transition;
  - a high-T band;
  - a range of quench amplitudes.

  These held-out regions are the extrapolation test.
- **Storage:** zarr or HDF5, with channels (S^x, S^y, S^z)_k on the L × L grid plus parameters (μ, T, V) and metadata (C, Q, chirality, φ). Start with L = 32 and move to 64 once the pipeline works.

---

## 4. Model architecture

```
            ┌───────────── action a = (μ_f, V_f, Δt) or masking pattern
            ▼
x_ctx ─E_θ─► s_x ──► Pred_φ(s_x, a, z) ──► ŝ_y ──(L_JEPA: D(ŝ_y, sg(s_y)))◄── s_y ◄─E_ξ(EMA)─ x_tgt
                         ▲                  │
                    z ∈ ℝ^{d_z}             ├─► Align head ─► L_align (latent ↔ field geometry)
             (capacity-limited)             │
                                            └─► Dec_ψ(ŝ_y, k) ─► (Δ_x, Δ_y), S_k, ξ_k
                                                         │
                                                         ├─► E_phys (Ω value / EOM residual / invariants)
                                                         └─► C, Q, min_k E_k   (metrics, not losses)
```

### 4.1 Encoder E_θ and target encoder E_ξ

- **Input:** pseudospin field S_k, shape 3 × L × L. Optionally add masked or noisy observation channels and a mask channel.
- **Backbone:** a CNN with circular padding, so the Brillouin-zone torus is respected exactly. A ConvNeXt-style CNN worked on The Well (see the literature doc). Alternative: a ViT on k-patches with periodic sinusoidal positional encoding. Start with the CNN since it is cheaper and periodic by construction.
- **Output:** s ∈ ℝ^{d_s}, a global vector. d_s is 128 to start, with an optional coarse spatial token map for the masked objective.
- **Symmetry augmentation:** use C4 rotations, which map p+ip to itself up to a phase. **Do not** augment with chirality flips or random U(1) phases on the target side. Those are exactly the degrees of freedom z should carry (§4.3).
- **Target encoder:** E_ξ is an EMA of E_θ (τ = 0.996 → 0.9999, cosine schedule) and its gradients are stopped.

### 4.2 Predictor Pred_φ (action-conditioned, structured latent ODE)

The structure follows PDE-JEPA's split into an evolution term and a parameter term, which the literature doc reports improved rollouts:

```
dq/dt = F_evo(q) + F_par(q, a),   q(0) = s_x,   integrated over Δt with RK4 in latent space
```

- **F_evo and F_par** are MLPs of width 512 with residual connections. a is embedded with Fourier features of (μ_f, V_f).
- **Static mode (D-eq):** the predictor fills in masked k-regions or targets in other channels. This is I-JEPA-style masked prediction, so a is the mask embedding and there is no ODE.
- **z** enters F_par through FiLM conditioning.

### 4.3 Latent variable z (degeneracy carrier)

- **Purpose:** carry the information that s_x and a do not determine. For an equilibrium target from an unordered or symmetric context, that is the chirality (±) and the U(1) phase φ.
- **Parameterization:** d_z = 3, read as a point on (S¹ for φ) × (ℝ for chirality); it is soft at first.
- **Capacity limits** (literature: an unregularized z absorbs everything):
  - small d_z;
  - Gaussian noise injection on z during training;
  - an L2 or KL penalty R(z) toward the prior N(0, I).
- **How z is obtained:**
  - *Training:* amortized. A small posterior network q(z | s_x, s_y) is used only during training, as in a VAE-style JEPA.
  - *Inference:* z* = argmin_z E_total(x, a, y, z) by gradient descent from several starts (§7.3). This is the energy-based-model reading of JEPA in the literature: F(x, y) = min_z E(x, y, z).

### 4.4 Readout / decoder Dec_ψ (physics-constrained)

**Two outputs**, both conditioned on ŝ_y:

1. **Order-parameter head:** (Δ_x, Δ_y) ∈ ℂ², an MLP on ŝ_y.
2. **Field head (neural field):** S_k = f_ψ(ŝ_y, γ(k)), where γ(k) = [cos(n·k), sin(n·k)] with integer frequency vectors n, |n|_∞ ≤ n_max = 8. Integer frequencies make the output periodic over the BZ by construction. The Fourier inputs are learnable in the ASPEN sense: learnable amplitudes over a fixed integer set, which keeps periodicity intact.

**Structural constraints** (built in, not penalties):
- Δ_k is built from the head as Δ_x sin k_x + Δ_y sin k_y, so it is odd in k by construction.
- |S_k| is fixed by normalizing the field output to the target length ½ tanh(E_k / 2T). At T = 0 the length is ½.
- ξ_k is computed analytically from the known (μ_f) and never learned.

**Why a field and not a grid decoder:** the energy term and the invariants (Q, C, min E_k) can be evaluated at arbitrary k. That allows adaptive k-sampling near gap closings (§5.4).

### 4.5 Alignment head

Following PDE-JEPA's geometry projector, the literature doc reports that predictive latents alone don't give accurate rollouts. The alignment loss matches pairwise latent distances within a batch to pairwise field distances, e.g. ‖S − S'‖ on the k-grid modulo U(1). This is applied through a small projector so the raw JEPA latent isn't forced to be isometric.

---

## 5. Losses: the total energy

```
E_total = L_JEPA
        + λ_var·L_var + λ_cov·L_cov + λ_tmp·L_tmp           (anti-collapse; all kept)
        + λ_align·L_align
        + λ_rec·L_rec                                         (light decoder supervision)
        + λ_phys(t)·E_phys                                    (ramped)
        + λ_z·R(z)
```

### 5.1 JEPA term

L_JEPA = smooth-L1(ŝ_y, sg(E_ξ(x_tgt))), with both sides layer-normalized. Multi-step rollouts are added later with a horizon curriculum of 1 → 4 → 16 steps.

### 5.2 Anti-collapse

- **Terms:** VICReg variance (hinge on per-dimension std ≥ 1), covariance (off-diagonal penalty), and temporal similarity between consecutive latents on D-quench. Optionally an inverse-dynamics head that predicts a from (s_t, s_{t+1}).
- **Why keep all of them:** in EB-JEPA, removing any single one collapsed planning (97% → 47% without variance, 46% without covariance, 61% without temporal similarity, 1% without inverse dynamics). **Physics is not relied on to prevent collapse**, because Δ = 0 is a trivial minimum of the residual (§2.2).
- **Starting weights:** VICReg λ = 2, μ = 40, ν = 2, as used on The Well. Tune from there.

### 5.3 Physics energy E_phys (decoded quantities only)

| Data | Term | Definition |
|---|---|---|
| Equilibrium (D-eq) | **Ω-gap energy** | E_Ω = Ω[Δ̂_x, Δ̂_y; μ, T] − Ω_min(μ, T), with Ω_min from the solver (cached). It is ≥ 0 and zero only at true minima, so Δ = 0 is penalized in the ordered phase. This follows GLENN's energy-as-loss idea; see the literature doc. |
| Equilibrium | **Consistency** | ‖S_k − S_k^eq[Δ̂]‖: the decoded field must equal the BdG equilibrium pseudospin built from the decoded Δ. This ties the two heads together. |
| Dynamics (D-quench) | **EOM residual** | ‖(Ŝ_k(t+δ) − Ŝ_k(t))/δ − 2 b̂_k × Ŝ_k‖ at the midpoint, at sampled k, with b̂ built from the decoded Δ. The decoder is queried at two nearby latent times along the predictor ODE. |
| Dynamics | **Energy conservation** | (E_MF[Ŝ(t)] − E_MF[Ŝ(0)])² |
| Both | Length | Built in structurally (§4.4); no loss term needed. |

### 5.4 Collocation sampling in k

Per batch, use half uniform k points and half importance-sampled points with density ∝ 1/(min-gap proxy + ε). The proxy is |ξ_k| + |Δ̂_k| from the decoder. This concentrates points where the gap closes, because a small average residual can still put the transition in the wrong place.

### 5.5 Gradient routing

| Loss | → Dec_ψ | → Pred_φ | → E_θ | → E_ξ |
|---|---|---|---|---|
| L_JEPA | — | ✓ | ✓ | ✗ (EMA only) |
| VICReg, temporal, inverse dynamics | — | ✓ | ✓ | ✗ |
| L_align | — | ✓ | ✓ | ✗ |
| L_rec | ✓ | ✓ | ×0.1 | ✗ |
| E_phys | ✓ | ✓ | ×β (ablated: 0, 0.1, 1) | ✗ |
| R(z) | — | ✓ (z path) | — | ✗ |

- **Why the encoder is damped:** if physics gradients flow fully into the encoder, the model turns into an autoencoder and loses the benefit of JEPA. That β is the main knob for Q1.
- **Physics weight schedule:** λ_phys(t) is 0 for the first stage, then ramps linearly over N_ramp steps up to λ_phys,max. PiDo reports that physics losses on latent dynamics are hard to optimize without this kind of care.

### 5.6 Starting hyperparameters (to tune)

| Setting | Value |
|---|---|
| Model size | d_s = 128, d_z = 3 |
| Optimizer | AdamW, lr 3e-4, cosine schedule, wd 0.05, batch 256 |
| Grid | L = 32 |
| Loss weights | λ_align = 1, λ_rec = 0.1, λ_phys,max = 1 (Ω term normalized by Ω scale), λ_z = 1e-2 |
| z noise | σ_z = 0.1 |

---

## 6. Training stages

| Stage | Data | Trains | Physics | Exit criterion |
|---|---|---|---|---|
| **S0** Solver | — | — | — | All physics tests pass; dataset built |
| **S1** JEPA pretrain | D-eq (masked) and D-quench (1-step) | E, Pred | off | No collapse (effective rank > 0.5 d_s, all dimension std > 0.5) |
| **S2** Probe baseline | D-eq | Dec only (latent frozen) | off | Baseline numbers recorded: Δ error, C accuracy, KE-style probe robustness |
| **S3** Joint + align | both | all, routing as in §5.5 | ramped | Rollout and Δ error beat S2; collapse metrics hold |
| **S4** Degeneracy / z | D-eq with symmetric contexts | z path, Pred | on | Q2 tests (§8.3) |
| **S5** Long rollouts | D-quench | Pred (horizon curriculum) | on | Q conserved over 16+ steps; energy drift below threshold |

Each stage saves checkpoints and evaluation reports to `runs/<stage>/<date>/`.

---

## 7. Inference modes

1. **Forward prediction:** ŝ_y = Pred(E(x), a, z), then decode. When z is ambiguous, use z* from §7.3.
2. **Equilibrium:** given (μ, T), take a symmetric context, optimize z, decode Δ̂, compute C. This gives a learned phase diagram to compare against the solver.
3. **Energy minimization over z:** z* = argmin_z [D(ŝ_y(z), s_y^obs) + λ E_phys(Dec(ŝ_y(z)))], solved with Adam over 32 random restarts.
   - *Forward use:* drop the D term and keep only E_phys.
   - *Inverse use:* given partial or noisy observations y, recover chirality and phase.
4. **Planning (later):** choose a μ(t) protocol by minimizing over actions with MPPI or CEM. EB-JEPA validated these on toy tasks and the Navier–Stokes JEPA used MPPI. Possible targets: a desired |Δ| regime, or reaching a stationary state.
   - **Physics caveat:** after a quench Q is conserved, so "reach C = −1" is not a valid planning target.
   - **Objective caveat:** a scalar observable like |Δ| or C is not used as the only objective, because the literature reports such readouts are fragile when the observable doesn't determine the state uniquely.

---

## 8. Evaluation

### 8.1 Representation health
- Effective rank (entropy of singular values) and per-dimension std of s, tracked throughout. Collapse alarms at rank < 0.3 d_s.
- **Linear probes on frozen s:**
  - C ∈ {−1, 0, +1};
  - μ and T regression;
  - dynamical regime (decay, constant, oscillating).

### 8.2 Physics fidelity
- Relative error of Δ̂ vs the solver, and E_Ω on decoded states.
- **Phase boundaries:** where the learned model puts each transition, compared with μ = −4, 0, 4, broken down by distance to the transition.
- Rollouts: MSE of S_k over time, energy drift, and |S_k| error.
- **Q conservation:** the fraction of rollouts where the decoded Ŝ winding stays constant. This is a hard pass/fail test of physical consistency.

### 8.3 Degeneracy (Q2)
- **Degenerate starts:** from a symmetric context, the z restarts should land in two basins (± chirality) with C = ±1 respectively, and with equal E_phys up to tolerance.
- **Chirality via z:** with s_x fixed, moving z between the basins should flip C and nothing else. Concretely, |Δ| and the spectrum E_k should be unchanged.
- **U(1) phase:** decoded Δ should rotate continuously with the S¹ component of z.
- **z capacity:** check the mutual information between z and the target vs between s_x and the target. z must not carry μ or T.

### 8.4 Generalization
- All metrics on the held-out μ strip next to a transition, the high-T band and unseen quench amplitudes.

### 8.5 Ablations (for Q1 and Q4)

| ID | Change | Question |
|---|---|---|
| A0 | λ_phys = 0 | Does physics help at all? |
| A1 | β ∈ {0, 0.1, 1} (physics → encoder) | Physics vs. collapse interaction |
| A2 | Remove each anti-collapse term in turn, with physics on | Can physics replace any of them? (Expected: no) |
| A3 | Residual-only physics (gap-eq stationarity) vs Ω-value | Trivial Δ = 0 minimum in practice |
| A4 | Frozen probe (S2) vs joint (S3) vs no align | Need for alignment (Q4) |
| A5 | Uniform vs gap-adaptive collocation | Transition placement |
| A6 | Fourier-feature field vs plain MLP decoder | Stiffness near gap closing |
| A7 | No z / unregularized z / regularized z | Degeneracy handling (Q2) |
| A8 | Reconstruction-only autoencoder with the same decoder | Does JEPA beat reconstruction here? |

Baselines: the A8 autoencoder, an FNO trained supervised on (μ, T) → S_k, and the exact solver.

Report mean ± std over 3 seeds per configuration.

---

## 9. Repository layout

```
2d-bcs-topological/
├── pyproject.toml                  # torch, numpy, zarr, hydra-core, pytest, matplotlib
├── docs/
│   ├── jepa_physics_readout_literature.md
│   └── physics_constrained_jepa_plan.md
├── src/bcs_jepa/
│   ├── physics/   lattice.py bdg.py free_energy.py gap.py dynamics.py topology.py
│   ├── data/      generate.py datasets.py masks.py
│   ├── models/    encoder.py predictor.py latent_z.py decoder.py align.py jepa.py
│   ├── losses/    jepa.py anticollapse.py physics.py align.py
│   ├── train/     stage1.py ... stage5.py   (hydra configs in configs/)
│   ├── infer/     z_search.py planning.py
│   └── eval/      health.py physics_metrics.py degeneracy.py ablations.py
├── configs/
├── tests/   physics/ models/ losses/
└── runs/    (gitignored)
```

---

## 10. Milestones

| # | Deliverable | Done when |
|---|---|---|
| M1 | Physics solver and tests | §3.1 tests green; phase diagram plot of C(μ) and |Δ|(μ, T) matches §2.3 |
| M2 | Datasets | D-eq and D-quench generated at L = 32; Q conserved in all quench trajectories |
| M3 | JEPA baseline (S1–S2) | No collapse; probe baseline recorded |
| M4 | Physics-constrained model (S3) | Beats S2 on Δ error and on held-out transitions; ablations A0, A1, A3, A4 run |
| M5 | Degeneracy (S4) | §8.3 tests pass, or a documented negative result |
| M6 | Rollouts (S5) | Q conservation ≥ 99% over 16 steps; energy drift reported |
| M7 | Write-up | Results for Q1–Q4, with negative results included |

M1 and M2 are pure physics and carry no ML risk. They should be done and tested before anything else.

---

## 11. Phase 4 extensions (after v1)

- Real-space BdG on an L × L lattice with vortices or disorder. Use the local Chern marker or the Bott index instead of k-space C. Here the decoder becomes a neural field over r.
- Gauge-coupled TDGL near T_c. Use the GL free energy as E_phys, following GLENN, and check that free energy decreases monotonically under gradient flow.
- Spinful topological superconductor (Rashba plus Zeeman plus s-wave), with a richer phase diagram.
- Inverse problems from realistic observables, such as momentum-resolved spectral functions with noise.

---

## 12. Risks and mitigations

| Risk | Signal | Mitigation |
|---|---|---|
| Representation collapse | Effective rank drops; per-dimension std → 0 | Keep all anti-collapse terms; lower β; raise EMA τ more slowly |
| Physics term dominates and turns the model into an autoencoder | L_JEPA stalls, L_rec ≈ 0 | Delay or soften the λ_phys ramp; β → 0 |
| Normal-state trivial minimum | Δ̂ → 0 in the ordered phase | Use the Ω-value term, not the residual (A3); oversample low T |
| z absorbs everything | Predictions ignore s_x; z predicts μ | Lower d_z; raise λ_z and σ_z; MI check (§8.3) |
| Wrong phase boundaries | Learned transitions shifted | Gap-adaptive collocation; denser data near μ ∈ {−4, 0, 4} |
| Spurious C or Q changes in rollouts | Winding jumps mid-trajectory | Conservation test as a gate; shorter latent ODE steps; length constraint |
| Finite-size artefacts in C | C not an integer, or flips with L | Convergence tests at L = 32/64/128; exclude a narrow band near transitions from C metrics |
| Sign-convention bugs | Stationarity or conservation tests fail | All conventions defined once in `physics/` and gated by tests |

---

## 13. First implementation steps

1. Write `pyproject.toml`, `physics/lattice.py`, `free_energy.py` and `gap.py`, plus tests for stationarity, U(1), chirality and the ordering p+ip < p_x < Δ = 0.
2. Write `topology.py` with the solid-angle Chern number and tests across the four μ windows.
3. Write `dynamics.py` with stationarity and conservation tests (energy, |S_k|, Q).
4. Generate a small D-eq and D-quench at L = 32 and plot the phase diagram as a sanity check. That completes M1–M2.
5. Only then start `models/` and stage S1.
