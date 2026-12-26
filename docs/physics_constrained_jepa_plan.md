# Plan: an energy-based JEPA with a physics-constrained readout

*Status: investigation plan, written 2026-12-26; nothing is implemented yet. It is a separate line of work from the surrogate roadmap in `docs/pinns.md` and doesn't depend on any model family there. The evidence behind the design choices is in [`docs/jepa_physics_readout_literature.md`](jepa_physics_readout_literature.md). A choice that rests on a cited result says so; everything else is a hypothesis to test.*

---

## 1. What this investigation is

### Question

Can a latent world model with a physics-constrained readout learn the response of this superconductor to Hamiltonian edits when the configuration is only partly observed, and stay physically consistent while doing so? The world model is a JEPA, read as an energy-based model.

### Why the answer isn't already known

The literature doc finds JEPAs working on PDE data, and the energy-based reading of JEPA formalized. A JEPA with a physics loss, however, remains unproven: the only attempt (PI-JEPA) was withdrawn. Nothing verified covers BdG systems.

### Ground truth

The `bernd` solver is the reference throughout. It treats the real-space 2D BdG Hamiltonian H(Vm) = H0 + Vm·H_mag, has 4 Nambu components per site in the basis `[p_up, p_dn, h_up, h_dn]`, and uses fixed (non-self-consistent) pairing. The investigation uses only its general interface:

- building H from a configuration;
- the impurity-site Green's-function blocks G(E + iη), with exact Dyson updates;
- the lowest states;
- the structure-level topology markers.

The plan works for whichever structures and parameter ranges the solver can already produce. It names no specific family on purpose.

### Research questions

- **Q1: Physics vs collapse.** Does a physics-energy term on the readout help, hurt, or not interact with JEPA collapse prevention (VICReg, EMA)?
- **Q2: Ambiguity in z.** When observations don't determine the configuration, can a capacity-limited latent z represent the set of consistent configurations? Can minimizing energy over z recover members of that set that the exact solver confirms?
- **Q3: Consistency.** Do decoded objects satisfy the BdG physics (resolvent identities, particle–hole symmetry, spectral positivity), and do they still do so after a sequence of edits?
- **Q4: Value.** At matched accuracy, does the JEPA beat the baselines in §2 on cost per query or on what it can answer? If it doesn't, the investigation stops at M4 (§10) and reports a negative result.

---

## 2. Answering the objections in `docs/pinns.md` §4.4

§4.4 judged an earlier JEPA proposal not worth building. The design here responds to each objection directly, not by arguing it away.

| §4.4 objection | Response in this design |
|---|---|
| The exact Dyson update already is the world model, and it is exact and cheap | **The configuration is hidden.** The model sees observations (§3.2), never H. Dyson needs H, so it becomes an *oracle upper bound*, not a competitor. This is the first of §4.4's own conditions for revisiting. |
| Given V and δV, the best predictor is a function of V + δV, so the latent is redundant | V is never given. The predictor receives only the latent of an observation plus the edit, so the latent has to carry whatever of V matters. |
| With a few-parameter family, E[Y \| z, A] can rebuild H from z | **The configuration space is high-dimensional and noisy:** random textures, positions, disorder and partial observation. The predictor class is also restricted (a fixed receptive field is one arm of the experiment), which is where §4.4 says sufficiency is meaningful. |
| LDOS can't resolve tiny splittings or read topology | **No target needs that.** Topology is never regressed. It is computed by the exact solver on the decoded configuration (§7). Observations use resolvable energy windows and broadening, and the ε/η order-of-limits caveat in `pinns.md` §1.4 sets which questions are allowed. |
| Labels are cheap | Agreed. The value test is therefore cost per *query* under partial observation, against an infer-then-simulate baseline (below), not label efficiency. |

### Mandatory baselines at matched compute

1. **Oracle:** the true configuration plus exact Dyson. This is the accuracy ceiling.
2. **Infer-then-simulate:** fit a configuration to the observation by gradient optimization through the differentiable torch stencils (`bcs_pinn.experiments.bdg`), then apply exact Dyson. This is the strongest honest competitor.
3. **Direct surrogate:** a network from observation and edit to the post-edit observation, with no latent prediction objective.
4. **Compression baselines from §4.4:** spatial truncation, SVD/PCA, and projection onto impurity space, all evaluated on held-out configurations.

---

## 3. The problem setup

### 3.1 State, edit, observation

| Object | Definition |
|---|---|
| Configuration C | The impurity field on the lattice (Vm·**S** per site, positions), plus μ and other parameters drawn from the solver's existing configuration builders |
| Edit a | A local Hamiltonian change: add, remove or move one impurity, rotate one spin, or change Vm on a region. It is applied exactly by the solver as C → C ⊕ a. |
| Observation x = O(C) | The model's only input (§3.2) |
| Transition | (x, a) → x′ = O(C ⊕ a). Edit sequences a₁…a_n give trajectories. |

The physics is static, so the "dynamics" are edit dynamics. This is the Hamiltonian-edit world model of `docs/physics_informed_green_operators.md` §8.3, with ∂_λG = G(∂_λH)G as the exact local law.

### 3.2 Observation channels

- **Main channel:** maps of the local density of states on an energy grid inside the gap,
  ρ_j(E) = −(1/π) Im Tr_particle G_jj(E + iη).
  The broadening η is fixed per dataset and kept well above the splittings that the solver results show are invisible.
- **Corruptions:** additive noise, masked spatial regions and a restricted energy window, controlled per dataset split.
- **Spin-resolved variant (optional):** spin-resolved LDOS. Without spin–orbit coupling, charge observables are invariant under a global spin rotation (`pinns.md` §3.2). So a charge-only observation determines the texture at best up to that rotation, and this channel is what breaks the degeneracy (Q2).

### 3.3 Symmetries and gauge

- **Targets and decoded quantities must be gauge invariant.** This is the solver's rule: eigenvector phases and rotations within degenerate levels are arbitrary.
- **Spin frame:** either canonicalize the global spin frame before any configuration-space comparison, or compare configurations modulo global spin rotation. Never penalize a decoded configuration for a symmetry the observation can't see.
- **Staggered gauge:** apply c → (−1)^(x+y) c on internal lattice representations, so networks learn smooth envelopes (`pinns.md` §3.3, point 4).

---

## 4. Model

```
         edit a (embedded)
               │
x ──E_θ──► s_x ──► Pred_φ(s_x, a, z) ──► ŝ_x′ ──── L_JEPA = D(ŝ_x′, sg(s_x′)) ◄── s_x′ ◄──E_ξ (EMA)── x′
                         ▲                 │
                         z (capacity-limited)
                                           ├──► Align head ─► L_align
                                           │
                                           └──► Readout Dec_ψ(ŝ, ·)
                                                  ├─ Ĉ          configuration estimate (spin-frame canonical)
                                                  ├─ Ĝ(r, E+iη) Green's-function columns on queried sites / energies
                                                  └─ ρ̂          observation re-synthesised from Ĝ
                                                        │
                                         E_phys(Ĉ, Ĝ) and E_obs(ρ̂, x′)   (exact, differentiable, label-free)
```

### 4.1 Encoder and target encoder

- **Encoder E_θ:** a lattice encoder over observation channels, with the energy grid as channels and a mask channel. Its receptive field must exceed the longest relevant decay length (`pinns.md` §3.3 point 6 gives tens of sites), so use a U-Net or spectral layers. Output: a global latent plus a coarse spatial token map.
- **Target encoder E_ξ:** an EMA copy (τ from 0.996 to 0.9999, cosine schedule) with gradients stopped.
- **Augmentations:** only exact symmetries of the observation, such as lattice reflections allowed by the open boundary geometry. Nothing that changes the physics.

### 4.2 Predictor

- **Form:** an edit-conditioned residual network on the latent, ŝ′ = s + F(s, emb(a), z). The edit is embedded through its location (a positional embedding on the token map) and its type and parameters.
- **Locality arm (for Q4 and §2):** a variant whose update is restricted to tokens within a fixed radius of the edit. This mirrors the exact locality of single-site Dyson updates (`pinns.md` §1.4).
- **Edit sequences:** rolled out by composing the predictor, with a curriculum on horizon length of 1 → 4 → 16 edits.

### 4.3 Latent variable z

- **Purpose:** carry what the observation doesn't fix. Examples are the global spin frame under charge-only LDOS, and the genuine one-to-many cases of the inverse problem.
- **Capacity limits:** low-dimensional, with noise injection and an R(z) penalty toward a prior. The literature reports that an unregularized z absorbs everything and the model ignores x.
- **Training:** amortized, through a posterior head q(z | s_x, s_x′) that exists only during training.
- **Inference:** z* = argmin_z E_total by restarted gradient descent. This is the energy-based reading of JEPA, F(x, y) = min_z E(x, y, z).

### 4.4 Physics-constrained readout

The readout turns the latent back into physical objects that the solver's own equations can check. That is how the physics constraint enters without a PINN over a continuous PDE.

- **Ĉ head:** the decoded configuration, an impurity field in the canonical spin frame. Ĉ gives Ĥ = H(Ĉ), built differentiably with the existing torch stencils (`apply_hamiltonian`, `apply_clean_torch`).
- **Ĝ head, a neural field over (r, E):** Green's-function columns Ĝ(·, j; E + iη) for queried source sites j, evaluated at sampled lattice sites r and energies E. These sample points are the collocation points.
- **Observation re-synthesis:** ρ̂ is computed from Ĝ by the same formula as the data (§3.2), so the observation check runs through the physics instead of a separate decoder.
- **Built into the architecture rather than penalized:** the staggered gauge, and particle–hole structure wherever the existing code's convention lets it be built in.

---

## 5. Energy and losses

```
E_total = L_JEPA
        + λ_var L_var + λ_cov L_cov + λ_tmp L_tmp + λ_inv L_inv      (anti-collapse; all kept)
        + λ_align L_align
        + λ_obs  E_obs                                               (observation consistency)
        + λ_phys(t) E_phys                                            (ramped)
        + λ_z R(z)
```

### 5.1 JEPA and anti-collapse

- **L_JEPA:** smooth-L1 between the layer-normalized ŝ_x′ and sg(s_x′).
- **Keep every anti-collapse term:**
  - variance;
  - covariance;
  - temporal similarity along edit sequences;
  - inverse dynamics, i.e. predicting a from (s_x, s_x′).

  In EB-JEPA, removing any one of these collapsed planning (97% → 47%, 46%, 61% and 1% respectively). Physics is not relied on to prevent collapse.
- **Starting VICReg weights:** λ = 2, μ = 40, ν = 2, as used on The Well.

### 5.2 Physics energy E_phys (exact, label-free)

All terms are sparse matrix–vector products with Ĥ. They are evaluated at sampled (r, E, j) collocation points.

| Term | Definition | Why |
|---|---|---|
| **Resolvent residual** | ‖((E + iη) − Ĥ) Ĝ(·, j) − e_j‖² | The defining equation of G. For η > 0 it is well conditioned (‖(z − H)⁻¹‖ ≤ 1/η), unlike the interior eigenproblem flagged in `pinns.md` §3.3. |
| **Particle–hole** | Ĝ against its particle–hole image, with the convention taken from the solver | Exact BdG symmetry. Build it in where possible. |
| **Spectral positivity** | Penalty on positive eigenvalues of Im Ĝ_jj | −Im G_jj(E + iη) is positive semidefinite |
| **Edit consistency** | Ĝ after the edit against the Dyson update of Ĝ before it, using the decoded Ĝ and the known local edit a | The exact edit law. It ties the predictor to the physics across transitions (Q3). |

### 5.3 Observation energy E_obs

E_obs = ‖ρ̂ − x′‖² on unmasked entries, with noise-aware weights.

**Trivial-minimum warning:** Ĉ = 0 (the clean substrate) with its exact Ĝ has E_phys = 0. The physics energy can't tell configurations apart; only E_obs can. So E_phys is never used without E_obs. Ablation A3 measures whether the readout drifts toward the clean solution.

### 5.4 Collocation sampling

- **Sites r:** half uniform, half importance-sampled near impurities and edits.
- **Energies E:** concentrated in the gap.
- **Source sites j:** drawn from impurity sites and edit sites.
- **Adaptive weighting:** increase the weight where the residual is largest (residual-adaptive refinement), with a cap so a few points can't dominate.

### 5.5 Gradient routing

| Loss | → Dec_ψ | → Pred_φ | → E_θ | → E_ξ |
|---|---|---|---|---|
| L_JEPA, anti-collapse, L_align | — | ✓ | ✓ | ✗ (EMA) |
| E_obs | ✓ | ✓ | ×0.1 | ✗ |
| E_phys | ✓ | ✓ | ×β, ablated over {0, 0.1, 1} | ✗ |
| R(z) | — | z path | — | ✗ |

- **Encoder damping:** full physics gradients into the encoder risk turning it into an autoencoder. β is the main experimental knob for Q1.
- **Physics weight schedule:** λ_phys(t) stays at 0 through stage S1, then ramps up. PiDo reports that physics losses on latent dynamics need this kind of care.

---

## 6. Data

- **Configurations:** from the solver's existing builders and dataset pipeline, widened only along generic axes: impurity count, positional disorder, spin-direction noise, Vm and μ. Use the solver's sanity markers to exclude configurations too close to the lattice edges.
- **Edits:** sampled local edits, plus sequences of up to 16.
- **Observations:** for each configuration and edit, compute G blocks on the energy grid with `greens_block`, then the LDOS. Do the same for the post-edit configuration via exact Dyson. The timings in `pinns.md` §1.2 put this at well under a second per sample at 40×40.
- **Held-out splits:**
  - unseen edit types;
  - longer edit sequences;
  - larger impurity counts;
  - a held-out strip of (Vm, μ);
  - one lattice size larger than training, as the transfer test.
- **Storage:** HDF5 under `results/datasets/` (already gitignored), with a versioned schema documented in the writer's docstring, following the solver's convention.

**Environment:** `bernd` is local-only and gitignored, so data generation and every solver comparison run on the user's machine (env `pinn-ml-py3.12`).

---

## 7. Inference modes

1. **Edit prediction:** x, a → ŝ′ → decoded Ĉ′ and Ĝ′ and the re-synthesised observation.
2. **Configuration inference:** z* and Ĉ from argmin_z E_total, with restarts. Every recovered Ĉ is checked by running the exact solver on it.
3. **Topology of a decoded configuration:** computed by the exact solver's markers on Ĉ. It is never regressed, because the literature doc reports that scalar-observable readouts are fragile and topology labels must describe the actual structure (`pinns.md` §1.3).
4. **Edit planning (later):** choose edit sequences by MPPI or CEM over latent rollouts, which EB-JEPA validated on toy tasks. Every plan is verified with the exact solver before any claim is made.

---

## 8. Evaluation

### 8.1 Representation health

- Effective rank and per-dimension std of the latent, with an alarm below 0.3·d.
- Linear probes on the frozen latent: impurity count, Vm, and whether the solver's markers call the structure topological.

### 8.2 Physical consistency (Q3)

- **Decoded-object physics:**
  - resolvent residual;
  - particle–hole error;
  - spectral-positivity violations;
  - edit-consistency error.

  Report them as a function of how many edits have been rolled out.
- **Solution error vs residual:** Ĝ compared with the exact G on Ĉ and on the true C. These are separate from the residual numbers, because a small residual doesn't guarantee a small solution error (`docs/physics_informed_green_operators.md` §7.1).

### 8.3 Ambiguity (Q2)

- **Charge-only LDOS:** restarted z-searches should return configurations that differ by global spin rotations and fit the observation equally well. Once the spin-resolved channel is added, they should collapse to a single configuration.
- **Genuine ambiguity:** for observations several configurations fit, count the distinct Ĉ found, the fraction confirmed by the exact solver, and how they spread.
- **z capacity:** z must not encode what the observation already determines. Check this with mutual-information probes.

### 8.4 Value (Q4)

- Accuracy against cost per query (wall-clock on the same machine) for the JEPA and the baselines in §2.
- Separate curves for single edits and for edit sequences, and for in-distribution and held-out splits.

### 8.5 Ablations

| ID | Change | Question |
|---|---|---|
| A0 | λ_phys = 0 | Does physics help at all? (Q1) |
| A1 | β ∈ {0, 0.1, 1} | Physics vs. collapse interaction (Q1) |
| A2 | Remove each anti-collapse term in turn, with physics on | Can physics substitute for any of them? |
| A3 | E_phys without E_obs, and the reverse | Trivial clean-substrate minimum |
| A4 | Frozen-latent probe readout vs joint training vs no alignment | Literature reports frozen probes are fragile and alignment is needed |
| A5 | Global predictor vs locality-restricted predictor | The §4.4 sufficiency argument |
| A6 | No z / unregularized z / regularized z | Ambiguity handling (Q2) |
| A7 | JEPA objective vs a reconstruction autoencoder with the same readout | Does latent prediction earn its place? |
| A8 | Uniform vs adaptive collocation | Residual concentration |

Report each configuration as mean ± std over 3 seeds, scored against the exact solver.

---

## 9. Code placement (follows `AGENTS.md`)

```
src/bcs_pinn/experiments/jepa/
├── __main__.py      # python -m bcs_pinn.experiments.jepa --out results/runs/jepa
├── run.py           # stage orchestration
├── data.py          # configurations, edits, observations (uses cases.py / bernd)
├── encoder.py       # one primary class per module
├── predictor.py
├── latent.py        # z prior, posterior head, z-search
├── readout.py       # Ĉ and Ĝ heads, observation re-synthesis
├── energy.py        # E_phys, E_obs (reuses bcs_pinn.experiments.bdg stencils)
├── regularizers.py  # VICReg, temporal, inverse dynamics
├── baselines.py     # infer-then-simulate, direct surrogate, compression baselines
└── evaluate.py
tests/experiments/jepa/test_<module>.py   # mirrored, pytest only
```

- Python 3.12, Google-style docstrings, mypy-clean, Ruff.
- No new dependencies beyond what the experiments already use (torch, scipy, h5py).
- Atomic commits per verified unit.

---

## 10. Stages and milestones

| # | Stage | Done when | Go / no-go |
|---|---|---|---|
| M1 | Physics energy and oracle | E_phys evaluates to ~0 on exact G for random configurations and grows under perturbation. The Dyson edit-consistency check passes to solver precision. Tests are green. | — |
| M2 | Data | Observation and edit datasets with held-out splits are generated and versioned | — |
| M3 | Baselines | Infer-then-simulate, direct-surrogate and compression baselines are scored on accuracy and cost | Gives the bar to beat |
| M4 | JEPA without physics (A0) | No collapse. Edit prediction is compared with the baselines. | **Stop** if the JEPA is beaten by the direct surrogate at matched budget and isn't competitive with infer-then-simulate on cost. Write up the negative result. |
| M5 | Physics-constrained readout | E_phys ramped in. Ablations A1–A4 done, answering Q1 and Q3. | — |
| M6 | Ambiguity and z | §8.3 tests answer Q2 | — |
| M7 | Sequences and transfer | Rollouts over 16 edits plus the larger-lattice transfer. Q4 answered with final curves. | — |
| M8 | Write-up | Q1–Q4 answered, negative results included | — |

M1 and M3 involve no ML risk and should be done first. M3 sets the standard for every later claim.

---

## 11. Risks

| Risk | Signal | Mitigation |
|---|---|---|
| Latent collapse | Rank drops, dimension std → 0 | Keep all regularizers; lower β; slow the EMA schedule |
| Physics turns the model into an autoencoder | L_JEPA stalls while E_obs → 0 | Delay the λ_phys ramp; set β → 0 |
| Readout drifts to the clean substrate | Ĉ → 0 while E_phys → 0 | E_obs is always on (A3); oversample configurations with many impurities |
| z absorbs everything | Predictions ignore x | Lower dim(z); raise λ_z; MI probes |
| Infer-then-simulate is simply better | M4 comparison | Accept it. That is a valid result and the go/no-go gate exists for this case. |
| Observations can't carry the question | Decoded quantities insensitive to tiny splittings | Ask only resolvable questions; respect the order-of-limits caveat in `pinns.md` §1.4 |
| Sign or basis convention errors | M1 tests fail | Take every convention from the solver and the existing stencils; never re-derive them |

---

## 12. First steps

1. Write `energy.py` using the existing torch stencils. Add tests showing that E_phys vanishes on exact G from `greens_block` and that the Dyson edit-consistency term matches the solver. **Milestone M1.**
2. Write `data.py`: configurations, edits and LDOS observations, with a small 40×40 dataset. **Milestone M2.**
3. Write `baselines.py`, starting with infer-then-simulate. **Milestone M3.**
4. Only then the encoder, predictor and readout, beginning with the M4 run without physics.
