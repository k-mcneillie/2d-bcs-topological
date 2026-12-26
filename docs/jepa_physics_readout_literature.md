# Physics-constrained JEPAs for 2D topological superconductors: literature review

*Compiled 2026-12-26 from two deep-research runs. Each run searched the web, fetched sources and had every claim checked by three adversarial verifiers. A claim was dropped if at least two of the three refuted it.*

## Question

What is the state of the art, through 2026, on combining Joint-Embedding Predictive Architectures with physics-informed constraints? The architecture in mind is a latent JEPA predictor with a physics-constrained readout or PINN-style collocation head. It treats the JEPA as an energy-based model:

```
E(x, y, z) = D(s_y, Pred(s_x, a, z))
```

The target application is 2D BCS and topological superconductors: BdG Hamiltonians, gap-equation self-consistency, Ginzburg–Landau and TDGL, chiral p+ip, and Chern-number prediction.

## Summary

- **JEPAs on PDE data:** JEPA-style latent prediction works on PDE data and beats pixel reconstruction at estimating physical parameters.
- **Rollouts:** JEPA latents alone don't give accurate field rollouts. PDE-JEPA needed explicit latent-trajectory alignment and a structured latent ODE.
- **Energy-based view:** JEPA is formally a latent-variable energy-based model. Inference-time energy minimization has been shown for planning, including on 2D Navier–Stokes, but not for physics inverse problems.
- **Collapse:** collapse prevention depends on several self-supervised regularizers working together. No surveyed physics JEPA relies on a physics loss to prevent collapse.
- **JEPA with a physics loss:** this is largely unproven. The only direct attempt (PI-JEPA) was withdrawn, and its ablation claims failed verification.
- **Superconductivity:** the only verified neural Ginzburg–Landau work is GLENN, which minimizes the GL energy directly. **No verified source covers** BdG self-consistency, Chern-number or topological classification, TDGL neural solvers, chiral p+ip, or behaviour near gap closing. Applying a physics-constrained JEPA to topological superconductors is untested.

## Findings

Confidence reflects the verifier vote together with the quality of the source.

### 1. JEPAs and latent world models for PDEs

**JEPA latents beat pixel reconstruction at physical-parameter estimation** *(medium confidence)*
- **Setup:** frozen encoders with attentive probes on three systems from The Well.
- **Results:** compared with VideoMAE, JEPA cut MSE by 51% on active matter (0.079 vs 0.160), 43% on shear flow (0.38 vs 0.67) and 28% on Rayleigh–Bénard (0.13 vs 0.18).
- **Caveat:** the physics-biased operator meta-learner DISCO still beat JEPA on all three systems, and the two were not compared under controlled conditions.
- **Source:** [arXiv:2603.13227](https://arxiv.org/abs/2603.13227). Workshop-level, small models, no error bars.

**Predictive latents alone don't give accurate rollouts** *(medium)*
- **Observation:** PDE-JEPA reports that JEPA latents "preserve rich physical information" but don't ensure accurate field evolution.
- **Fix:**
  - a *geometry projector* that aligns latent trajectory geometry with the geometry of the physical fields;
  - a structured latent ODE, `dq/dt = F_evo(q) + F_par(q, ξ)`.

  This is a structural inductive bias, not a PINN or collocation loss.
- **Results:** +33.4% in-distribution and +51.4% when extrapolating, across 9 PDE benchmarks.
- **Source:** [arXiv:2609.34715](https://arxiv.org/abs/2609.34715). Single preprint, gains not independently replicated.

**Neural-operator pretraining helps unevenly** *(medium)*
- How much pretraining helps depends strongly on the model and dataset.
- It helps most when data is scarce or the downstream task resembles the pretraining data.
- **Source:** [arXiv:2406.08473](https://arxiv.org/abs/2406.08473). 2024, so possibly dated.

### 2. Physics losses on latent models, and how they interact with collapse prevention

**Current physics JEPAs prevent collapse with standard self-supervised regularizers** *(high)*
- **The Well study:** VICReg (λ=2, μ=40, ν=2), with no EMA target and no physics loss.
- **PDE-JEPA:** masked-latent prediction with an EMA target encoder.
- **Sources:** [2603.13227](https://arxiv.org/abs/2603.13227), [2609.34715](https://arxiv.org/abs/2609.34715).

**PI-JEPA is the only direct JEPA with a PDE residual, and it was withdrawn** *(low)*
- **Design:** masked latent prediction plus a PDE residual for each sub-operator. A bank of predictors has one physics-constrained latent module per Lie–Trotter split step (pressure, saturation transport, reaction). It trains without completed PDE solves.
- **Status:** withdrawn on 2026-06-04 ("Substantial Revision Required").
- **Unsupported:** its ablation claims, covered in Refuted claims below.
- **Source:** [arXiv:2604.01349](https://arxiv.org/abs/2604.01349).

**PiDo/PIDO is the closest working precedent for a physics-constrained decoder on a latent predictor** *(high; first run)*
- **Design:**
  - auto-decodes PDE solutions into latent codes, with no encoder;
  - evolves the codes with a Neural ODE conditioned on the PDE coefficients;
  - applies PINN residual losses through a decoder that works at any coordinate and supports autodiff.
- **Key lesson:** physics losses on latent dynamics are hard to optimize. The authors fix this with *Latent Dynamics Smoothing* (for stability) and *Latent Dynamics Alignment* (for extrapolation).
- **Limits:** not a JEPA (no latent prediction loss, no EMA, no energy-based framing). Its regularizers address smoothness, not collapse. Benchmarks are 1D equations and 2D Navier–Stokes only.
- **Source:** [arXiv:2411.19125](https://arxiv.org/abs/2411.19125) (IEEE TNNLS 2025).

### 3. The energy-based view of JEPA and inference over z

**JEPA is a latent-variable energy-based model** *(high)*
- **Free energy:** `F(x,y) = min_z E(x,y,z)`, or the soft-min `−(1/β) log ∫ exp(−βE) dz`.
- **Prediction:** `argmin_y F`.
- This is the formal basis for optimizing z at inference time, for example to choose among degenerate solutions.
- **EB-JEPA:** Meta's library writes image, video and action-conditioned JEPAs as `E(x,x',a) = L_pred(g(f(x), q(a)), f(x'))`. This matches `D(s_y, Pred(s_x,a))`, but there is no explicit z. Practical JEPAs use deterministic predictors.
- **Sources:** [arXiv:2306.02572](https://arxiv.org/abs/2306.02572), [arXiv:2602.03604](https://arxiv.org/abs/2602.03604).

**Inference-time energy minimization is shown for planning, not for physics inverse problems** *(medium)*
- **EB-JEPA planning on Two Rooms:** MPPI 97±2%, CEM 96±2%, and 89±2% when the cost uses only the last state.
- **2D Navier–Stokes:** an action-conditioned ViT JEPA, trained offline without reward, is frozen and then controlled with MPPI. The MPPI cost is either a latent L2 distance or a physical observable.
- **Sources:** [2602.03604](https://arxiv.org/abs/2602.03604), [2607.21644](https://arxiv.org/abs/2607.21644) (arXiv ID not directly confirmed).

**Readouts of physical observables are fragile** *(medium)*
- **Finding:** in the Navier–Stokes work, the latent kinetic-energy probe is brittle to measurement noise and missing pixels.
- **Authors' condition:** objectives based on an observable only work when that observable determines the state uniquely.
- **Inference (not in the paper):** |Δ| or a Chern number may fail that condition in the same way.
- **Source:** [2607.21644](https://arxiv.org/abs/2607.21644).

**Probabilistic JEPA variants offer a route to physics priors, but it is unvalidated** *(low)*
- **VJEPA:** a variational predictive distribution over future latents, with claimed proofs of collapse avoidance. This is not Meta's V-JEPA.
- **BJEPA:** a learned dynamics expert combined with a prior expert as a Product of Experts. The paper says this can satisfy physics constraints, but there is no demonstration.
- **Source:** [arXiv:2601.14354](https://arxiv.org/abs/2601.14354). Single author, not peer reviewed.

### 4. ML for superconductivity

**GLENN minimizes the Ginzburg–Landau energy instead of fitting residuals at collocation points** *(medium)*
- **Method:** an unsupervised deep-Ritz-type network inside a finite-element strategy minimizes the GL energy functional directly.
- **Inputs and use:** κ is an input; the network either solves on its own or supplies initial guesses for a classical FE minimizer.
- **Relevance:** energy as the loss fits the JEPA energy-based framing naturally. Nobody has combined the two yet.
- **Source:** [arXiv:2603.19096](https://arxiv.org/abs/2603.19096).

**ASPEN solves stiff complex GL with a PINN using learnable Fourier features** *(medium; first run)*
- **Result:** a plain PINN diverges into non-physical oscillations; ASPEN reaches a median physics residual of 5.10e-3.
- **Physical consistency:** it reproduces free-energy relaxation and domain-wall stability.
- **Limits:** no gauge field (so not superconducting TDGL), no latent model, one benchmark.
- **Sources:** [arXiv:2512.03290](https://arxiv.org/abs/2512.03290); MLCSE vol. 2, art. 11 (2026).

### 5. Failure modes

**Collapse is the central failure mode and needs several regularizers at once** *(high)*
- **Why:** models trained only on embedding distance tend toward constant encoders and a flat energy.
- **EB-JEPA ablation:** removing a single regularizer drops planning success from 97% to:

  | Regularizer removed | Planning success |
  |---|---|
  | Variance | 47% |
  | Covariance | 46% |
  | Temporal similarity | 61% |
  | Inverse dynamics | 1% |

- **Theory:** linearizing gradient flow at the collapsed fixed point gives a per-mode stability ratio μᵢ = γᵢ/σᵢ, which splits into a data term and a predictor term. The number of unstable modes tracks the rank of representation that can emerge. This holds only under approximate spectral decoupling and early in training.
- **Limit:** none of these results has been validated on physics data.
- **Sources:** [2306.02572](https://arxiv.org/abs/2306.02572), [2602.03604](https://arxiv.org/abs/2602.03604), [arXiv:2610.02344](https://arxiv.org/abs/2610.02344).

**The capacity of z must be limited** *(medium)*
- Unless z is regularized (with R(z)), all predictive information flows into z and the model ignores x.
- **Extrapolation, not shown in any source:** this matters directly for encoding U(1) phase or p+ip/p−ip chirality in z.
- **Source:** [2306.02572](https://arxiv.org/abs/2306.02572).

## Refuted claims (do not rely on)

| Claim | Vote | Source |
|---|---|---|
| PI-JEPA ablation: removing the PDE-residual loss improved performance by about 8.1%, suggesting naive collocation losses are neutral or harmful | 1–2 | [2604.01349](https://arxiv.org/abs/2604.01349) |
| PI-JEPA ablation: VICReg (+17.7%) and operator splitting (+16%) are the essential components; the physics residual is neutral | 1–2 | [2604.01349](https://arxiv.org/abs/2604.01349) |
| Predictor scaling, masking ratio and EMA all act on the same stability ratio μ | 1–2 | [2610.02344](https://arxiv.org/abs/2610.02344) |
| A linear kinetic-energy probe on frozen JEPA latents reaches R²=0.989, so a physics readout can be bolted on with no change to the model | 1–2 | [2607.21644](https://arxiv.org/abs/2607.21644) |
| PiDo's latents transfer to inverse problems | 0–3 | [2411.19125](https://arxiv.org/abs/2411.19125) |

## Implications for the design

These follow from the findings; they are design judgements, not results from any source.

1. **Use an energy functional as the physics term, not a residual.** The BdG or GL free energy fits the JEPA energy-based model directly (`E_total = D(s_y, Pred) + λ·F_phys(Dec(Pred))`). It follows GLENN rather than PI-JEPA's residuals, which remain unproven.
2. **Don't count on physics to prevent collapse.** Keep the full set of variance, covariance and temporal regularizers, and track latent rank and per-dimension std. Trivial physics minima (Δ = 0) make this worse.
3. **Align the latent with the physical fields before the readout.** PDE-JEPA and PiDo both needed explicit latent alignment or smoothing. A probe on a frozen latent is likely too fragile.
4. **Use Fourier-feature coordinate inputs in the decoder.** ASPEN shows they handle stiff GL-type terms. In k-space, use integer frequencies so the decoder is periodic over the Brillouin zone.
5. **Limit the capacity of z** if z is meant to carry chirality or U(1) phase. Then test the claim directly: with s_x fixed, moving z should flip the Chern number computed from the decoded state.
6. **Don't use a scalar observable (|Δ|, Chern number) as the only planning or inverse objective.** It may not determine the state uniquely.
7. **Check physical consistency, not just pointwise error.** For example, check that free energy decreases monotonically under gradient-flow GL/TDGL.

## Open questions

- Does adding a PDE residual or an energy-functional term (GL energy, BdG gap-equation residual) to a JEPA objective help, hurt, or interact with VICReg or EMA collapse prevention?
- Can a regularized z represent degenerate ground states (U(1) phase, p+ip vs p−ip) without either absorbing all the information or collapsing?
- How do latent predictors and physics decoders behave at gap closing and at topological transitions, where the physics is stiff and the Chern number changes discontinuously?
- Is there work on learning BdG self-consistency or classifying topological invariants with self-supervised latent world models? A targeted search of cond-mat.supr-con and cond-mat.mes-hall is still needed.

## Caveats

- **Source quality:** nearly all sources are 2026 arXiv preprints that are not peer reviewed, often single-author or workshop-level. PI-JEPA was withdrawn.
- **Verification limits:** some verifiers relied on indexed abstracts rather than full text (2306.02572, 2601.14354, 2607.21644, 2603.19096, and 2603.13227 in part). The arXiv ID 2607.21644 is unconfirmed.
- **Generality:** the collapse and planning results come from toy navigation, image, or single 2D fluid settings, not condensed-matter systems.
- **Coverage gaps:** nothing verified covers BdG, Chern numbers, TDGL, p+ip, or gap-closing stiffness.
- **Time-sensitivity:** the sources run from January to October 2026, and the field changes monthly.

## Sources

| arXiv | Topic |
|---|---|
| [2306.02572](https://arxiv.org/abs/2306.02572) | JEPA as a latent-variable energy-based model; collapse; regularizing z |
| [2406.08473](https://arxiv.org/abs/2406.08473) | Neural-operator pretraining comparison |
| [2411.19125](https://arxiv.org/abs/2411.19125) | PiDo/PIDO: physics-informed latent dynamics with an autodiff decoder |
| [2512.03290](https://arxiv.org/abs/2512.03290) | ASPEN: Fourier-feature PINN for complex Ginzburg–Landau |
| [2601.14354](https://arxiv.org/abs/2601.14354) | VJEPA / BJEPA: probabilistic JEPA |
| [2602.03604](https://arxiv.org/abs/2602.03604) | EB-JEPA: energy-based JEPA library, planning, regularizer ablations |
| [2603.13227](https://arxiv.org/abs/2603.13227) | JEPA vs VideoMAE vs DISCO on The Well |
| [2603.19096](https://arxiv.org/abs/2603.19096) | GLENN: deep-Ritz Ginzburg–Landau energy minimization |
| [2604.01349](https://arxiv.org/abs/2604.01349) | PI-JEPA (withdrawn) |
| [2607.21644](https://arxiv.org/abs/2607.21644) | Action-conditioned JEPA control of 2D Navier–Stokes |
| [2609.34715](https://arxiv.org/abs/2609.34715) | PDE-JEPA: geometry projector and latent ODE |
| [2610.02344](https://arxiv.org/abs/2610.02344) | Drive-vs-decay theory of JEPA collapse |
