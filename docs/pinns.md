# Neural models for the 2D superconductor with magnetic impurities

Status: planning document, consolidated 2026-11-25, updated 2026-11-27 (impurity-block Green's functions, section 4.4 on latent world models). It combines the original surrogate plan, the prior 1D Kitaev-chain work, the results of the `bernd.topology` runs, and an assessment of which model families are worth building. No 2D model has been trained yet.

Physics references: C. J. F. Carroll and B. Braunecker, PRB 104, 245133 (Part I, continuum description, arXiv:1709.06093) and 245134 (Part II, topological classification, arXiv:2108.05768); B. Braunecker and P. Simon, PRL 111, 147202 (2013) and PRB 92, 241410(R) (2015) on self-organised helical order.

---

## 1. Starting point

### 1.1 Prior work: label-free SIREN for the Kitaev chain

- A compact SIREN (~11,000 parameters) maps the chemical potential to the lowest non-negative BdG energy and eigenvector across the topological transition.
- One semi-supervised and three label-free models were compared under one protocol: five seeds, a shared AdamW → L-BFGS schedule, scored against exact diagonalisation.
- Physical constraints were moved step by step from loss penalties into the architecture, and finally into the choice of basis.
- **Identifiability result.** The particle-hole penalty in the baseline loss is identical to the variance term in value and gradient. In the Nambu basis the trained output lies in the two-dimensional near-zero Majorana subspace, ψ(θ) = cos θ ψ₊ + sin θ ψ₋. The loss is independent of θ, apart from a term over a thousand times smaller than the training residual across most of the topological phase. So θ-independent quantities (energy, edge weight) are learned accurately, but the eigenvector is not: different seeds settle at different angles.
- **Fix.** In the Majorana (chiral) basis, the network outputs the two Majorana end modes as the uniquely determined singular vectors of an N × N matrix and assembles the eigenvector in closed form. With the same network and a two-term loss without tunable weights, the median per-site density error in the topological phase fell 100–270× against all three Nambu-basis models (including the one trained on 700 exact solutions), and all five seeds converged to the same state.
- **Operators.** Label-free DeepONet and FNO models over chain length and pairing were started. Early single-seed results generalise to unseen lengths within the training range.

The general lesson for 2D: what a label-free loss can identify is set by the symmetry and the basis, not by the network.

### 1.2 The exact solver and its costs

| Computation | Size | Cost |
|---|---|---|
| Lowest 12 levels, sparse shift-invert | 40×40 (6,400 × 6,400) | ~0.15 s |
| Same | 200×51 (40,800 × 40,800) | ~5 s |
| Full spectrum and observables (dense) | 40×40 | 10–75 s |
| Infinite-chain classification (ribbon Z2 + gap) | 244 × 244 per k_x | ~0.5 s per (pitch, Vm) |
| Closed-chain Majorana number (π-flux parity) | 40×40, two dense solves | ~90 s per Vm |
| Retarded G(E + iη) on the impurity sites, sparse LU (`bernd.spectrum.greens`) | 40×40, 20 sites | ~0.13 s per energy |
| Same | 200×51, 150 sites (600 × 600 block) | ~5.5 s per energy |
| Exact Dyson update of that block for a perturbation on the impurity sites | 600 × 600 | ~15 ms per energy, error ~10⁻¹⁴ |

A surrogate has to beat these numbers, or do something the solver cannot (differentiate, or reach much larger systems).

### 1.3 Physics results that constrain any model (bernd.topology, 2026-11-25)

- **Critical strength.** The optimal helix (k_m = k_F) becomes topological at V̂m = (4tΔ)^½ = 0.632t, reproducing Part II, with a topological gap of up to ~0.09t near Vm ≈ 1.6. The (k_m, Vm) phase diagram reproduces Part II, Fig. 4.
- **Ferromagnetic chains are gapless.** Above 0.632t, an FM chain's band closes at finite k_x and never reopens (Part I). Its Pfaffian still flips near 1.2–1.6t, so **a Pfaffian sign alone is not a valid label**. This also explains the dissertation's open question of why FM chains show no pinned zero modes.
- **Majorana decay length.** Fitting the splitting against chain length gives ξ_M ≈ 12 sites at Vm = 1.6. The profile decay length varies from 5 to 17 sites with Vm.
- **Chain length.** 20-site chains never isolate Majoranas (E₀ ≈ 0.05Δ). A 150-site helix on 200×51 reaches E₀ ≈ 10⁻⁸–10⁻⁶ Δ, with E₁ ≈ 0.9Δ, Majorana polarisation 1.0 and end weight 0.99.
- **Structures differ from their reference chain.** The 80-site helix ring has a closed-chain Majorana number of −1 only for Vm ≈ 1.0–3.5, while the straight chain with the same pitch is topological for ≈ 0.8–4.9. Labels must describe the actual structure.
- **Part II's strips.** H_top(y) away from the chain shows alternating strips, including nontrivial strips where the chain itself is still trivial, and they close up at large y.

### 1.4 Green's-function results (bernd.spectrum.greens, 2026-11-27)

- **Propagation along the chain.** At E = 0.02t and Vm = 1.6 (150 sites on 200×51), the gauge-invariant 4×4 block norm |G_c,c+r| from the chain centre decays with a length of about 14 sites for the helix, consistent with ξ_M. For the gapless FM chain it stays between 1.0 and 0.46 out to r = 60, so FM chains do not compress spatially.
- **The end-to-end Majorana coupling is set by ε.** For a split pair, the two poles at ±ε give G_LR(z) = iε/(z² − ε²), so at E = 0, |G_LR|/|G_LL| = ε/η. Measured on a 60-site helix on 100×41 (ε = 1.6×10⁻⁴t): |G_1N|/|G_11| = 81, 9.97, 1.000, 0.100, 0.0115 for ε/η = 100 down to 0.01. The non-local term is large only when the split poles are resolved (η < ε). Since ε ~ e^(−L/ξ_M), it vanishes for long chains at any fixed resolution: the presence of Majoranas does not imply a large non-local retarded G. The order of the limits (L → ∞, E → 0, η → 0) matters for any label or input built from G or the LDOS.
- **Not yet checked in 2D.** The static charge susceptibility ∂n_j/∂μ_i should carry a Majorana channel between the chain ends of order ε. That channel needs one bulk propagator (Majorana fermion plus one bulk quasiparticle), whereas ordinary response needs two, so it decays at half the rate. Confirm this with a trivial control at matched gap before using it as a signature.
- **Locality of single-site responses.** For a perturbation on one site i, the exact update δG_jj = G_ji T_i G_ij needs only G_ii, G_ij and G_ji. Truncating G to a range r is therefore exact within r and zero beyond. The "range needed to predict a response" is just the decay length of the response kernel. Truncation becomes a non-trivial test only for extended perturbations, off-diagonal observables, or sequences of perturbations.

---

## 2. When a surrogate earns its place

A textbook PINN represents one solution ψ(x, y) as a network trained on a continuous residual and is retrained for each new configuration. Here the problem is a discrete sparse eigenproblem that the exact solver handles in under a second at 40×40, so a per-configuration network would be slower and less accurate.

A model earns its place only through one of these:

1. **Scale:** systems where exact methods become infeasible (dense observables beyond ~60×60; 2D islands; long or many chains).
2. **Volume:** scans over very many configurations, amortised over one trained operator.
3. **Differentiability:** gradients with respect to impurity positions and spins, for inverse design.
4. **Insight:** a model whose structure tests a physical claim (sections 4.3 and 5).

---

## 3. Extending the Kitaev work to 2D: label-free wavefunctions for arbitrary impurity configurations

### 3.1 Verdict

**Good idea if scoped as label-free operator learning with the basis fixed by symmetry, grown in stages. Bad idea as stated** ("any configuration") if that means a per-configuration coordinate network over the whole 2D lattice:

- That would be slower than the 0.15 s shift-invert solve.
- It would meet three problems that did not exist in 1D (3.3): an interior, ill-conditioned eigenproblem, a varying number of zero modes, and a gauge angle that symmetry no longer fixes for non-coplanar textures.

### 3.2 What transfers from the Kitaev chain

The Kitaev chain is in symmetry class BDI: it has a chiral symmetry, which is what made the Majorana-basis SVD construction unique. The 2D model has the same structure for a large and physically central family of textures:

- **Coplanar textures are class BDI.** With no spin-orbit coupling, spin-independent hopping and real Δ, a global spin rotation takes any coplanar texture (FM, AFM, planar helix, any texture in one plane) to the xz plane, where the real-space Hamiltonian is real. Time reversal T = K is then a symmetry, and with particle-hole symmetry it gives the chiral symmetry S = τ_x.
- **The SVD construction carries over exactly.** In the chiral basis (particle ± hole)/√2, H = [[0, B], [Bᵀ, 0]] with B a real 2N × 2N matrix (sites × spin). The near-zero modes are the smallest singular vectors of B, one per chiral sector, as in the Kitaev chain.
- **Checked numerically** (70×21 lattice, 60-site planar helix, Vm = 1.6): Im H ≤ 2×10⁻¹⁶, both diagonal blocks are exactly zero in the chiral basis, and the smallest singular value of B equals E₀ = 5.2×10⁻⁴.
- **Consequences.** The architecture can output the two Majoranas separately, with no free angle. The right 1D invariant for coplanar chains is a Z winding number, which can protect several Majoranas per end; the Z2 computed by `bernd.topology` is its parity. The literature on planar Shiba chains discusses this chiral symmetry (arXiv:1510.08308).

### 3.3 What is new and harder in 2D

1. **Interior eigenproblem.** The wanted states sit at E ≈ 0 inside a spectrum spanning about ±8t. Label-free losses must use the folded spectrum (BᵀB or H², eigenvalues E²), where convergence scales with (E₁² − E₀²)/E_max² ≈ (0.09²)/64 ≈ 10⁻⁴. The Kitaev chain hid this because N was small. Options:
   - precondition with a cheap approximate inverse;
   - let the network propose a small subspace and finish with an exact Rayleigh–Ritz step on it;
   - use a few labels (semi-supervised), which are cheap at 40×40.
2. **Varying number of zero modes.** One chain gives one Majorana pair. Several chains, crosses, cut rings with corners, or a winding number above 1 give more, and the trivial phase gives none. A fixed two-output head fails. Use a k-dimensional subspace output with a loss invariant to rotations inside the subspace (trace of the Rayleigh quotient, or a projector residual), and report subspace quantities, mirroring the degenerate-group averaging in the solver.
3. **Non-coplanar textures are class D.** Conical spirals, noise in the spin directions and 2D textures make H complex (|Im H| up to 0.62 for a conical helix). There is no chiral symmetry, so the 2D gauge angle inside the near-zero pair returns. It must be fixed by a localisation criterion (e.g. maximally separated or maximally localised Majoranas, using the Majorana polarisation per region), not by the basis.
4. **Oscillations and the hopping sign.** With the repo's +t hopping the Fermi surface sits at (π, π), so every state carries a (−1)^(x+y) stagger on top of 2k_F Friedel oscillations. Apply the gauge c → (−1)^(x+y) c (equivalent to −t hopping) to the representation, so the network learns smooth envelopes. This is the same lesson as the Kitaev basis choice.
5. **No 1D reduction.** Part II proves that the transverse coordinate cannot be traced out unless the wavefunction factorises. So the output must be the full multi-component 2D field near the chain, not a 1D profile.
6. **Receptive field.** Majoranas decay over ξ_M ≈ 5–17 sites and bulk subgap tails over the coherence length ~v_F/Δ ≈ 12 sites. A convolutional or graph operator needs a receptive field of several tens of sites, or spectral (FNO) layers.

### 3.4 Proposed design

- **Inputs:** impurity field maps plus μ, Δ and lattice boundary weights. To respect the global spin-rotation symmetry, either rotate each sample to a canonical frame (the spiral plane to xz) or use relative-angle features. The dataset's raw (Vm·Sx, Vm·Sy, Vm·Sz) channels are not invariant.
- **Operator:** an FNO or U-Net/graph network over the lattice, conditioned on the configuration (reusing the DeepONet and FNO code from the Kitaev work), with outputs in the staggered gauge.
- **Outputs:**
  - BDI (coplanar): two real fields γ_A(r), γ_B(r), each with 2 components per site, one per chiral sector, plus ε.
  - Class D: a k-dimensional real Majorana-basis subspace with a localisation gauge fix.
- **Loss:**
  - BDI: ‖Bᵀγ_A‖² + ‖Bγ_B‖² with orthonormality, applied with the exact sparse B in torch.
  - Class D: the subspace Rayleigh quotient of AᵀA (A = −iΩHΩ†).
  - Optionally a small supervised term on E₀, E₁ and the densities.
- **Validation:** against the exact solver, using the markers now stored with every run (E₀, E₁, Majorana polarisation per chain half, end and boundary weight, decay length).

### 3.5 Stages and pass criteria

| Stage | Scope | Pass criterion |
|---|---|---|
| 2D-0 | Straight coplanar chains on a fixed lattice (BDI), varying pitch, Vm, μ, length | Five seeds converge to the same Majorana pair; density error comparable to the Kitaev chiral-basis model; E₀ tracks exp(−L/ξ_M) |
| 2D-1 | Curved, cut and broken coplanar structures (arcs, rings, gaps) | Generalises from lines to rings and arcs; Majorana polarisation and end weight within tolerance of the solver |
| 2D-2 | Non-coplanar textures (class D), spin-direction noise | Localisation gauge fix gives seed-independent Majoranas |
| 2D-3 | Several structures and 2D islands (k zero modes) | Correct zero-mode count and subspace; matches π-flux or closed-chain invariants on a validation set |
| 2D-4 | Size transfer: train at 40×40, infer at 200×51 and beyond | Matches sparse spot checks; first regime where the model beats the solver on cost |

---

## 4. Other model families

| Model | What it learns | Value | Risk or cost |
|---|---|---|---|
| A. Supervised surrogate (CNN/U-Net, graph network, sequence model) | Impurity field → E₀, E₁, densities, LDOS | Speed and scale; infrastructure for everything else | Low |
| B. Structure-level classifier or signed-gap regressor | Structure → (Majorana number × gap), with E₀, E₁ and polarisation as auxiliary targets | Topology of finite, curved and cut structures | Labels must be structure-level; needs rotation-invariant inputs |
| C. Green's-function operator | Impurity field → G(ω; r, r′) or the impurity T-matrix T(ω) | High: Carroll–Braunecker's own formalism, G = g + g T g | Non-trivial target; see 4.1 |
| D. Learned energy model plus texture optimisation | Spin texture → electronic ground-state energy and torques | Highest for Braunecker's self-organisation line | Energy labels need the full spectrum; a ribbon shortcut exists |
| E. Inverse design (gradients or generative models) | Target topology → impurity placement and texture | Part II's closing question; STM atom-by-atom assembly | Depends on B or C being accurate |
| F. Interpretability probes | Whether a 4×4 effective model exists; the boundary law | High per unit effort: tests Part II's theorem | Low |
| G. Unsupervised phase discovery (PCA, learning-by-confusion) | Transitions without labels | Low: well-trodden; a sanity check only | Low |
| H. Classifier for experimental STM maps | dI/dV maps → phase | High if it works | Needs spin-orbit coupling, a realistic substrate and self-consistent Δ first |
| I. Latent world model / JEPA (intervention-conditioned) | (electronic state, ΔH) → next electronic state in a learned latent space | None at present; see 4.4 | The exact Dyson update already does this exactly and cheaply |

### 4.1 First, no network: an impurity-space Green's-function solver

Part I's method carried over to the lattice: with the clean-lattice g(ω) computed once, the subgap states solve det[1 − g(ω) V] = 0 with 4N_imp × 4N_imp matrices. That is 600 × 600 for the 150-site chain, against 40,800 × 40,800 now.

- The substrate becomes infinite, so lattice-edge effects disappear.
- G and its zeros become available for finite structures, which Part II's strips would need beyond the straight chain.
- Training data for every model above becomes much cheaper.

It extends the published formalism directly, so it is likely the most valuable step for Braunecker's research, and it uses no ML.

**Reference available.** `bernd.spectrum.greens` computes the exact G_PP(E + iη) on any set of sites from the full lattice Hamiltonian, and its exact Dyson update (1.2, 1.4). The T-matrix solver should reproduce it on impurity sites away from the lattice edges. Two limits of the current reference motivate the solver:
- Adding an impurity at a new site needs G there, which costs another full-lattice solve.
- The lattice edges stay in G.

**Energies from the same object.** Lloyd's formula gives the exact change in ground-state energy for a perturbation V on the impurity sites, from log det(1 − G V) integrated over energy (a contour on the imaginary axis, ~50–100 points). With rank-4 updates per energy point, Monte Carlo moves over spin textures become cheap. That covers part of model D (4.2) without a learned energy model.

### 4.2 Self-organisation in the 2D embedding (model D)

Braunecker & Simon showed that RKKY-mediated order can tune a chain into the topological phase without fine-tuning. Whether this survives Part I's dimensional embedding is open, and the ribbon can answer it for spirals without ML:

- The electronic ground-state energy is a sum over each k_x's negative levels.
- Minimising it over the pitch q at each Vm shows whether the self-selected pitch lies inside the topological region of the phase diagram.

ML is needed only for textures that are not spirals (finite chains, rings, disorder, competing orders). There, a learned energy model (like a machine-learned interatomic potential) can drive Monte Carlo or annealing. Two caveats from the literature: helices may need strong spin-orbit coupling to form (arXiv:1401.7048), and RKKY interactions may destabilise them (arXiv:2410.20177). Both make the 2D answer genuinely open.

### 4.3 Interpretability probes (model F)

- **Effective-Hamiltonian bottleneck.** The only path from input to label is a 4 × 4 effective Hamiltonian, with the label read from its Pfaffian. Part II's Choi-theorem argument says an exact reduction exists only when the wavefunction factorises. So the bottleneck should succeed where the long-wavelength approximation holds and fail near k_m ≈ k_F: an empirical test of the non-separability theorem.
- **Symbolic regression on the learnt boundary.** Does it recover the 2D critical strength C*_m = [(1 − k_m²/k_F²)² + Δ̃²]^(1/4), rather than the pure-1D exponent of 1/2?
- **Exact projection loses nothing.** For subgap states, the impurity-space T-matrix is the exact Schur complement of the substrate (H_eff(E) = H_PP + H_PQ (E − H_QQ)⁻¹ H_QP). Restricting to the chain is therefore not where information is lost. The loss comes from replacing the energy-dependent, non-local self-energy by a static, local one. That is what the bottleneck tests.

### 4.4 Latent world models and JEPA (assessed 2026-11-27)

An external proposal was assessed: an intervention-conditioned JEPA with an FNO predictor, Z_V′ ≈ G_φ(Z_V, V, δV), trained on LDOS, with composition and reversibility losses, aimed at speed-up and inverse design. **Verdict: not worth building now.**

- **The exact world model already exists.** Take the state to be G_PP(ω), the action a local ΔH and the transition the Dyson update. It is exact (~10⁻¹⁴) and costs ~15 ms per energy for a 150-site chain (1.2). Identity, composition and reversibility, which the proposal wanted to learn approximately, hold exactly for it. A learned model would be a lossy copy.
- **The latent is redundant.** The state is a deterministic function of a fully known Hamiltonian. A predictor that receives V and δV is optimally a function of V + δV alone, and that also satisfies the composition and reversibility constraints. So those constraints cannot tell JEPA apart from a direct surrogate.
- **Removing V from the predictor does not rescue it.** The question then becomes predictive sufficiency: does E(H₁) = E(H₂) imply E(H₁ + A) = E(H₂ + A)? But in a family with few parameters, the best predictor E[Y | z, A] can reconstruct H from z, which brings back the redundancy. Sufficiency is meaningful only for a restricted predictor class (fixed receptive field, linear) or a noisy, high-dimensional family.
- **The compression problem is already largely understood.** Gapped phases compress by truncating to a few ξ, gapless FM chains do not compress, and the only long-range topological term scales as ε/η (1.4).
- **LDOS inputs cannot carry the targets.** On a 128-point grid across ±Δ, splittings of 10⁻⁸–10⁻⁶ Δ are invisible. Topology cannot be read off LDOS anyway, since a zero-bias peak is not a Majorana.
- **Labels are cheap.** At 0.15 s, or milliseconds with Dyson, label-efficient pretraining has little to save.

**Revisit only if:**
1. The configuration is hidden. Predicting the effect of moving an atom from an experimental dI/dV map is a genuine world-model problem, but it needs the prerequisites of model H.
2. Impurity counts make dense impurity-space algebra expensive (2D islands with thousands of sites). Then compare against scalable exact methods, as part of 2D-4.
3. Sequential STM assembly needs a policy over a very large discrete placement space. Even then the dynamics come from the exact, differentiable solver, not a learned model.

If a learned compression is tried, compare it at matched budget against spatial truncation, SVD/PCA and impurity-space projection, on held-out configurations.

---

## 5. Is a topological classification network worth building?

- **Not for the infinite straight chain.** `python -m bernd.topology phase-diagram` is exact at ~0.5 s per point, and Part II gives the boundary in closed form. A network would be a slower lookup table.
- **Yes for finite and irregular structures** (rings, arcs, cuts, bends, disorder, 2D islands). They have no momentum-space invariant and expensive exact labels. The labels must describe the structure itself; section 1.3 lists three cases (20-site chains, the helix ring, FM chains) where infinite-chain labels are wrong.
- **Part II's angle.**
  - **Spatially resolved topology.** H_top(y) gives strips, which suggests predicting a map of a local marker. But H_top(y) needs k_x, so a real-space marker for finite structures must first be defined and checked against the ribbon strips (a research risk).
  - **Inverse design.** The conclusion asks whether regions of different topology could be designed by "astute placement of magnetic scatterers". A differentiable classifier is the natural tool.
- **Design requirements.**
  - **Target:** the signed gap (Majorana number × topological gap), not hard labels. It is smooth through transitions and puts gapless chains at about zero.
  - **Auxiliary targets:** E₀/Δ, E₁/Δ and the Majorana polarisation.
  - **Inputs:** invariant under global spin rotation and time reversal.
  - **Receptive field:** longer than ξ_M.
  - **Label budget:** sparse labels cost ~0.7 s per sample at 40×40, so 10⁵ samples is ~20 core-hours. Ring π-flux labels (~90 s) are for validation sets of 10³–10⁴ only.
- **Tests that would make it scientifically interesting:**
  1. The 2D boundary exponent (4.3).
  2. Train on lines, test on rings, arcs and disorder.
  3. Inverse design confirmed by the exact solver.
- **First step:** a richer dataset over pitch, Vm, μ, cone angle, length (20–150) and disorder (the smoke dataset has 4 structures), and a simple baseline on hand-picked features before any network.

---

## 6. Risks that apply to every model

- **Zero-mode precision.** Topological signatures sit at E ≈ 10⁻⁸–10⁻³ against Δ = 0.1, so a 1%-of-Δ error can blur a transition. Pair regression with log-scale or signed-gap targets, and confirm anything important with the exact solver.
- **Level crossings.** Individual levels have kinks in Vm; sorted |E| sets, subspaces or a smoothed density of states are easier to learn.
- **Finite-size physics.** Chains shorter than ~100 sites, or lattices whose edges sit within ξ of the chain, teach the network finite-size effects. The boundary-weight marker flags the second case.
- **Model scope.** Δ is fixed by hand (not self-consistent), there is no spin-orbit coupling, and the substrate is a single-band square lattice. Any surrogate inherits these. Experiment-facing models (H) need them addressed first.

---

## 7. Roadmap

| Order | Work | Value | Effort |
|---|---|---|---|
| 1 | Self-organised pitch from ribbon ground-state energies (4.2) | Braunecker's self-organisation line, in the 2D embedding | Days, no ML |
| 2 | Impurity-space Green's-function solver (4.1) | Extends Part I/II to finite structures; makes data much cheaper; with Lloyd's formula, enables Monte Carlo for item 1 beyond spirals | Weeks; testable against `bernd.spectrum.greens` |
| 3 | 2D-0: chiral-basis label-free operator for coplanar chains (3.5) | Direct extension of the Kitaev result; seed-independent Majoranas in 2D | Weeks |
| 4 | Interpretability probes (4.3) | Tests Part II's theorem and the 2D exponent | Small |
| 5 | 2D-1 to 2D-3 and the structure-level classifier (5) | Dissertation extension: topology of rings, cuts and islands | Months |
| 6 | Inverse design and size transfer (2D-4, E) | Part II's open question; the regime where models beat the solver | After 5 |

Items 1 and 4 are suitable as short write-ups for Braunecker; items 2, 3 and 5 form a natural extension of the dissertation.
