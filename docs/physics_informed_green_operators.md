# Physics-Embedded Neural Resolvent Operators for Disordered Topological Superconductors

## 1. Research objective

Develop a generalisable, unsupervised neural operator for the retarded Green function of a two-dimensional BCS/Bogoliubov–de Gennes (BdG) tight-binding Hamiltonian with arbitrary configurations of magnetic impurities. The model should generalise across lattice sizes, impurity positions, scattering strengths and spin orientations, superconducting parameters, and trivial and topological regimes. Its output should support analytical extraction of LDOS, DOS, density, spectral information and, where appropriate, topological invariants.

The central question is whether embedding exact substrate propagation, impurity scattering and spectral structure into a learned inverse operator provides a measurable advantage over conventional numerical methods without requiring diagonalisation or numerical solution labels during training.

The guiding principle is to identify the correct mathematical object to learn before selecting the neural architecture. This extends the representation-first approach used in the earlier one-dimensional chiral-basis research.

## 2. Mathematical formulation

Let $N=L_xL_y$ be the number of lattice sites, $q$ the internal BdG dimension (typically four for a single spinful orbital), and $D=qN$. Write

$$
H=H_0+V,\qquad G(z)=(zI-H)^{-1},\qquad z=\omega+i\eta,\quad \eta>0.
$$

Here $H_0$ is the clean superconducting Hamiltonian and $V$ describes static magnetic impurity scattering. For a periodic translationally invariant substrate,

$$
G_0(\mathbf k,z)=[zI-H_0(\mathbf k)]^{-1}.
$$

The clean propagator can be applied without constructing the dense matrix:

$$
G_0(z)b=\mathcal F^{-1}[G_0(\mathbf k,z)\mathcal F[b]].
$$

The Dyson equation is

$$
G=G_0+G_0VG.
$$

Rather than explicitly producing all $D^2$ matrix entries, learn an implicit resolvent operator

$$
\mathcal G_\theta:(H,z,b)\mapsto x_\theta\approx G(z)b.
$$

A point source $b=e_{j,a}$ queries a particular column of the Green function. The complete matrix cannot be explicitly returned in subquadratic output time or storage. Selected blocks, matrix-vector products and structured representations are therefore preferable.

## 3. Critical assessment of GNNs and FNOs

| Claim | Assessment |
|---|---|
| GNNs naturally represent lattice Hamiltonians | Correct. Nodes represent sites and edges encode hopping and pairing. |
| Message passing reproduces the Born expansion | Not generally true. Nearest-neighbour hopping propagation differs from propagation between scattering events via $G_0$. |
| FNOs exploit Dyson's dual-space structure | Correct in spirit, but ordinary FNO layers do not enforce the Dyson equation. |
| GNNs generalise to arbitrary sizes without retraining | Architecturally possible; empirical accuracy is not guaranteed. |
| FNOs and GNNs outperform transformers | An empirical hypothesis, not an established result for this system. |
| Full spin-rotation equivariance is desirable | Only if supported by the Hamiltonian; spin–orbit coupling or fixed magnetic fields may break it. |
| Learning the impurity correction is preferable | A strong hypothesis, particularly for dilute impurities. |
| Exact $G_0$ guarantees correct coherence peaks | Not guaranteed: the correction may still introduce errors, including far from impurities. |
| FNO super-resolution transfers to larger lattices | Not necessarily. Increasing physical size at fixed lattice spacing differs from refining a fixed continuum domain. |

### 3.1 Graph neural operators

Represent the lattice as a graph with site features encoding local chemical potential, pairing, impurity potential and magnetic moments, and edge features encoding matrix-valued hopping, pairing, spin–orbit coupling and relative positions. Condition on $z$ and global physical parameters.

Local message passing respects the sparsity of $H$ but has finite receptive field. Long-range YSR hybridisation, edge states and gap closings motivate multiscale processing, long-range propagator edges or global attention. In a suitable gapped two-dimensional substrate, asymptotic YSR envelopes can behave as $e^{-r/\xi}/\sqrt r$, but anisotropic Fermi contours, nodal pairing and other effects can alter this behaviour.

Spin covariance should be imposed only for valid symmetry transformations of the complete Hamiltonian. For example, if global spin rotation is a symmetry, the corresponding Nambu representation $U_R$ satisfies $G[H_R]=U_R G[H]U_R^\dagger$.

### 3.2 Fourier neural operators

A conventional FNO layer has the form

$$
v_{\ell+1}=\sigma\big(Wv_\ell+\mathcal F^{-1}[R_\theta(\mathbf k)\mathcal F[v_\ell]]\big).
$$

It provides a global receptive field at approximately $O(N\log N)$ cost per fixed-width layer. However, Fourier mode truncation can suppress lattice-scale oscillations and sharp impurity structure. Open boundaries require appropriate treatment rather than assuming that periodic padding reproduces the open-boundary propagator.

## 4. Physics-embedded Dyson neural operator

Instead of learning Fourier propagation, use the exact clean Green operator as a fixed Fourier kernel. For $x=Gb$,

$$
x=G_0b+G_0Vx.
$$

A recurrent architecture can combine exact propagation, exact residual evaluation and a learned correction:

$$
x_0=G_0b,
$$

$$
r_k=b-(zI-H)x_k,
$$

$$
x_{k+1}=x_k+\mathcal M_\theta(H,z,r_k,x_k).
$$

```mermaid
flowchart TD
    A[Hamiltonian, impurities, frequency and source] --> B[Exact clean propagator via FFT]
    B --> C[Exact sparse Hamiltonian residual]
    C --> D[Learned correction: FNO, GNN or attention]
    D --> E[Update solution]
    E --> C
    E --> F[Green operator queries and observables]
```

The trainable component accelerates the inverse rather than relearning known substrate physics. The simple Dyson iteration converges only under suitable spectral-radius conditions on $G_0V$; strong scattering and near-resonant YSR states can violate these conditions.

A learned preconditioner used within a convergent numerical solver is a particularly useful alternative to an unconstrained recurrent surrogate. If the learned preconditioner varies between iterations or is nonlinear, use a suitable flexible Krylov method (e.g. FGMRES).

## 5. Impurity-space graph transformer

Let $P$ select the impurity degrees of freedom and let $V=P^\dagger V_I P$. Define

$$
g_0(z)=PG_0(z)P^\dagger.
$$

The exact scattering representation is

$$
G(z)=G_0(z)+G_0(z)P^\dagger T(z)PG_0(z),
$$

$$
T(z)=[I-V_Ig_0(z)]^{-1}V_I.
$$

This reduces the inversion from $D$ degrees of freedom to $qM$, where $M$ is the number of impurity sites.

An impurity-space graph transformer uses:

- Nodes: impurity positions, scattering strengths and magnetic moments.
- Edges: exact complex matrix-valued clean propagators $G_0(\mathbf R_a,\mathbf R_b,z)$.
- Conditioning: substrate parameters, frequency, broadening and boundary conditions.
- Output: a scattering operator or an implicit approximation to its action.

The unsupervised objective is

$$
\mathcal L_T=\frac{\|(I-V_Ig_0)T_\theta-V_I\|_F^2}{\|V_I\|_F^2}.
$$

For zero scattering, return $G_0$ exactly or regularise the denominator. For large impurity sets, use random vector probes instead of constructing the full $T_\theta$.

Dense impurity-space attention and explicit propagator edges still incur quadratic storage in $M$; hierarchical or latent attention is worth investigating for dense disorder.

### 5.1 When is learning justified?

The exact T-matrix or Dyson update is a strong competitor, particularly for dilute impurities and local configuration edits. Previous exact Dyson-update experiments in the 1D research demonstrate why a learned surrogate must justify its existence.

Target difficult regimes: high impurity density, repeated parameter sweeps, broad frequency sweeps, poorly conditioned scattering systems, and cases where exact reduced-space factorisation is no longer inexpensive.

## 6. Structured spectral representations

For a finite Hermitian BdG Hamiltonian,

$$
G(z)=\sum_n\frac{\psi_n\psi_n^\dagger}{z-E_n}.
$$

A neural network could generate a rational spectral representation,

$$
G_\theta(z)=\sum_{m=1}^{R}\frac{B_mB_m^\dagger}{z-\varepsilon_m},\qquad \varepsilon_m\in\mathbb R.
$$

This provides analyticity in the upper half-plane, positive-semidefinite spectral weights, explicit approximate poles and reusable frequency-independent representations.

If particle–hole symmetry is represented by the antiunitary operator $C=U_CK$ with $CHC^{-1}=-H$, then

$$
U_CG(z)^*U_C^\dagger=-G(-z^*).
$$

Enforce this by pairing spectral poles and residues. The full spectral sum rule requires

$$
\sum_m B_mB_m^\dagger=I_D.
$$

A globally low-rank representation cannot satisfy this identity unless its combined range spans the entire Hilbert space. Consider a full-rank background, hierarchical factorisation or a restricted spectral window. Adding an arbitrary correction to $G_0$ does not automatically preserve causality or positive spectral weights.

## 7. Unsupervised objective and numerical reliability

The basic physics residual is

$$
\mathcal L_{\mathrm{physics}}=\mathbb E_{H,z,b}\left[\frac{\|(zI-H)x_\theta-b\|_2^2}{\|b\|_2^2}\right].
$$

No eigenvectors, eigenvalues or numerical Green function labels are required. For an architecture linear in the source and probes satisfying $\mathbb E[bb^\dagger]=I$,

$$
\mathbb E_b\|[(zI-H)G_\theta-I]b\|_2^2=\|(zI-H)G_\theta-I\|_F^2.
$$

This identity is for the unnormalised residual. Fixed-norm probes give a proportional normalised objective.

Linearity in the source is essential if the output is to represent a genuine linear Green operator. Prefer source-independent learned kernels or preconditioners acting linearly on $b$, or explicitly test superposition if using nonlinear source-conditioned networks.

### 7.1 Residual versus solution error

Let $r=b-(zI-H)x_\theta$. Then

$$
x-x_\theta=G(z)r,
$$

$$
\|x-x_\theta\|_2\leq\frac{\|r\|_2}{\operatorname{dist}(z,\sigma(H))}\leq\frac{\|r\|_2}{\eta}.
$$

For a residual norm of $10^{-5}$, the worst-case absolute error bound is $10^{-2}$ at $\eta=10^{-3}$ and $10$ at $\eta=10^{-6}$. Small residuals do not necessarily guarantee accurate spectral peaks or topological diagnostics near poles.

Use broadening curricula, adaptive frequency sampling, localised as well as random probes, residual refinement, and explicit near-resonance validation. Introduce additional constraints only after checking whether they provide independent information beyond the defining residual.

## 8. Additional architectural directions

| Architecture | Priority | Research purpose and risk |
|---|---|---|
| Physics-embedded Fourier operator | Very high | Exact substrate propagation; periodic-grid assumptions. |
| Impurity graph transformer | Very high | Long-range multiple scattering; quadratic attention if dense. |
| Structured spectral operator | Very high | Efficient frequency sweeps and poles; rank and sum-rule limitations. |
| Neural preconditioner | Very high | Reliable acceleration; must beat strong classical baselines. |
| Multiscale GNN | High | Irregular geometry and long-range interactions; hierarchy design. |
| Standard FNO | High | Controlled neural baseline. |
| Latent transformer / Perceiver | Medium–high | Reusable Hamiltonian representations; latent bottleneck. |
| DeepONet / Neural Green Operator | Medium–high | Queryable kernels; rank and variable-size encoding. |
| Recurrent neural solver | Medium–high | Learned correction dynamics; convergence. |
| Spectral world model | Exploratory | Reuse information across energies; exact identities and shifted Krylov competitors. |
| Hamiltonian-edit world model / JEPA | Exploratory | Latent representations for configuration edits; exact Dyson updates may dominate. |
| Diffusion / flow matching | Low for deterministic forward solving | More promising for inverse design and uncertainty. |
| Conventional PINN | Baseline | Establish benefits of operator learning. |

### 8.1 Latent graph transformer

Use graph layers to encode local matrix-valued Hamiltonian structure, followed by cross-attention into $K\ll N$ latent tokens and query-based decoding. The approximate attention cost is $O(NK+K^2+N_qK)$ for $N_q$ output queries at fixed channel width. A hierarchy of site, patch and global spectral tokens may reduce the bottleneck. A reusable Hamiltonian encoding should be independent of the source and ideally the frequency.

### 8.2 Neural Green operator and DeepONet

A separable kernel takes the form

$$
G_{ij}(z)\approx\sum_{\alpha=1}^{R}\phi_\alpha(i;H,z)\psi_\alpha(j;H,z)^*.
$$

This enables application in $O(RD)$ operations, but the necessary rank can grow in gapless systems or over wide energy windows. Use a set or graph encoder for variable-size Hamiltonians and consider hierarchical off-diagonal block compression instead of global low rank.

### 8.3 World models

The forward problem is static, so define meaningful artificial dynamics rather than assuming a physical time trajectory.

**Solver dynamics:** evolve a latent state conditioned on the exact residual to learn an iterative algorithm.

**Frequency dynamics:** exploit the exact identities

$$
\partial_zG=-G^2,\qquad G(z)-G(w)=(w-z)G(z)G(w).
$$

Encode the Hamiltonian once and evolve a latent spectral state across frequencies. Compare against direct frequency conditioning, rational Krylov and shifted-system methods. An identity-consistency loss can be evaluated using operator compositions on probes.

**Hamiltonian-edit dynamics:** for a parameter $\lambda$,

$$
\partial_\lambda G=G(\partial_\lambda H)G.
$$

A model could update a compressed state after adding, moving or rotating an impurity. Exact low-rank Dyson updates are the mandatory baseline; learning is justified only if compression or amortisation yields a genuine advantage at matched accuracy.

### 8.4 Generative models

For fixed $(H,z,b)$ the forward solution is unique. A stochastic conditional generator is not intrinsically necessary. More defensible applications are:

- Generating a structured positive spectral measure and reconstructing the Green function via its Stieltjes transform.
- Learning an artificial continuous solver flow, with terminal residual constraints (standard supervised flow matching would need adaptation to avoid numerical labels).
- Modelling disorder ensembles and distributions of LDOS or rare resonances.
- Inverse design or Bayesian inference of impurity configurations from incomplete STM measurements.

## 9. Physical observables

With $P_e$ the projector onto the electron sector of the local Nambu basis,

$$
\rho_i(\omega)=-\frac{1}{\pi}\operatorname{Im}\operatorname{tr}[P_eG_{ii}(\omega+i\eta)],
$$

$$
\rho(\omega)=\sum_i\rho_i(\omega),\qquad n_i=\int d\omega\, f(\omega)\rho_i(\omega).
$$

The latter is the equilibrium electron density for the usual BdG spectral convention and Fermi function $f$. The full BdG DOS uses the full Nambu trace rather than the electron projection. Extracting every exact eigenvalue from broadened LDOS is not guaranteed; rational spectral representations, contour methods or targeted eigensolvers may be needed.

Where the symmetry class and gap conditions permit, obtain occupied-state projectors from spectral integration or contour integration of the Green operator and compute real-space topological diagnostics, such as a Chern marker for appropriate two-dimensional class-D systems. Zero-bias LDOS alone is not proof of topology. Distinguish impurity-chain topology from the topology of the two-dimensional bulk.

## 10. Experimental programme

### Stage 1: Establish the exact numerical baseline

Implement matrix-free Hamiltonian actions, FFT clean propagation for periodic substrates, exact impurity T-matrix and direct/iterative sparse solves. Compare with KPM for DOS/LDOS and targeted eigensolvers for spectral validation. Use small-system diagonalisation only for evaluation, never as training labels.

### Stage 2: Compare three initial architectures

1. Conventional FNO conditioned on Hamiltonian, frequency and source.
2. Physics-embedded Dyson neural operator with learned residual corrections.
3. Impurity-space graph transformer with exact clean propagator edges.

Use comparable training budgets, identical physics objectives where applicable, and matched target accuracy.

### Stage 3: Extend only if justified

Investigate structured spectral representations, multiscale graph operators, latent attention, flexible Krylov preconditioning and frequency-space world models. Avoid combining all mechanisms into one architecture before individual ablations establish their benefit.

### Stage 4: Generalisation and falsification

Hold out entire lattice sizes, impurity geometries (random, clustered, chains, spirals, dense disorder), parameter intervals, and boundary conditions. Evaluate both trivial and topological phases, near gap closings, and near isolated and hybridised YSR resonances. Explicitly test decreasing $\eta$.

Measure operator-action error, local block error, LDOS peak positions and weights, spectral sum rules, particle–hole symmetry, causality, residual norms, topological diagnostics, memory consumption, inference latency, numerical refinement cost and amortised training cost. Compare all methods at matched accuracy and report failures rather than relying only on mean errors.

A model is scientifically justified only if it demonstrates a meaningful advantage in one or more pre-specified difficult regimes. If exact Dyson updates, KPM or conventional iterative methods dominate, that is a valid negative result.

## 11. Relevant literature

### Superconductivity and magnetic scattering

- [Subgap states at ferromagnetic and spiral-ordered magnetic chains in two-dimensional superconductors. I. Continuum description](https://doi.org/10.1103/PhysRevB.104.245133).
- [Subgap states at ferromagnetic and spiral-ordered magnetic chains in two-dimensional superconductors. II. Topological classification](https://doi.org/10.1103/PhysRevB.104.245134).
- [Yu-Shiba-Rusinov states in two-dimensional superconductors with arbitrary Fermi contours](https://doi.org/10.1103/PhysRevB.105.245403).
- [The Kernel Polynomial Method](https://doi.org/10.1103/RevModPhys.78.275).

### Neural operators, transformers and learned solvers

- [Neural Green's Operators for Parametric Partial Differential Equations](https://arxiv.org/abs/2406.01857).
- [Universal Physics Transformers](https://arxiv.org/abs/2402.12365).
- [Transolver](https://arxiv.org/abs/2402.02366).
- [HAMLET: Graph Transformer Neural Operator for Partial Differential Equations](https://arxiv.org/abs/2402.03541).
- [GITO: Graph-Informed Transformer Operator](https://arxiv.org/abs/2506.13906).
- [Graph Neural Preconditioners for Iterative Solutions of Sparse Linear Systems](https://arxiv.org/abs/2406.00809).
- [From Theory to Application: A Practical Introduction to Neural Operators in Scientific Computing](https://arxiv.org/abs/2503.05598).
- [Diffusion models as probabilistic neural operators for recovering unobserved states of dynamical systems](https://arxiv.org/abs/2405.07097).
- [Latent Generative Solvers for Generalizable Long-Term Physics Simulation](https://arxiv.org/abs/2602.11229).

## 12. Research hypothesis and scope

Embedding exact substrate propagation and scattering into a learned, matrix-free resolvent representation may enable label-free generalisation across disorder configurations, system sizes and phases while providing reliable spectral and spatial observables. The novelty should arise from a better mathematical representation or numerical algorithm, not merely the adoption of a newer neural architecture.

Open decisions include the precise BdG Hamiltonian, pairing symmetry, spin–orbit terms, boundary conditions, topological class, target impurity densities and accuracy requirements. The researcher referred to as Henry has not been conclusively identified. Literature links are carried over from the preceding discussion and research report; this Markdown conversion is not an independent bibliographic verification. All architecture rankings are hypotheses, not experimental findings.

The most important question is whether a learned Green's function operator offers anything that existing numerical methods cannot already deliver efficiently.

At present, **I think the proposal has a strong mathematical foundation, but the case for machine learning has not yet been established.** Avoiding diagonalisation alone is insufficient justification because several established numerical methods already achieve this.

This is particularly important given your previous work, where the exact Dyson update ultimately removed the motivation for a learned world model.

## **1. Where machine learning does not add value**

Consider the exact impurity-space formulation:

\\[ G=G_0+G_0P^\dagger TPG_0, \\]

where

\\[ T=(I-V_Ig_0)^{-1}V_I. \\]

Let \\(N\\) be the total number of lattice sites and \\(M\\) the number of magnetic impurities.

For a periodic substrate with local scattering, the computational problem reduces to:

- Computing the clean propagator using FFTs.
- Constructing the impurity-space matrix.
- Solving a system whose dimension scales with \\(M\\), rather than \\(N\\).
- Reconstructing the required Green function elements.

If you have a million lattice sites but only 20 magnetic impurities, the scattering problem is still small.

A neural network predicting the T-matrix in this regime would primarily be approximating something that is already inexpensive, exact up to numerical precision and physically interpretable.

That is not a particularly compelling research contribution.

## **2. Where genuine computational value could emerge**

There are five potentially credible areas.

**Dense magnetic disorder**

When the number of impurities becomes comparable to the number of lattice sites, the advantage of impurity-space reduction diminishes. A dense direct T-matrix factorisation scales cubically with impurity count.

**Broadband spectral prediction**

Rather than independently solving the scattering problem at every frequency, learn a reusable spectral representation of the Hamiltonian.

**Amortised computation**

Learn across a family of Hamiltonians so that solving previously unseen configurations becomes substantially cheaper.

**Adaptive compression**

Discover whether the physically relevant information in a large Green operator can be represented using substantially fewer degrees of freedom.

**Inverse design**

Enable rapid exploration of magnetic configurations to identify arrangements supporting desirable topological properties, protected modes or spatial localisation.

However, each of these is currently a hypothesis about the value of ML, not an established advantage.

## **3. Where the existing numerical bottleneck occurs**

Consider a spinful BdG Hamiltonian with four degrees of freedom per lattice site.

### **Scaling of explicit Green function storage**

Complex128 precision, full Green function, one frequency.

16 × 16

16 MiB

32 × 32

256 MiB

64 × 64

4 GiB

128 × 128

64 GiB

256 × 256

1 TiB

Bar lengths use an illustrative logarithmic scale. Memory excludes intermediate calculations and model parameters.

On your 64 GB MacBook, explicitly storing the entire Green function for a \\(128\times128\\) lattice is already impractical.

However, conventional numerical methods also avoid this storage requirement.

The Kernel Polynomial Method (KPM), for example, computes spectral quantities through recursive sparse matrix-vector products without diagonalisation. It can calculate DOS, LDOS and other spectral observables.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

doi.org+1



Consequently, the real comparison is not:

> Neural network versus exact diagonalisation.

It is:

> Neural network versus the best available matrix-free, reduced-space and spectral numerical algorithms.

That is a much higher bar.

## **4. The most scientifically interesting direction: learning a reduced physical representation**

I think this has considerably more potential than directly predicting Green functions.

The fundamental object is

\\[ G(z;\lambda,\mathcal C) = [zI-H(\lambda,\mathcal C)]^{-1}, \\]

where \\(\lambda\\) denotes the system parameters and \\(\mathcal C\\) denotes the magnetic impurity configuration.

Rather than learning the mapping

\\[ (\lambda,\mathcal C,z)\mapsto G, \\]

consider learning

\\[ (\lambda,\mathcal C)\mapsto \mathcal R\_\theta, \\]

where \\(\mathcal R\_\theta\\) is a reduced physical representation from which the Green function can be reconstructed.

For example, an orthonormal basis \\(U\_\theta\\) could define an effective Hamiltonian

\\[ H\_{\mathrm{eff}}=U\_\theta^\dagger H U\_\theta. \\]

The reduced resolvent would be

\\[ G\_\theta(z)= U\_\theta [zI-H\_{\mathrm{eff}}]^{-1} U\_\theta^\dagger. \\]

The model learns the physically relevant subspace rather than independently predicting the solution at each frequency.

Learn once per configuration, analytically evaluate multiple observables and frequencies.

This is closer to **physics-informed representation learning** than conventional surrogate modelling.

It also introduces genuinely interesting scientific questions:

- What is the intrinsic dimensionality of the relevant quantum subspace?
- Does compressibility change across topological phase transitions?
- Can physically meaningful representations generalise across disorder configurations?
- Can a network automatically discover effective Hamiltonians?
- Can the representation distinguish bulk states, localised impurity states and topological boundary states?

The limitation is that reduced-basis methods, Krylov subspaces and projection-based model reduction already exist. You would need to demonstrate that learning discovers better or more transferable representations than these methods.

Furthermore, a reduced-rank resolvent cannot faithfully represent the full spectrum unless supplemented with a complementary representation. It would initially be better suited to a targeted energy window.

## **5. Exploiting the relationship between topology and compressibility**

This is potentially the most interesting fundamental research question in the entire proposal.

In a gapped system, resolvent correlations at energies inside the gap can exhibit exponential spatial decay, with a characteristic length scale \\(\xi\\).

Schematically,

\\[ \\|G(\mathbf r,\mathbf r',z)\\| \sim e^{-|\mathbf r-\mathbf r'|/\xi}. \\]

As a bulk gap closes, the characteristic length scale can increase substantially, and the local representation becomes less effective.

### **Spatial compressibility of the Green operator**

Short correlation length

Intermediate

Long correlation length

Conceptual illustration, not simulation results. Decay depends on frequency, broadening, localisation and the Hamiltonian.

A fixed architecture with a fixed compression ratio may perform well in one region of parameter space and fail dramatically in another.

An adaptive multiscale representation could potentially respond to this changing physical structure.

Importantly, topology itself does not determine compressibility. Both trivial and topological systems can be gapped. Boundary modes, disorder, spectral gaps and localisation all matter.

A publishable investigation could examine **the relationship between physical phase, localisation, correlation length and the learnability of quantum Green operators.**

Even a negative result could provide useful scientific insight.

## **6. Where world models and generative models offer value**

I would distinguish between three fundamentally different tasks.

| Task                                                     | Suitable approach                   | Potential value                                                  |
| -------------------------------------------------------- | ----------------------------------- | ---------------------------------------------------------------- |
| Calculate \\(G\\) for a known Hamiltonian                | Neural operator or numerical solver | Computational acceleration                                       |
| Predict the effect of modifying impurities               | World model                         | Rapid intervention modelling, if faster than exact Dyson updates |
| Generate impurity configurations with desired properties | Generative model                    | Inverse design                                                   |
| Discover effective quantum representations               | Representation learning             | Compression and physical insight                                 |
| Explore large configuration spaces                       | Scientific agent or optimisation    | Automated discovery                                              |

For a fixed Hamiltonian, the Green function is uniquely determined. There is no inherent reason to use a diffusion model to generate it.

However, the inverse problem is different:

\\[ \text{Desired physical properties} \longmapsto \\{\mathcal C_1,\mathcal C_2,\ldots\\}. \\]

Many different impurity configurations could produce similar physical properties.

A generative model is naturally suited to this one-to-many mapping.

For instance, generating configurations that simultaneously maximise the topological gap, minimise unwanted subgap states and support localised boundary modes would be a potentially compelling application.

The forward Green operator would become part of a larger scientific discovery system, rather than being the entire contribution.

## **7. The economics of learning**

A neural surrogate only saves computation if the initial training cost is recovered over subsequent evaluations.

### **Computational break-even calculator**

Illustrative parameters, not measured performance.

Training time

**87 hours**

Numerical solver per query

**27.0 s**

Neural inference per query

**0.165 s**

Inference speedup

# **163.6×**

Break-even evaluations

# **11,672**

Numerical solver

Neural model

This comparison must include equivalent accuracy, model memory, analytical reconstruction costs and any numerical refinement required after inference.

## **8. How I would rank the research directions**

These are my assessments of potential, rather than demonstrated experimental results.

| Research direction                      | Scientific potential | Computational potential |
| --------------------------------------- | -------------------- | ----------------------- |
| Direct Green function PINN              | Low–moderate         | Uncertain               |
| Standard FNO surrogate                  | Moderate             | Moderate                |
| Impurity-space graph transformer        | Moderate             | Configuration dependent |
| Learned neural preconditioner           | High                 | High if successful      |
| Physics-informed reduced representation | Very high            | High if compressible    |
| Topology-aware adaptive compression     | Very high            | High if generalisable   |
| World model for local impurity changes  | Low                  | Exact Dyson competitor  |
| Generative inverse design               | Very high            | High                    |
| Scientific discovery system             | Very high            | Application dependent   |

## **9. What I would do before building a neural network**

I would undertake a numerical feasibility study to identify precisely where established methods fail or become prohibitively expensive.

Measure the following across trivial, topological and transition regions:

1. Singular value decay of spatially separated Green function blocks.
2. Numerical rank of impurity-space propagators.
3. Compressibility of the low-energy spectral subspace.
4. Convergence rates of Krylov and Dyson-based solvers.
5. Computational scaling with impurity concentration and lattice size.
6. Frequency-dependent conditioning near YSR and zero-energy states.
7. Transferability of reduced bases between different impurity configurations.

The results should determine the architecture.

If conventional low-rank methods already capture the relevant physics, there may be no compelling reason to learn a representation. If reduced bases are strongly configuration-dependent but exhibit transferable structure, a neural representation learner becomes considerably more interesting.

## **10. My recommendation for your research**

Given your background and ambitions in AI for Science, interpretability and scientific ML, I would reformulate the project around a more fundamental question:

**Learning transferable representations of disordered quantum systems through physics-constrained operator learning.**

The Green function becomes the mathematical vehicle through which you investigate representation learning, rather than simply the quantity you want a network to predict.

This also creates a coherent progression from your previous research.

|                         | 1D research                                        | Proposed 2D research                                                  |
| ----------------------- | -------------------------------------------------- | --------------------------------------------------------------------- |
| Central problem         | Identifiability of quantum states                  | Compressibility and transferability of quantum operators              |
| Mathematical object     | Eigenstate                                         | Resolvent                                                             |
| Learning representation | Chiral/Majorana basis                              | Adaptive reduced operator representation                              |
| Scientific question     | Why does the objective fail to identify the state? | What physical structure determines whether the operator is learnable? |
| Supervision             | Physics-informed                                   | Physics-informed                                                      |
| Potential contribution  | Representation resolves underdetermination         | Representation enables generalisation and computational acceleration  |

I would be much more interested in pursuing this than simply demonstrating that an FNO or transformer can predict LDOS.

**The value should be in discovering what can be learned about the underlying quantum system, why it can be learned, and under what physical conditions learning provides an advantage over established computational physics.**

That remains an open research hypothesis, but it is a considerably stronger basis for a paper.


The proposal should start with a numerical feasibility study on the existing BdG model. The first milestone is a boundary-matched impurity-space solver checked against sparse LU. The research question is then whether a reduced representation transfers across impurity configurations and saves time at a specified subgap accuracy.

## Codebase review

- **The local solver provides a reference.** The tracked `bcs_pinn` package is a version-only scaffold. The gitignored `bernd` solver builds the sparse Hamiltonian, computes selected retarded Green-function blocks with one LU factorisation per energy, and applies exact Dyson updates on cached sites. The current update factors the full selected block even for a single-site edit. A rank-four update is the stronger classical baseline for that workload. [Tracked package](/Users/dev/Projects/2d-bcs-topological/src/bcs_pinn/__init__.py:1) · [Green-function solver](/Users/dev/Projects/2d-bcs-topological/src/bernd/spectrum/greens.py:50) · [Dyson update](/Users/dev/Projects/2d-bcs-topological/src/bernd/spectrum/greens.py:109)
- **The eigensolver reference fails at an exact-zero case within the proposed scope.** On a clean \(9\times7\) soft-boundary lattice at \(\mu=0\), the outer sites produced 112 zero rows. Shift-invert at `sigma=0` raised `Factor is exactly singular`. The retarded block solve succeeded at positive \(\eta\). Give this case a separate validation path before using shift-invert as the reference across the full parameter sweep. [Soft boundary weights](/Users/dev/Projects/2d-bcs-topological/src/bernd/lattice.py:92) · [Shift-invert solve](/Users/dev/Projects/2d-bcs-topological/src/bernd/spectrum/low_energy.py:19)

## Markdown review

1. **Specify the Hamiltonian and boundary conditions for the first experiment.** Start with the implemented square lattice, fixed singlet \(s\)-wave pairing, on-site impurities, and shared magnetic strength \(V_m\). Independent sitewise magnetic strengths and spin–orbit coupling would extend that model. Use the FFT for periodic lattices and a type-I discrete sine transform for the current uniform hard-open lattice. Keep sparse LU as the reference for soft boundaries, where hopping and pairing vary spatially. [Proposal scope](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:350) · [Hamiltonian](/Users/dev/Projects/2d-bcs-topological/src/bernd/hamiltonian.py:41) · [Impurity parameters](/Users/dev/Projects/2d-bcs-topological/src/bernd/impurities/impurity.py:14)
2. **The proposed reduced representation needs a different training objective.** For a rank-\(k\) approximation \(G_\theta\), the full-space residual satisfies \(\|(zI-H)G_\theta-I\|_F^2\ge D-k\). With fixed-norm isotropic probes, the normalised loss therefore has a floor of \(1-k/D\), even when the model captures the subgap states perfectly. Define a restricted source and observable space with its own objective, or learn a correction to a full-rank background. A narrow frequency window alone leaves the residual floor intact. [Residual objective](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:188) · [Reduced resolvent](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:481)
3. **Make the recurrent architecture match its operator claim.** The stated recurrence uses \(G_0\) at initialisation. The subsequent learned correction can be nonlinear in the source, which prevents the random-probe loss from measuring the error of a single matrix. If the deliverable is a Green operator, make the correction linear in the residual for fixed \(H,z\). A fixed \(G_0r_k\) step also gives a direct ablation for the benefit of exact substrate propagation. [Dyson recurrence](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:77) · [Neural Green’s Operators](https://arxiv.org/abs/2406.01857)
4. **Use topology and density references that match the requested observables.** For straight chains, use the ribbon Pfaffian together with the gap. For closed rings, use flux parity. The saved helix-ring scan has points where the two classifications disagree. Reserve a Chern marker for a separately specified 2D bulk benchmark. For density, integrating the finite-\(\eta\) LDOS gives a broadened occupation. The legacy `rho` also sums both Nambu sectors and is twice the electron density in the gapped particle–hole-symmetric case. [Observables](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:283) · [Ring scan](/Users/dev/Projects/2d-bcs-topological/src/bernd/topology/scans.py:132) · [Density implementation](/Users/dev/Projects/2d-bcs-topological/src/bernd/spectrum/full_spectrum.py:65) · [Carroll and Braunecker, Part II](https://doi.org/10.1103/PhysRevB.104.245134)
5. **Turn the feasibility study into the first decision point.** Sections 10 and the appended review prescribe different sequences. Start with one workload, such as a subgap frequency sweep over a fixed set of impurity and nearby substrate sites. Measure setup, cached query cost, memory, and peak errors at matched broadening. Compare LU, exact impurity scattering, and a classical projected Krylov method before choosing a neural architecture. Merge the two roadmaps and clean up the escaped equations, orphaned chart labels, and favicon citation. [Experimental programme](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:299) · [Appended feasibility study](/Users/dev/Projects/2d-bcs-topological/docs/physics_informed_green_operators.md:615)

**Verification.** Direct pytest collection reproduced 13 import errors because the local `tests/bernd` package shadows the solver. All **67 tests passed** using temporary copies of those tests with the package markers removed. On a \(9\times7\) check, the periodic FFT and hard-open sine transform, followed by the exact Dyson update, agreed with fresh sparse-LU blocks to within \(3\times10^{-15}\) in maximum absolute entry error. This was a read-only review.