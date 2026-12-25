# Lid-Driven Cavity

**A collocated finite-volume implementation of the steady incompressible Navier–Stokes equations**

A translating lid drives a clockwise circulation in a closed square. Viscous shear transfers momentum from the lid to the fluid, and pressure gradients turn the flow at the side walls. This Python solver uses SIMPLE pressure–velocity coupling to enforce conservation on a uniform Cartesian mesh.

## Running a case

Use Python 3.10 or newer with NumPy and SciPy. The runner reads TOML with tomli on Python 3.10 and the standard library on newer versions. From the repository root run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy "tomli; python_version < '3.11'"
python -m cavity_core cavity.toml
python -m unittest -v
```

The equivalent script entry point is `python run_cavity.py cavity.toml`. Copy [cavity.toml](cavity.toml) to set up another run. Output directories resolve from the working directory. Choose a separate directory for each case because the CSV and VTU files are replaced on successful runs.

## Configuration reference

Use lowercase strings exactly as shown. Each example matches the supplied [cavity.toml](cavity.toml). Required entries must appear in the case file. Optional entries use the listed defaults when omitted.

| Section | Key | Example | Default | Allowed values and effect |
|---|---|---|---|---|
| mesh | `nx` | 100 | Required | Integer ≥ 3, cells along x |
| mesh | `ny` | 100 | Required | Integer ≥ 3, cells along y |
| fluid | `re` | 100 | Required | Positive Reynolds number based on lid speed and width |
| walls | `lid` | 1.0 | Required | Positive horizontal lid speed. The other walls are stationary |
| numerics | `coupling` | `"simple"` | `"simple"` | `"simple"` or `"simplec"` |
| numerics | `convection` | `"upwind"` | `"upwind"` | `"upwind"` for first-order upwind or `"central"` for second-order central differencing |
| numerics | `velocity_relaxation` | 0.7 | Required | SIMPLE accepts (0, 1]. SIMPLEC requires (0, 1) and positive relaxed row sums |
| numerics | `pressure_relaxation` | 0.3 | Required | (0, 1] for either coupling |
| numerics | `residual` | `"normalized_rms"` | `"max"` | Startup-normalized RMS or absolute scaled maximum |
| numerics | `tolerance` | 1e-4 | Required | Positive threshold for all four normalized residuals |
| numerics | `max_iterations` | 1000 | Required | Positive integer. At the limit the solver warns and saves the latest fields |
| output | `directory` | `"results"` | Required | Absolute path or path relative to the working directory |
| output | `interval` | 100 | Required | Positive integer spacing for terminal and log reports. CSV records every sweep |
| compute | `device` | `"cpu"` | `"cpu"` | `"cpu"` or `"gpu"` for pressure correction |
| compute | `momentum` | `"lu"` | `"lu"` | `"lu"` for sparse direct solves or `"bicgstab"` for OpenMP stencil solves |
| compute | `pressure` | `"direct"` | `"direct"` | `"direct"` or `"multigrid"` on CPU. GPU requires `"direct"` to select Metal CG |
| compute | `cores` | 1 | 1 | LU accepts 1 or 2. BiCGSTAB accepts any positive integer thread count, including 18 on the M5 Max |

### Supported compute combinations

Each row supports both coupling algorithms and both convection schemes. The CPU worker count applies to momentum in every row. Metal manages GPU parallelism automatically.

| device | pressure | Actual pressure solve | momentum | cores |
|---|---|---|---|---|
| cpu | direct | Sparse LU | lu | 1 or 2 |
| cpu | direct | Sparse LU | bicgstab | ≥ 1 |
| cpu | multigrid | Geometric V-cycle | lu | 1 or 2 |
| cpu | multigrid | Geometric V-cycle | bicgstab | ≥ 1 |
| gpu | direct | MLX Metal conjugate gradients | lu | 1 or 2 |
| gpu | direct | MLX Metal conjugate gradients | bicgstab | ≥ 1 |

Run `make` before selecting BiCGSTAB. Install MLX before selecting GPU. For CPU multigrid, even dimensions allow coarsening. See [build instructions and numerical limitations](#cpu-stencil-solver-multigrid-and-simplec).

### Compute options

```toml
[compute]
device = "cpu"
cores = 1
```

With `momentum = "lu"`, one worker factors the momentum matrix once and solves both right-hand sides. Two workers run independent SciPy sparse LU factorizations and solves concurrently in a persistent thread pool. Each factorization requires its own memory. The worker count controls application parallelism, with thread scheduling handled by the operating system.

For Apple silicon install `python -m pip install mlx` in the active environment and set `device = "gpu"`. The experimental Metal path accelerates the **pressure-correction matrix operations** using MLX conjugate gradients. Momentum solves, assembly and the outer SIMPLE loop run on CPU. The pressure operator uses five entries per cell, with zero padding at walls. CG projects out the constant mode. Each float32 correction is accumulated in float64 and shifted to the reference gauge. The CPU recomputes the true residual and accepts a norm below or equal to $\max(10^{-15},10^{-10}\Vert b\Vert_2)$, with up to six refinement passes. Failure raises an error.

For the 40² Re 100 case a single timing gave 3.01 s with one worker and 3.37 s with two. Both required 757 sweeps and produced identical fields. At 8² the CPU took 0.046 s and Metal with two workers took 1.96 s including initialization. GPU synchronization and duplicated CPU factorizations can dominate small cases. Use the serial configuration for reproducing the benchmark.

## 1. Governing equations and boundary conditions

Let $L$ denote the cavity width, $U$ the lid speed, $\rho$ the constant density and $\nu$ the kinematic viscosity. In units of $L$, $U$ and $\rho U^2$, the steady incompressible Navier–Stokes equations for velocity $\mathbf{u}=(u,v)$ and pressure $p$ are

$$
\nabla\cdot\mathbf{u}=0,\qquad
(\mathbf{u}\cdot\nabla)\mathbf{u}
=-\nabla p+\frac{1}{Re}\nabla^2\mathbf{u},
\qquad Re=\frac{UL}{\nu}.
$$

Applying continuity gives the conservative form $\nabla\cdot(\mathbf{u}\mathbf{u})$ of the convective term. The components of the momentum flux tensor $\mathbf{u}\mathbf{u}$ are $u_i u_j$.

The implementation retains the configured speed, sets $L=\rho=1$ and uses $\mu=U/Re$. Divide exported velocities by $U$ and pressure by $U^2$ for benchmark comparisons. The upper face has $(u,v)=(U,0)$ and every other wall has $(0,0)$. All normal wall fluxes vanish. The two faces adjoining each upper corner impose their own tangential data. The discontinuity produces singular corner gradients. Initial velocities, fluxes and pressure are zero.

## 2. Finite-volume discretization

For cell $P=(i,j)$ of volume $V=\Delta x\Delta y$ per unit depth, integration and the divergence theorem give the balance for either velocity component $q$,

$$
\sum_f F_f q_f=\sum_f \mu A_f (\nabla q)_f\cdot\mathbf{n}_f - V(\nabla p)_{q,P},
\qquad \sum_f F_f=0.
$$

Here $F_f$ is outward mass flow per unit depth. Each shared face stores one flux in the positive coordinate direction. The cell sum is east minus west plus north minus south. This convention cancels internal transport exactly between adjacent cells.

### 2.1 Momentum coefficients

For an interior face between $P$ and $N$, define $D_f=\mu A_f/\delta_{PN}$. Centered diffusion and first-order upwind convection give

$$
a_N=D_f+\max(-F_f,0),\qquad
a_P=\sum_{f\,\mathrm{internal}}(a_N+F_f)+\sum_{w}D_w,
\qquad D_w=\frac{2\mu A_w}{\Delta n}.
$$

The wall lies half a cell spacing from the center. Its contribution to the source is $D_w q_w$. With frozen convection and velocity relaxation $\alpha_u$, each predictor satisfies

$$
\frac{a_P}{\alpha_u}q_P^* - \sum_N a_N q_N^*
=\sum_w D_w q_w - V(\nabla p^k)_{q,P}
+\frac{1-\alpha_u}{\alpha_u}a_P q_P^k.
$$

The two components share a sparse five-point operator. Cell gradients use centered differences internally and second-order one-sided differences at the edges.

### 2.2 Momentum interpolation and pressure correction

For an interior face oriented from $P$ toward $N$, let the overbar denote arithmetic interpolation and $d_P=\alpha_u V/a_P$. The Rhie–Chow face predictor uses a compact pressure difference to couple alternating cell pressures to continuity,

$$
F_f^*=A_f\left[\overline{\mathbf{u}^*+d\nabla p^k}\cdot\mathbf{n}_f
-\bar d_f\frac{p_N^k-p_P^k}{\delta_{PN}}\right].
$$

Substituting $F_f=F_f^*+c_f(p'_P-p'_N)$ into continuity yields

$$
\sum_N c_f(p'_P-p'_N)=-\sum_f F_f^*,\qquad c_f=\frac{A_f\bar d_f}{\delta_{PN}}.
$$

Prescribed wall fluxes receive zero correction. The CPU solver eliminates the first pressure unknown to impose $p'_{0,0}=0$. Both paths apply the same face coefficients and update the cells using

$$
\mathbf{u}^{k+1}=\mathbf{u}^*-d\nabla p',\qquad p^{k+1}=p^k+\alpha_p p'.
$$

### 2.3 Iteration and stopping criteria

Each sweep assembles momentum from the corrected fluxes, predicts velocity, interpolates face flow, solves continuity for the pressure increment and corrects fields. The solver rebuilds the unrelaxed equations at the updated state. With `residual = "normalized_rms"`, take the root mean square across cells for each momentum defect and predicted divergence. Divide each by its own largest RMS over the first five sweeps, following the [STAR-CCM+ startup normalization convention](https://community.sw.siemens.com/s/article/What-is-the-difference-between-normalized-and-un-normalized-residuals-Which-one-should-I-be-using). During startup use the running peak. A zero reference uses unity. Convergence checks begin at sweep five. A value of 1e-4 represents a four-decade reduction from that equation's reference.

With `residual = "max"`, use maximum absolute momentum defects divided by cell volume and squared lid speed and maximum predicted flow imbalance divided by cell volume and lid speed. Both modes retain the maximum corrected cell divergence scaled by lid speed as a local conservation check. All four must fall below tolerance. The iteration count measures nonlinear convergence. Physical time integration lies outside this steady formulation.

## 3. Implementation and visualization

The [workflow class](cavity_core/LidDrivenCavity.py) coordinates the case. The [grid](cavity_core/grid.py) holds cell arrays of shape (nx, ny) and oriented face arrays of shape (nx+1, ny) and (nx, ny+1). The sparse row index is $i n_y+j$. [Operators](cavity_core/operators.py) assemble transport and wall terms. [SIMPLE](cavity_core/simple.py) calls [linear solves](cavity_core/linear.py) and the optional [Metal kernel](cavity_core/metal.py). [Output](cavity_core/output.py) converts fields to x-fastest VTK ordering.

Open **results/solution.vtu** in ParaView, click Apply, press R and select Surface With Edges. Color by velocity Magnitude and rescale to the data range. The quadrilateral cells carry velocity, gauge pressure, signed vorticity $\partial_x v-\partial_y u$ and divergence. Vorticity uses interpolated tangential velocities and prescribed wall speeds. Divergence uses corrected normal face fluxes and should be close to roundoff.

The terminal and dated text log show settings, residuals, elapsed time and paths. history.csv records every iteration. u.csv gives the vertical centerline at x=0.5 and v.csv the horizontal centerline at y=0.5. Linear interpolation handles even meshes. Wall endpoints use prescribed velocities.

## 4. Numerical verification

The [tests](test_cavity.py) check rectangular indexing, pressure coupling, zero wall penetration, continuity, threaded momentum residuals and optional Metal pressure accuracy. The Re 100 regression samples five interior positions per profile against [Ghia, Ghia and Shin (1982), Tables I and II](https://doi.org/10.1016/0021-9991(82)90058-4).

| Cells | Maximum u error / U | Maximum v error / U | Maximum corrected divergence / U |
|---|---:|---:|---:|
| 40 × 40 | 0.01873 | 0.01644 | 4.67e-15 |
| 64 × 64 | 0.01108 | 0.00726 | 6.66e-15 |

Upwind numerical diffusion limits profile accuracy. The 0.06 regression threshold catches large changes. A third mesh and denser profile sampling are needed for a grid convergence study. High Reynolds numbers and large GPU cases require further verification.

## References

- [Patankar and Spalding (1972), pressure–velocity coupling](https://doi.org/10.1016/0017-9310(72)90054-3)
- [Rhie and Chow (1983), collocated momentum interpolation](https://doi.org/10.2514/3.8284)

## CPU stencil solver, multigrid and SIMPLEC

Run `make` in this directory to build the optional OpenMP library. The Mac build uses Apple Clang, Xcode Command Line Tools and LLVM OpenMP from Miniforge or Homebrew. The header-only rarray 2.8.0 dependency is read from `~/.local/rarray/include`. Override paths with `make clean` followed by `make RARRAY_DIR=/path/to/include OMP_DIR=/path/to/libomp-prefix`. The [stencil header](cavity_core/stencil.h) declares the Python-facing C interface. Rebuild after editing stencil.cpp. In the existing TOML sections set

```toml
[compute]
device = "cpu"
cores = 18
momentum = "bicgstab"
pressure = "multigrid"
```

In [numerics] select `coupling = "simplec"` and `convection = "central"` to try both new methods. Keep the other numerical controls. Start at Re 100 with velocity relaxation 0.7 and pressure relaxation 0.3. The pressure relaxation may be increased after checking residual histories. The default SIMPLE/upwind case retains the reference equations above.

- BiCGSTAB starts from the last corrected velocities and uses diagonal preconditioning. The two components share a native OpenMP team over cells. Stencil products operate on five coefficient arrays extracted from the assembled sparse matrix. Sparse assembly and the independent residual check still use SciPy. The core count requests threads. LU accepts one or two workers. Metal CG remains available with the direct CPU pressure option replaced by setting device to gpu while leaving pressure at direct.
- CPU multigrid uses three weighted Jacobi sweeps before and after each coarse correction, bilinear prolongation P, transpose restriction and the coarse matrix PᵀAP. Coarsening stops when either dimension is odd or below eight. A pinned LU solve handles the last level. The hierarchy is rebuilt each sweep as the mobilities change. Use 200, 100, 50, 25 cells per side for a four-level hierarchy starting at 200. Odd fine grids fall back to a single direct level.
- SIMPLEC replaces the relaxed diagonal in the correction mobility by the relaxed momentum row sum. The predictor keeps the original diagonal mobility. Both flux and cell corrections use the new mobility. Velocity relaxation must be below unity.
- Central convection uses the arithmetic face value, giving an interior neighbor coefficient D minus half the outward flux. It is second order on smooth uniform interiors. Face Peclet numbers above two can produce negative neighbor coefficients and oscillations. Check refinement and boundedness, especially near the lid. Upwind remains the robust first-order choice.

At Re 100 on 40² with four OpenMP threads, central convection, SIMPLEC and multigrid reached 1e-7 in 690 iterations. Center velocities were (-0.19618, 0.04529). Maximum normalized corrected divergence was 2.26e-13. This combined case changes both coupling and convection, so its iteration count cannot isolate the effect of SIMPLEC.

## Performance baseline before MPI

On the M5 Max, four initial 500 × 500 sweeps at Re 100 with SIMPLEC, central convection, eight OpenMP BiCGSTAB threads and CPU multigrid took 2.14 s under cProfile. Pressure correction spent 1.63 s in the multigrid solver, including 0.34 s in its recursive cycles. The momentum predictor took 0.20 s. These timings describe startup sweeps only.

The 500 × 500 hierarchy ends at 125 × 125, leaving 15,624 unknowns after pressure pinning. A 512 × 512 mesh coarsens to 4 × 4. Compare both grids before evaluating MPI scaling. Record hierarchy setup, coarse factorization, cycle time and total time to the same tolerance.

For the planned MPI domain decomposition, check shared face fluxes across rank boundaries, retain one global pressure reference and reduce residual maxima across all ranks. Compare corrected divergence and centerline velocities with a serial run on the identical grid.
