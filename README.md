# Lid-Driven Cavity

**A collocated finite-volume implementation of the steady incompressible Navier–Stokes equations**

A translating lid drives a clockwise circulation in a closed square. Viscous shear transfers momentum from the lid to the fluid, and pressure gradients turn the flow at the side walls. This Python solver uses SIMPLE pressure–velocity coupling to enforce conservation on a uniform Cartesian mesh.

## Running a case

Use Python 3.11 or newer with NumPy and SciPy. The runner reads TOML with the standard library. From the repository root run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python -m cavity_core cavity.toml
python -m unittest -v
```

The equivalent script entry point is `python run_cavity.py cavity.toml`. Copy [cavity.toml](cavity.toml) to set up another run. Output directories resolve from the working directory. Choose a separate directory for each case because the CSV and VTU files are replaced on successful runs.

| Section | Parameters and interpretation |
|---|---|
| mesh | nx and ny count control volumes, minimum three per axis |
| fluid | re is the Reynolds number based on lid speed and cavity width |
| walls | lid is the positive horizontal speed of the upper wall |
| numerics | velocity_relaxation and pressure_relaxation lie in (0,1]. tolerance applies to all four normalized residuals. max_iterations limits SIMPLE sweeps |
| output | directory stores the results. interval sets the positive iteration spacing between terminal reports |
| compute | device selects the pressure solver. cores selects one or two CPU momentum workers |

### Compute options

```toml
[compute]
device = "cpu"
cores = 1
```

One worker factors the momentum matrix once and solves both right-hand sides. Two workers run independent SciPy sparse LU factorizations and solves concurrently in a persistent thread pool. Each factorization requires its own memory. The worker count controls application parallelism, with thread scheduling handled by the operating system.

For Apple silicon install `python -m pip install mlx` in the active environment and set `device = "gpu"`. The experimental Metal path accelerates the **pressure-correction matrix operations** using MLX conjugate gradients. Momentum LU, assembly and the outer SIMPLE loop run on CPU. The pressure operator uses five entries per cell, with zero padding at walls. CG projects out the constant mode. Each float32 correction is accumulated in float64 and shifted to the reference gauge. The CPU recomputes the true residual and accepts a norm below or equal to $\max(10^{-15},10^{-10}\Vert b\Vert_2)$, with up to six refinement passes. Failure raises an error.

For the 40² Re 100 case a single timing gave 3.01 s with one worker and 3.37 s with two. Both required 757 sweeps and produced identical fields. At 8² the CPU took 0.046 s and Metal with two workers took 1.96 s including initialization. GPU synchronization and duplicated CPU factorizations can dominate small cases. Use the serial configuration for reproducing the benchmark.

## 1. Governing equations and boundary conditions

Let $L$ denote the cavity width, $U$ the lid speed, $\rho$ the constant density and $\nu$ the kinematic viscosity. In units of $L$, $U$ and $\rho U^2$, the steady Newtonian equations are

$$
\nabla\cdot\mathbf u=0,\qquad
\nabla\cdot(\mathbf u\otimes\mathbf u)
=-\nabla p+\frac{1}{Re}\nabla^2\mathbf u,
\qquad Re=\frac{UL}{\nu}.
$$

The implementation retains the configured speed, sets $L=\rho=1$ and uses $\mu=U/Re$. Divide exported velocities by $U$ and pressure by $U^2$ for benchmark comparisons. The upper face has $(u,v)=(U,0)$ and every other wall has $(0,0)$. All normal wall fluxes vanish. The two faces adjoining each upper corner impose their own tangential data. The discontinuity produces singular corner gradients. Initial velocities, fluxes and pressure are zero.

## 2. Finite-volume discretization

For cell $P=(i,j)$ of volume $V=\Delta x\Delta y$ per unit depth, integration and the divergence theorem give the balance for either velocity component $q$,

$$
\sum_f F_f q_f=\sum_f \mu A_f (\nabla q)_f\cdot\mathbf n_f - V(\nabla p)_{q,P},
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
F_f^*=A_f\left[\overline{\mathbf u^*+d\nabla p^k}\cdot\mathbf n_f
-\bar d_f\frac{p_N^k-p_P^k}{\delta_{PN}}\right].
$$

Substituting $F_f=F_f^*+c_f(p'_P-p'_N)$ into continuity yields

$$
\sum_N c_f(p'_P-p'_N)=-\sum_f F_f^*,\qquad c_f=\frac{A_f\bar d_f}{\delta_{PN}}.
$$

Prescribed wall fluxes receive zero correction. The CPU solver eliminates the first pressure unknown to impose $p'_{0,0}=0$. Both paths apply the same face coefficients and update the cells using

$$
\mathbf u^{k+1}=\mathbf u^*-d\nabla p',\qquad p^{k+1}=p^k+\alpha_p p'.
$$

### 2.3 Iteration and stopping criteria

Each sweep assembles momentum from the corrected fluxes, predicts velocity, interpolates face flow, solves continuity for the pressure increment and corrects fields. The solver rebuilds the unrelaxed equations at the updated state. The maximum absolute momentum defects are divided by $VU^2$. Maximum absolute cell flux imbalances before and after pressure correction are divided by $VU$. All four must fall below tolerance. The iteration count measures nonlinear convergence. Physical time integration lies outside this steady formulation.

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
