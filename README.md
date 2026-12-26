# Lid-Driven Cavity

**A collocated finite-volume implementation of the steady and transient incompressible Navier–Stokes equations**

A translating lid drives a clockwise circulation in a closed square. Viscous shear transfers momentum from the lid to the fluid, and pressure gradients turn the flow at the side walls. This Python solver uses SIMPLE pressure–velocity coupling to enforce conservation on a uniform Cartesian mesh.

## Running a case

Use Python 3.10 or newer with NumPy and SciPy. The runner reads TOML with tomli on Python 3.10 and the standard library on newer versions. From the repository root run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib "tomli; python_version < '3.11'"
python -m cavity_core cavity.toml
python -m unittest -v
```

The equivalent script entry point is `python run_cavity.py cavity.toml`. Copy [cavity.toml](cavity.toml) to set up another run. Output directories resolve from the working directory. Choose a separate directory for each case because the CSV and VTU files are replaced on successful runs.

## Case workflow

The [case class](cavity_core/LidDrivenCavity.py) calls three stages in sequence.

1. `pre_process()` checks the controls, loads reference samples and initializes the mesh. The optional `[initial]` section accepts uniform `u`, `v` and `p` in m/s, m/s and Pa, each defaulting to zero. Nonzero velocities seed interior flows as $\rho u_0\Delta y$ and $\rho v_0\Delta x$. The prescribed normal wall flow stays zero. Initial flow can therefore have a local continuity defect. The pressure increment at the first cell is zero, so the initial pressure sets the gauge.
2. `coupling = "piso"` advances physical time with the [time package](cavity_core/time_stepping/piso.py). For SIMPLE and SIMPLEC, `run_simple()` advances the selected steady equations. The recorded residuals include the updated convection correction at each sweep.
3. `post_process()` exports the fields and profiles. Set `plots = true` in `[output]` to generate pressure.png, u.png, v.png, streamlines.png, vectors.png and centerlines.png with Matplotlib. Both overlays use speed as the background. The streamlines follow interpolated cell velocities. The solver uses shared face fluxes for conservation. Runs reaching the iteration cap carry an unconverged label.

The built-in comparison covers five interior samples per component at Re 100. For other Reynolds numbers the plot shows computed curves only unless you supply `reference = "reference.csv"` under `[output]`. Paths resolve from the working directory. Supply both components for the exact case Reynolds number. For example, these two Re 100 rows illustrate the format.

```csv
re,component,coordinate,velocity
100,u,0.5,-0.20581
100,v,0.5,0.05454
```

Use $y/L$ for the vertical cut of $u/U$ and $x/L$ for the horizontal cut of $v/U$. The comparison.csv file records the interpolated prediction, reference and signed difference at every matched station. Use a separate directory per case to keep comparisons distinct. The supplied Re 500 case requires its own reference data.

## Configuration reference

Use lowercase strings exactly as shown. Each example matches the supplied [cavity.toml](cavity.toml). Required entries must appear in the case file. Optional entries use the listed defaults when omitted.

| Section | Key | Example | Default | Allowed values and effect |
|---|---|---|---|---|
| mesh | `nx` | 256 | Required | Integer ≥ 3, cells along x |
| mesh | `ny` | 256 | Required | Integer ≥ 3, cells along y |
| fluid | `density` | 1.0 | Required | Positive density [kg/m³] |
| fluid | `dynamic_viscosity` | 0.002 | Required | Positive dynamic viscosity [Pa·s] |
| walls | `lid_velocity` | 1.0 | Required | Positive horizontal lid speed [m/s]. The other walls are stationary |
| numerics | `coupling` | `"simple"` | `"simple"` | `"simple"`, `"simplec"` or `"piso"` |
| numerics | `convection` | `"central"` | `"upwind"` | `upwind`, `central`, `linear_upwind`, `muscl`, `quick`, `limited_quick`, `tvd` |
| numerics | `velocity_relaxation` | 0.7 | Steady only | SIMPLE accepts (0, 1]. SIMPLEC requires (0, 1) and positive relaxed row sums |
| numerics | `pressure_relaxation` | 0.3 | Steady only | (0, 1] for either coupling |
| numerics | `residual` | `"normalized_rms"` | `"max"` | Startup-normalized RMS or absolute scaled maximum |
| numerics | `tolerance` | 1e-4 | Required | Positive threshold for all four normalized residuals |
| numerics | `max_iterations` | 1000 | Steady only | Positive integer. At the limit the solver warns and saves the latest fields |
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

### 1.1 Dimensional formulation

The square has width $L=1$ m and unit depth. The fluid is Newtonian with constant density $\rho$ and dynamic viscosity $\mu$. Let $\mathbf{u}=(u,v)$ denote velocity and $p$ gauge pressure. With no body force, steady mass conservation and momentum balance are

$$
\nabla\cdot\mathbf{u}=0. \tag{1}
$$

$$
\rho(\mathbf{u}\cdot\nabla)\mathbf{u}=-\nabla p+\mu\nabla^2\mathbf{u}. \tag{2}
$$

Using (1) in (2) gives the conservative form used for integration. The components of the convective tensor $\rho\mathbf{u}\mathbf{u}$ are $\rho u_i u_j$.

$$
\nabla\cdot(\rho\mathbf{u}\mathbf{u})+\nabla p-\nabla\cdot(\mu\nabla\mathbf{u})=\mathbf{0}. \tag{3}
$$

The lid translates to the right at speed $U$. Each wall face receives its own velocity, including the two faces adjoining each upper corner.

$$
\mathbf{u}(x,L)=(U,0),\qquad 0<x<L. \tag{4}
$$

$$
\mathbf{u}=\mathbf{0}\quad\text{on the bottom and side walls}. \tag{5}
$$

The discontinuous tangential velocity at the lid ends creates singular corner gradients. The first cell sets the pressure gauge. Only pressure differences enter momentum.

The solver reads density in kg/m³, dynamic viscosity in Pa·s and lid velocity in m/s. It derives the Reynolds number for reporting and reference selection,

$$
Re=\frac{\rho U L}{\mu}. \tag{6}
$$

For example, density 1, lid velocity 1 and viscosity 0.002 give Re 500. The initial cell velocity can differ from the prescribed wall velocity. VTU stores dimensional fields. For similarity comparisons, scale velocity by $U$ and gauge pressure by $\rho U^2$.

### 1.2 Weak form

Let $\Omega$ be the fluid domain with outward unit normal $\mathbf{n}$. Multiply (1) by a scalar test function $s$ and (3) by a vector test function $\mathbf{w}$. For prescribed velocity, take $\mathbf{w}$ to vanish on the walls. Integrating continuity gives

$$
\int_\Omega s\,\nabla\cdot\mathbf{u}\,dV=0. \tag{7}
$$

Integrating each momentum term by parts and using the zero test trace gives

$$
\int_\Omega \mu\nabla\mathbf{u}:\nabla\mathbf{w}\,dV
-\int_\Omega \rho(\mathbf{u}\mathbf{u}):\nabla\mathbf{w}\,dV
-\int_\Omega p\,\nabla\cdot\mathbf{w}\,dV=0. \tag{8}
$$

The double contraction sums products of corresponding tensor entries. For example, the convective integrand is $\rho u_i u_j\partial w_i/\partial x_j$ with repeated indices summed. Equation (8) is the formal velocity–pressure weak statement. For the discontinuous lid, one may first smooth the endpoint data and take the sharp-lid limit away from the corners.

### 1.3 From weak balance to control volumes

For finite volumes, integrate (1) and (3) over each cell before discarding boundary terms. Equivalently, use a cell indicator as a weight in the integral balance, interpreted through its jump at the cell boundary. For a constant vector test direction inside the cell, the derivative contributions reduce to the face fluxes. Interior cell boundaries retain their surface terms even though the external test trace in (8) vanished.

$$
\int_{\partial V_P}\rho\mathbf{u}\cdot\mathbf{n}\,dA=0. \tag{9}
$$

$$
\int_{\partial V_P}\rho\mathbf{u}(\mathbf{u}\cdot\mathbf{n})\,dA
= -\int_{\partial V_P}p\mathbf{n}\,dA
+\int_{\partial V_P}\mu(\nabla\mathbf{u})\mathbf{n}\,dA. \tag{10}
$$

## 2. Finite-volume discretization

The cell $P=(i,j)$ has volume $V=\Delta x\Delta y$ per unit depth. On the unit square the x-normal face area is $\Delta y$ and the y-normal area is $\Delta x$. Define the outward integrated mass flow by midpoint quadrature,

$$
F_f=\rho A_f\mathbf{u}_f\cdot\mathbf{n}_f. \tag{11}
$$

Equation (9) then gives the discrete continuity equation. The stored flows point toward increasing coordinates.

$$
\sum_f F_f=F_e-F_w+F_n-F_s=0. \tag{12}
$$

For either component $q=u,v$, use $x_q=x,y$ respectively. Approximate the integrated pressure force in (10) with the cell gradient and evaluate diffusion along the outward normal.

$$
\sum_f F_f q_f=\sum_f \mu A_f\left(\frac{\partial q}{\partial n}\right)_f
-V\left(\frac{\partial p}{\partial x_q}\right)_P. \tag{13}
$$

### 2.1 Stencil and momentum coefficients

For a row of cells ordered west, center, east, the centered first derivative at the center is

$$
\left(\frac{\partial q}{\partial x}\right)_P
\approx \frac{1}{2\Delta x}
\begin{bmatrix}-1&0&1\end{bmatrix}
\begin{bmatrix}q_W\\q_P\\q_E\end{bmatrix}. \tag{14}
$$

The first and last cell gradients use $[-3,4,-1]/(2\Delta x)$ and $[1,-4,3]/(2\Delta x)$ respectively on three consecutive samples ordered by increasing x. The corresponding y formulas use $\Delta y$. The compact pressure gradient at the east face spans one spacing,

$$
\left(\frac{\partial p}{\partial x}\right)_e
\approx \frac{1}{\Delta x}\begin{bmatrix}-1&1\end{bmatrix}
\begin{bmatrix}p_P\\p_E\end{bmatrix}. \tag{15}
$$

Differencing two such face gradients yields the second derivative,

$$
\left(\frac{\partial^2 q}{\partial x^2}\right)_P
\approx \frac{1}{\Delta x^2}\begin{bmatrix}1&-2&1\end{bmatrix}
\begin{bmatrix}q_W\\q_P\\q_E\end{bmatrix}. \tag{16}
$$

Moving diffusion to the left of (13) gives positive diagonal entries. For an interior face shared with neighbor $N$ the diffusive conductance is

$$
D_f=\frac{\mu A_f}{\delta_{PN}}. \tag{17}
$$

At a wall the distance is half a cell spacing. The wall adds $D_w$ to the diagonal and $D_w q_w$ to the source.

$$
D_w=\frac{2\mu A_w}{\Delta n}. \tag{18}
$$

Using (11) with the outward sign for each cell, the first-order upwind and central neighbor coefficients are respectively

$$
a_N^{UD}=D_f+\max(-F_f,0). \tag{19}
$$

$$
a_N^{CD}=D_f-\frac{F_f}{2}. \tag{20}
$$

Both schemes retain the net outflow in the main diagonal, even when the predictor has a continuity defect.

$$
a_P=\sum_{f\,\mathrm{internal}}(a_N+F_f)+\sum_w D_w. \tag{21}
$$

For pure interior diffusion, (17) and (21) give $a_P=2\mu(\Delta y/\Delta x+\Delta x/\Delta y)$. With north at the top the assembled cell stencil is

$$
\begin{bmatrix}
0&-a_N&0\\
-a_W&a_P&-a_E\\
0&-a_S&0
\end{bmatrix}. \tag{22}
$$

In (22) the subscript N denotes north. In neighbor sums it denotes any adjacent cell. Flattening with $k=i n_y+j$ places west, south, center, north and east on offsets $-n_y,-1,0,1,n_y$. For the integrated source define

$$
b_P^k=\sum_w D_w q_w-V\left(\frac{\partial p^k}{\partial x_q}\right)_P. \tag{23}
$$

Under-relaxation with factor $\alpha_u$ changes the predictor diagonal and adds the matching old-velocity term to preserve the fixed point,

$$
\frac{a_P}{\alpha_u}q_P^* - \sum_N a_N q_N^*
=b_P^k+\frac{1-\alpha_u}{\alpha_u}a_P q_P^k. \tag{24}
$$

Both velocities use the same matrix (22). The deferred schemes below add their explicit flux correction to (23) before solving (24).

### 2.2 Convective transport and reconstruction

The momentum equations transport two scalars, $q=u$ and $q=v$, with a common face mass flux. On a face oriented in the positive coordinate direction let $F$ denote the signed integrated mass flow. For $F>0$ the left cell supplies the upstream state. For $F<0$ the right cell supplies it. Write $UU,U,D$ for the second upstream, upstream and downstream cells in the local flow direction. In this subsection the subscript $U$ identifies a cell. The standalone scalar $U$ remains the lid speed.

$$
a=q_U-q_{UU} \tag{25}
$$

$$
b=q_D-q_U \tag{26}
$$

$$
q_f=q_U+\delta q_f \tag{27}
$$

$$
C_f=F q_f \tag{28}
$$

The increments have units of velocity. Reversing the flow reverses the stencil and both difference signs. The final multiplication retains the original signed flux. A face with zero mass flow contributes zero convective transport.

#### First-order upwind and second-order central differencing

Upwind sets $\delta q_f=0$. Central interpolation sets $\delta q_f=b/2$. To see how upwind changes the equation, write its flux in coordinate order with left and right states $q_L,q_R$,

$$
Fq_f^{UD}=\frac{F}{2}(q_L+q_R)-\frac{|F|}{2}(q_R-q_L) \tag{29}
$$

The second term acts like diffusion with conductance $|F|/2$. Central differencing removes this term. Its neighbor coefficient is $D_f-F_f/2$ for outward flux $F_f$. At a face Péclet number $|F_f|/D_f>2$ one adjacent cell loses a positive neighbor coefficient. Check for oscillations under these conditions.

#### Linear upwind

Taylor expansion from the upstream center to a face half a spacing $h$ away gives

$$
q_f=q_U+\frac{h}{2}\left(\frac{\partial q}{\partial s}\right)_U+O(h^2) \tag{30}
$$

$$
\delta q_f=\frac{a+b}{4} \tag{31}
$$

Here $s$ increases downstream. The centered gradient uses $(q_D-q_{UU})/(2h)$. The reconstruction reproduces an affine profile exactly. At a local extremum the centered slope can extrapolate outside the adjacent cell range.

#### MUSCL with Van Leer limiting

MUSCL reconstructs a piecewise linear state in each cell. The Van Leer slope uses the harmonic mean of two like-signed slopes. Multiplying by the half-cell distance gives

$$
\delta q_f=\begin{cases}
ab/(a+b), & ab>0,\\
0, & ab\leq0.
\end{cases} \tag{32}
$$

Equal differences recover $b/2$. A reversal or plateau returns the upstream value. This also avoids dividing by a zero downstream difference.

#### QUICK

Interpolate a parabola through point samples at $s/h=-1,0,1$ and evaluate it at $1/2$. The Lagrange basis gives

$$
q_f^{Q}=-\frac18q_{UU}+\frac68 q_U+\frac38 q_D \tag{33}
$$

$$
\delta q_f^{Q}=\frac{a+3b}{8} \tag{34}
$$

The negative upstream weight in (33) permits overshoots. Third-order point interpolation for smooth samples alone does not establish third-order accuracy of the entire finite-volume solution. Diffusion, pressure gradients, wall closures and the interpretation of cell averages also affect the order.

#### Limited QUICK

This implementation limits the quadratic increment by both adjacent differences. For $ab>0$ it uses

$$
\delta q_f=\mathrm{sign}(b)\min\left(\left|\delta q_f^Q\right|,|a|,|b|\right) \tag{35}
$$

For $ab\leq0$ the increment vanishes. The face value lies between $q_U$ and $q_D$. For a smooth linear profile the bound leaves the quadratic interpolation unchanged.

#### TVD with Superbee limiting

For a nonzero downstream difference define the ratio $r=a/b$. The Superbee limiter is

$$
\phi(r)=\max\{0,\min(2r,1),\min(r,2)\} \tag{36}
$$

$$
\delta q_f=\frac12 b\phi(r) \tag{37}
$$

The [face routines](cavity_core/convection.py) evaluate the equivalent signed minimum and maximum operations without dividing by $b$. The increment is zero on a plateau. Superbee can retain steeper slopes than Van Leer. The one-dimensional limiter bounds reconstructed states along each coordinate line. The full coupled two-dimensional iteration has no general TVD guarantee.

#### Conservative deferred correction

All five added reconstructions use the implicit upwind stencil. For a frozen advecting flow the high-order correction enters the momentum source at sweep $k$,

$$
\mathbf{A}_{UD}^k\mathbf{q}^{*}
=\mathbf{b}^k-\left[\sum_f F_f^k\delta q_f^k\right]_P \tag{38}
$$

where the bracket denotes a vector of outward sums over all cells and $\mathbf{q}$ contains one component at all cell centers. Equation relaxation then adds the diagonal and source contributions of Eq. (24). One x-face correction is subtracted from its western cell source and added to its eastern neighbor. The y-face operation follows the same convention. Summing over the domain cancels every interior increment. Rebuilding the correction from the updated fields in the momentum residual measures the selected nonlinear equation.

At a wall-adjacent interior face a missing upstream sample is supplied by $q_G=2q_w-q_P$, obtained by linear interpolation through the prescribed wall value. The wall itself carries zero convective flow. The lid contributes to horizontal momentum by diffusion. Its discontinuous junction with the side walls limits smooth-field accuracy estimates near the corners.

### 2.3 Momentum interpolation and pressure correction

For an interior face oriented from $P$ toward $N$, let the overbar denote arithmetic interpolation and $d_P=\alpha_u V/a_P$. The Rhie–Chow face predictor uses a compact pressure difference to couple alternating cell pressures to continuity,

$$
F_f^*=\rho A_f\left[\overline{\mathbf{u}^*+d\nabla p^k}\cdot\mathbf{n}_f
-\bar d_f\frac{p_N^k-p_P^k}{\delta_{PN}}\right] \tag{39}
$$

Using the predicted flow from (39), substituting $F_f=F_f^*+c_f(p'_P-p'_N)$ into continuity yields

$$
\sum_N c_f(p'_P-p'_N)=-\sum_f F_f^* \tag{40}
$$

$$
c_f=\frac{\rho A_f\bar d_f}{\delta_{PN}} \tag{41}
$$

Prescribed wall fluxes receive zero correction. The CPU solver eliminates the first pressure unknown to impose $p'_{0,0}=0$. Both paths apply the same face coefficients and update the cells using

$$
\mathbf{u}^{k+1}=\mathbf{u}^*-d\nabla p' \tag{42}
$$

$$
p^{k+1}=p^k+\alpha_p p' \tag{43}
$$

For SIMPLEC, replace the correction mobility in (41) and (42) by the volume divided by the relaxed row sum. The predictor inside the overbar of (39) keeps its original diagonal mobility.

$$
d_P^{C}=\frac{V}{a_P/\alpha_u-\sum_N a_N}. \tag{44}
$$

Equation (40) has the stencil (22) with neighbor weights from (41) and the diagonal below. Impermeable walls add zero correction coefficients.

$$
a_P^{p'}=\sum_{f\,\mathrm{internal}}c_f. \tag{45}
$$

### 2.4 Assembled matrix and solution sequence

Let $N_c=n_x n_y$ and order the cell unknowns by $k=i n_y+j$. In (22) write the diagonal as $a_k$ and the positive neighbor weights as $e_k,w_k,n_k,s_k$ (a central coefficient may change sign). Each block below contains a line of $n_y$ cells. The matrix obtained by stacking all the control-volume equations is

$$
\mathbf{A}=
\begin{bmatrix}
\mathbf{B}_0&-\mathbf{E}_0& & \\
-\mathbf{W}_1&\mathbf{B}_1&-\mathbf{E}_1& \\
&\ddots&\ddots&\ddots\\
&&-\mathbf{W}_{n_x-1}&\mathbf{B}_{n_x-1}
\end{bmatrix}. \tag{46}
$$

The east and west blocks are diagonal. With local row indices $j$ and the x index suppressed, the diagonal block is

$$
\mathbf{B}_i=
\begin{bmatrix}
a_0&-n_0&&\\
-s_1&a_1&-n_1&\\
&\ddots&\ddots&\ddots\\
&&-s_{n_y-1}&a_{n_y-1}
\end{bmatrix}. \tag{47}
$$

Missing neighbors have zero coefficients. In particular the last north entry of a line cannot connect to the first south entry of the next line. The momentum predictor of (24) assembles one relaxed operator and a pair of source columns. Bold column symbols below denote the samples of a single component over all cells.

$$
\mathbf{A}_r=\mathbf{A}+(1/\alpha_u-1)\operatorname{diag}(\mathbf{A}). \tag{48}
$$

$$
\mathbf{A}_r
\begin{bmatrix}\mathbf{u}^{*}&\mathbf{v}^{*}\end{bmatrix}
=\begin{bmatrix}\mathbf{b}_{u,r}&\mathbf{b}_{v,r}\end{bmatrix}. \tag{49}
$$

In (48) the diagonal operator returns a diagonal matrix. The columns in (49) include wall forcing, pressure force, relaxation and any explicit increment from (38). For fixed advecting fluxes, the coupled linearized problem can also be written in block form. Let $\mathbf{G}_x,\mathbf{G}_y$ denote integrated pressure gradients and $\mathbf{D}_x,\mathbf{D}_y$ the face-interpolated mass balance operators. The block $\mathbf{C}$ represents the pressure terms in the face interpolation (39), including the compact pressure jump. With known sources grouped on the right, the system has the structure

$$
\begin{bmatrix}
\mathbf{A}_r&\mathbf{0}&\mathbf{G}_x\\
\mathbf{0}&\mathbf{A}_r&\mathbf{G}_y\\
\mathbf{D}_x&\mathbf{D}_y&\mathbf{C}
\end{bmatrix}
\begin{bmatrix}\mathbf{u}\\\mathbf{v}\\\mathbf{p}\end{bmatrix}
=
\begin{bmatrix}\mathbf{s}_u\\\mathbf{s}_v\\\mathbf{0}\end{bmatrix}. \tag{50}
$$

Eliminating the velocities formally gives the pressure Schur complement,

$$
\mathbf{S}=\mathbf{C}-\mathbf{D}_x\mathbf{A}_r^{-1}\mathbf{G}_x
-\mathbf{D}_y\mathbf{A}_r^{-1}\mathbf{G}_y. \tag{51}
$$

The solver avoids forming the dense inverse in (51). It predicts velocity with (49), then approximates the velocity response with the diagonal or row-sum mobility. Let $\mathbf{B}$ map oriented internal flows to outward cell sums, with one +1 and one −1 per face column. Equations (40)–(41) produce the sparse pressure system

$$
\mathbf{L}_p\mathbf{p}'=-\mathbf{B}\mathbf{F}^{*}. \tag{52}
$$

$$
\mathbf{L}_p=\mathbf{B}\operatorname{diag}(c_f)\mathbf{B}^{T}. \tag{53}
$$

Each face adds $c_f$ to both diagonals and $-c_f$ to both cross entries. Thus (46) also describes pressure with weights (41) and (45). For positive mobilities the pressure matrix is symmetric positive semidefinite with a constant null mode. The pressure gauge removes that ambiguity. After solving (52), the shared flow becomes

$$
\mathbf{F}=\mathbf{F}^{*}+\operatorname{diag}(c_f)\mathbf{B}^{T}\mathbf{p}'. \tag{54}
$$

Multiplying (54) by $\mathbf{B}$ recovers zero imbalance to the accuracy of (52). This identity explains why the face correction and pressure matrix must use exactly the same conductance.

#### Linear algebra in each sweep

| Equation | Solver | Computational operation |
|---|---|---|
| (49), CPU LU | SciPy SuperLU | Permute and factor the sparse matrix, then substitute both velocity columns with one factorization for one worker. Two LU workers factor independently. |
| (49), CPU BiCGSTAB | OpenMP C++ | Apply the five diagonals directly to interleaved velocity pairs. Jacobi preconditioning divides by the relaxed diagonal. Independent component recurrences share stencil data. Python verifies the sparse residual. |
| (52), direct | Sparse LU | Remove the gauge row and column and solve the remaining system. Restore the zero increment at the first cell. |
| (52), CPU multigrid | V-cycles | Smooth by weighted Jacobi, restrict the defect, solve a pinned coarse problem and prolong the correction. Recheck the full continuity equation. |
| (52), Metal | Mixed precision CG | Remove the constant mode, solve on the GPU and refine using the double-precision residual on CPU. |

Advection generally makes (49) nonsymmetric. Conjugate gradients instead apply to the symmetric pressure operator on the mean-free subspace. A direct factorization costs memory for fill-in. BiCGSTAB trades that storage for repeated matrix-vector products and reductions. The pressure operator and its coefficients are shared by steady and physical-time calculations.

### 2.5 Steady iteration and stopping criteria

Each sweep assembles momentum from the corrected fluxes, predicts velocity, interpolates face flow, solves continuity for the pressure increment and corrects fields. The solver rebuilds the unrelaxed equations at the updated state. With `residual = "normalized_rms"`, take the root mean square across cells for each momentum defect and predicted divergence. Divide each by its own largest RMS over the first five sweeps, following the [STAR-CCM+ startup normalization convention](https://community.sw.siemens.com/s/article/What-is-the-difference-between-normalized-and-un-normalized-residuals-Which-one-should-I-be-using). During startup use the running peak. A zero reference uses unity. Convergence checks begin at sweep five. A value of 1e-4 represents a four-decade reduction from that equation's reference.

With `residual = "max"`, use maximum absolute momentum defects divided by $\rho V U^2$ and maximum predicted flow imbalance divided by $\rho V U$. Both modes retain the maximum corrected cell divergence scaled by lid speed as a local conservation check. All four must fall below tolerance. The iteration count measures nonlinear convergence. PISO checks the time-discrete equations in Section 3.

## 3. Physical time integration with PISO

To run a transient case, copy cavity.toml to transient.toml. Change the existing coupling under [numerics] to `coupling = "piso"`, use a separate output directory and set the initial velocities to zero for lid startup. Run `python run_cavity.py transient.toml`. SIMPLE and SIMPLEC ignore [time].

```toml
[time]
method = "backward_euler"
dt = 0.0005
steps = 100
cfl_limit = 0.8
correctors = 2
max_outer = 20
inner_tolerance = 1e-9
save_interval = 10
```

The [time package](cavity_core/time_stepping/piso.py) reuses the steady spatial assembly, gradients, momentum backends and flux projection. The physical timestep replaces steady diagonal relaxation. The numerics section still supplies the convection scheme and the corrected divergence tolerance. Steady residual normalization, relaxation and sweep limits apply to steady runs only. PISO advances the requested number of fixed steps. Reaching the final time establishes completion, even when the fluid is still evolving.

### 3.1 Unsteady momentum balance

Add local acceleration to (2) while retaining incompressibility (1),

$$
\rho\frac{\partial\mathbf{u}}{\partial t}+\rho(\mathbf{u}\cdot\nabla)\mathbf{u}
=-\nabla p+\mu\nabla^2\mathbf{u}. \tag{55}
$$

The corresponding addition to the left side of the weak form (8) is

$$
\int_\Omega \rho\mathbf{w}\cdot\frac{\partial\mathbf{u}}{\partial t}\,dV. \tag{56}
$$

With fixed control volumes and constant density, integrating (56) with the cell weight adds the cell mass times the rate of change of velocity to (13). Write $\mathbf{Q}$ for the two velocity columns and $\mathbf{H}$ for the integrated wall source minus the assembled convection and diffusion operator applied to the state. This includes the explicit reconstruction term from (38). Let $\mathbf{G}$ return the two integrated pressure-gradient columns. At unit depth the cell mass is $M=\rho V$.

$$
M\frac{d\mathbf{Q}}{dt}=\mathbf{H}(\mathbf{Q},\mathbf{F})-\mathbf{G}p. \tag{57}
$$

The pressure enforces (12) at every stage. Define $h$ as the stage duration and $\mathbf{K}$ as the known force contribution. The common stage equation is

$$
\frac{M}{h}(\mathbf{Q}^{s}-\mathbf{Q}^n)=\mathbf{K}+\theta\mathbf{H}^{s}-\mathbf{G}\pi. \tag{58}
$$

The pressure $\pi$ enforces the stage constraint. It has units of Pa and is defined up to a constant. Here $n$ indicates an accepted physical state, not an inner correction. The projection solves for a stage pressure, so an exported pressure can represent an interval average even when the velocity is at the step endpoint.

### 3.2 Five fixed-step formulas

The following formulas define the force on the right of (58) before subtracting pressure. Every stage includes the pressure projection in Section 3.3.

**Forward Euler** (`forward_euler`) evaluates all spatial terms at the old state. With $h=\Delta t$ and $\theta=0$ the update is first order.

$$
\mathbf{K}=\mathbf{H}^n. \tag{59}
$$

**Backward Euler** (`backward_euler`) uses $h=\Delta t$, zero known force and $\theta=1$. The new velocity and corrected transporting fluxes enter the spatial operator. The first-order implicit formula damps fast viscous modes.

$$
M(\mathbf{Q}^{n+1}-\mathbf{Q}^n)/\Delta t=\mathbf{H}^{n+1}-\mathbf{G}\pi. \tag{60}
$$

**Explicit midpoint Runge–Kutta** (`rk2`) first projects a half-step from the old state. Reassemble transport using the midpoint velocities and corrected face fluxes. The final stage starts from the original state, with $\theta=0$ for both stages.

$$
\mathbf{Q}^{n+1/2}=\mathbf{Q}^n+\frac{\Delta t}{2M}(\mathbf{H}^n-\mathbf{G}\pi_1). \tag{61}
$$

$$
\mathbf{Q}^{n+1}=\mathbf{Q}^n+\frac{\Delta t}{M}(\mathbf{H}^{n+1/2}-\mathbf{G}\pi_2). \tag{62}
$$

**Second-order Adams–Bashforth** (`ab2`) integrates a linear extrapolation through the two most recent transport forces. One Forward Euler step supplies the missing startup history. Only one additional force array of shape (nx*ny, 2) is retained.

$$
\mathbf{K}=\frac32\mathbf{H}^n-\frac12\mathbf{H}^{n-1}. \tag{63}
$$

**Crank–Nicolson** (`crank_nicolson`) approximates the force integral by the trapezoidal rule with $\theta=1/2$. The old force stays frozen throughout the implicit corrections. Weak damping of stiff modes can produce temporal oscillations after an abrupt startup.

$$
M(\mathbf{Q}^{n+1}-\mathbf{Q}^n)/\Delta t
=\frac{\mathbf{H}^n+\mathbf{H}^{n+1}}{2}-\mathbf{G}\pi. \tag{64}
$$

### 3.3 PISO predictor and neighbor corrections

At each implicit pass freeze the current face flow and deferred terms. Write the resulting transport as a source minus the momentum matrix acting on velocity. The transient diagonal shifts the stencil (46),

$$
\mathbf{A}_t=\frac{M}{h}\mathbf{I}+\theta\mathbf{A}. \tag{65}
$$

$$
\mathbf{A}_t\mathbf{Q}^*=\frac{M}{h}\mathbf{Q}^n+\mathbf{K}+\theta\mathbf{b}-\mathbf{G}\pi. \tag{66}
$$

Here the source excludes pressure. Explicit transport makes (65) diagonal and (66) reduces to a division. Implicit methods use the configured LU or BiCGSTAB solver. Define the integrated nonpressure force on the predictor,

$$
\mathbf{J}=\mathbf{K}+\theta(\mathbf{b}-\mathbf{A}\mathbf{Q}^*). \tag{67}
$$

For each internal face, retain the accepted normal flow and interpolate the change in velocity due to (67). The compact pressure gradient uses the physical stage duration. This preserves the temporal scaling of the face equation as the momentum coefficients change.

$$
F_f^*=F_f^n+\rho A_f\overline{\mathbf{J}/(M/h)}\cdot\mathbf{n}_f
-h A_f\frac{\pi_N-\pi_P}{\delta_{PN}}. \tag{68}
$$

The first correction uses (52)–(54) with the following local response in (41),

$$
d_P=V/(\mathbf{A}_t)_{PP}. \tag{69}
$$

Apply (42) and (43) with full pressure increments. Let $\mathbf{D}$ denote the diagonal of (65) and $\delta\mathbf{Q}$ the last cell change. Neglecting the off-diagonal response in the first correction leaves a neighbor contribution. Subsequent PISO passes predict that contribution by

$$
\boldsymbol{\eta}=\mathbf{D}^{-1}(\mathbf{D}-\mathbf{A}_t)\delta\mathbf{Q}. \tag{70}
$$

Add the interpolated normal part of (70) times density and face area to the corrected flow. Solve (52) again and add the neighbor increment and pressure response to the cell velocity. The explicit operator gives zero in (70), so one projection per explicit stage suffices. The implicit predictor uses `correctors` projections per pass, including the first.

For implicit methods repeat (65)–(70) with refreshed transport until both the maximum integrated momentum defect divided by $MU/h$ and the largest change in normal face speed divided by $U$ are below `inner_tolerance`. If `max_outer` is exhausted the run raises an error before saving that step. For a time refinement study tighten the inner tolerance until the differences between timesteps dominate algebraic error.

### 3.4 Timestep selection and output

The [preprocessor](cavity_core/LidDrivenCavity.py) checks the initial fields, including the lid even for a quiescent start. Interior normal mass flows and cell speeds give two estimates of the advective rate,

$$
R_c=\frac{\max(U,\max_P|u_P|)}{\Delta x}+\frac{\max_P |v_P|}{\Delta y}. \tag{71}
$$

$$
R_f=\frac{\max |F_x|+\max |F_y|}{\rho V}. \tag{72}
$$

$$
C=\Delta t\max(R_c,R_f). \tag{73}
$$

Backward Euler and Crank–Nicolson use a fixed advective CFL ceiling of 500 and ignore `time.cfl_limit`. Explicit schemes default to 1.0 and accept a lower ceiling. For explicit transport the corner cell sees two half-spacing wall diffusion terms. Its largest diffusive diagonal divided by cell mass supplies the additional rate

$$
R_\nu=3\frac{\mu}{\rho}\left(\frac{1}{\Delta x^2}+\frac{1}{\Delta y^2}\right). \tag{74}
$$

Forward Euler and midpoint RK2 require the following estimate, with a safety factor $s=1$. AB2 uses $s=2$ for its shorter negative-real stability interval.

$$
s\Delta t\left[\max(R_c,R_f)+R_\nu\right]\le C_{\mathrm{limit}}. \tag{75}
$$

The implicit methods retain the advective cap for time resolution and nonlinear convergence. The check repeats before each step, at the RK midpoint and before accepting the final state. A violation stops the fixed-step run with an estimated upper timestep. This is a screening bound. Explicit Euler with centered pure advection can amplify disturbances even at small Courant numbers. Use upwind for initial explicit studies and verify timestep independence for each reconstruction.

Start a lid impulse with zero interior velocity. If supplied interior flows violate (12), the runner projects them onto the closed-cavity constraint before starting the clock and restores the configured initial pressure gauge. A uniform horizontal field in a sealed box can lose most of its speed under this projection.

| Time key | Meaning |
|---|---|
| method | One of the five strings in Section 3.2 |
| dt | Positive fixed physical step in seconds |
| steps | Positive number of advances. Final time is steps times dt |
| cfl_limit | Explicit only, (0, 1] with default 1.0. Implicit ceiling fixed at 500 |
| correctors | At least two pressure passes per implicit predictor |
| max_outer | Positive cap on nonlinear predictor passes per implicit step |
| inner_tolerance | Positive normalized momentum and face-change threshold |
| save_interval | Positive spacing between snapshots in steps. The final state is always included |

### Transient animation

PISO writes three looping GIFs under `animations/` in the case directory when `output.gif = true`. Steady SIMPLE and SIMPLEC skip animation. Set `gif_fps = 20` under `[output]` for 50 ms per frame. Every frame identifies the physical timestep number and elapsed simulation time in seconds.

| File | Quantity |
|---|---|
| `velocity.gif` | Speed scaled by lid speed with velocity arrows |
| `streamlines.gif` | Instantaneous velocity streamlines over speed |
| `pressure.gif` | Gauge pressure scaled by density and squared lid speed, with a symmetric color range updated each frame |

Speed uses a fixed range from zero to one. The solver renders directly into the GIF streams and retains the final PNGs and ParaView data.

The animation follows `time.save_interval` and includes the last step. For example, 100 steps saved every 10 steps give 10 frames. Use a smaller interval if you want more frames. Playback accepts integer rates from 1 to 50 frames per second, rounded to GIF timing precision. With no explicit GIF flag, the animation follows `output.plots`. Steady runs skip animation.

Each accepted PISO step prints `u_residual`, `v_residual` and `continuity` and saves them in history.csv. The momentum values are the maximum absolute component defects of (58) after the final projection, divided by $MU/\Delta t$. Continuity is the maximum corrected absolute divergence times $L/U$. The dimensional maximum divergence remains available in 1/s. These transient metrics use fixed scales independent of the steady startup RMS option. Explicit stage defects can approach roundoff even with significant time discretization error.

PISO reports two elapsed times per accepted step in the terminal, log and `history.csv`. `step_wall_s` covers the current step including scheduled snapshot output. `run_wall_s` measures elapsed time since case startup through the same instant, including setup and previous reporting. The final run summary also includes post-processing. Physical simulation time is stored separately in `time_s`.


Open flow.pvd in ParaView for physical-time animation. history.csv stores step, seconds, end-of-step advective CFL, outer passes, maximum corrected divergence and kinetic energy per depth.  Numerical snapshots use the save interval. Final contours and CSV profiles use the last accepted state. The steady Ghia overlay is suppressed in transient runs.

### 3.5 Temporal verification

Run `python -m unittest test_time`. On the same 8 × 6 mesh at Re 10, compare the combined velocity vector at 0.08 s using 16, 32 and 64 steps. Define the observed temporal order by

$$
p_t=\log_2\left(\frac{\Vert\mathbf{Q}_{16}-\mathbf{Q}_{32}\Vert_2}{\Vert\mathbf{Q}_{32}-\mathbf{Q}_{64}\Vert_2}\right). \tag{76}
$$

An independent test replaces spatial transport by linear drag on a discrete divergence-free vortex and compares against exponential decay at the same final time.

The measured cavity velocity orders were 1.028 for Forward Euler, 0.974 for Backward Euler, 2.057 for midpoint RK2, 2.031 for AB2 and 2.001 for Crank–Nicolson. This fixed-grid check isolates time refinement. Pressure order and spatial error require separate studies.

## 4. Implementation and visualization

The [workflow class](cavity_core/LidDrivenCavity.py) coordinates the case. The [grid](cavity_core/grid.py) holds cell arrays of shape (nx, ny) and oriented face arrays of shape (nx+1, ny) and (nx, ny+1). The sparse row index is $i n_y+j$. [Operators](cavity_core/operators.py) assemble transport and wall terms. [SIMPLE](cavity_core/simple.py) calls [linear solves](cavity_core/linear.py) and the optional [Metal kernel](cavity_core/metal.py). [Output](cavity_core/output.py) converts fields to x-fastest VTK ordering.

Open **results/solution.vtu** in ParaView, click Apply, press R and select Surface With Edges. Color by velocity Magnitude and rescale to the data range. The quadrilateral cells carry velocity, gauge pressure, signed vorticity $\partial_x v-\partial_y u$ and divergence. Vorticity uses interpolated tangential velocities and prescribed wall speeds. Divergence uses corrected normal face fluxes and should be close to roundoff.

The terminal and dated text log show settings, residuals, elapsed time and paths. history.csv records every iteration. u.csv gives the vertical centerline at x=0.5 and v.csv the horizontal centerline at y=0.5. Linear interpolation handles even meshes. Wall endpoints use prescribed velocities.

## 5. Numerical verification

### Reconstruction comparison

On 40 × 40 cells at Re 100 with SIMPLEC, velocity and pressure relaxation 0.7 and 0.3, normalized RMS tolerance 1e-6, 1200 maximum sweeps and CPU direct LU for both equations, all five reconstructions converged from rest. Maximum errors below use five interior Ghia stations per component and unit lid speed.

| Scheme | Sweeps | Max u error | Max v error | Max corrected divergence |
|---|---:|---:|---:|---:|
| linear_upwind | 685 | 0.01103 | 0.00797 | 4.16e-15 |
| muscl | 689 | 0.01141 | 0.00815 | 5.38e-15 |
| quick | 688 | 0.01173 | 0.00771 | 5.33e-15 |
| limited_quick | 689 | 0.01174 | 0.00777 | 4.60e-15 |
| tvd | 693 | 0.01011 | 0.00747 | 5.12e-15 |

These are single-grid comparisons. For observed order, use a smooth manufactured solution on successively doubled grids and evaluate the logarithm of successive error ratios divided by the logarithm of two. The lid discontinuity complicates order estimates from the cavity alone.

### Reference upwind case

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
