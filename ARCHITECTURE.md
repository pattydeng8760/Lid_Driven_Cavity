# Proposed initial architecture

Status: design for review; no implementation created. Read together with [the numerical assessment](LEGACY_SOLVER_REVIEW.md) and [the validation gates](VALIDATION.md).

## Scientific decision

Retain a collocated finite-volume SIMPLE formulation for the first modern solver. This preserves continuity with the coursework and makes the correction of momentum interpolation an explicit, testable scientific change. A staggered MAC formulation is a reasonable future comparison, but changing variable placement now would combine a new algorithm with the modernization and obscure attribution of improvements.

Use central diffusion and first-order upwind convection initially. Introduce actual central convection and bounded higher-order reconstructions only after the low-order solver is verified. Preserve the legacy implementation externally as evidence; do not carry its incorrect formulas forward for compatibility. Existing legacy names and files remain unchanged. New internal interfaces can use descriptive snake_case without silently breaking the old entry points.

## Initial organization

The following tree is a proposal, not a request to create all modules immediately:

```text
Lid_Driven_Cavity/
    run_cavity.py             editable case settings and main()
    cavity_core/
        mesh.py               Cartesian cell/face geometry
        fields.py             small state container and initialization
        boundary.py           wall data and boundary contributions
        discretization.py     diffusion, convection, gradient, divergence
        momentum.py           momentum coefficients and relaxation
        simple.py             predictor, interpolation, pressure equation, correction
        linear_solvers.py     sparse assembly, solver calls, true linear residual
        convergence.py        equation residuals, conservation, stopping status
        output.py             arrays, metadata, history, restart data
        plotting.py           contours, streamlines, centerline comparisons
    verification/             operator and manufactured-solution checks
    benchmarks/               cited reference data and comparison drivers
```

Start with the minimum files that support clear numerical stages; a small `fields.py` can remain with `simple.py` until reused. Retain the physical sequence visible in the existing `SIMPLE_Solver`. A lightweight `CavitySolver` workflow object may hold mesh, settings, state, and `run()` if that simplifies ownership. It must not turn every stencil or equation term into a class. Numerical kernels should remain ordinary functions with explicit arguments.

The runner owns geometry, Reynolds number, discretization choice, relaxation, tolerances, solver selection, output paths, and plotting frequency. Validation of those settings occurs before allocation. Numerical modules must not import a mutable global `Input.py`. Preserve readable banners, iteration histories, stage timings, and output-path messages.

## Array and geometry contracts

Keep the legacy conceptual ordering `field[i, j] = field(x_i, y_j)` rather than introducing an unnecessary transpose during migration. Use C-contiguous `float64` arrays; `j` is contiguous. State this in docstrings and backend interfaces.

| Quantity | Shape | Meaning |
|---|---|---|
| `u`, `v`, `p`, `p_prime` | `(nx, ny)` | Cell-centered values |
| `x_cell`, `y_cell` | `(nx,)`, `(ny,)` | Strictly increasing center coordinates |
| `x_face`, `y_face` | `(nx+1,)`, `(ny+1,)` | Geometric faces including walls |
| `mass_flux_x` | `(nx+1, ny)` | One value per face, positive in +x |
| `mass_flux_y` | `(nx, ny+1)` | One value per face, positive in +y |
| `volume` | `(nx, ny)` or documented scalar | Cell measure per unit depth |

Use unambiguous `area_x` for a face normal to x and `area_y` for a face normal to y. Initially, per unit depth, `area_x = dy`, `area_y = dx`, and `volume = dx*dy`. Do not expose a freely variable depth while applying it to only some terms. A later extruded geometry must multiply every integrated term consistently by depth.

The east and west fluxes of adjacent cells are views of the same face array. This removes the need to synchronize four cell-shaped flux copies. Such a layout change is a distinct structural change with explicit conversion tests, not bundled into the first numerical repair. The conservative divergence is

```text
div_mass[i,j] = (mass_flux_x[i+1,j] - mass_flux_x[i,j]
               +mass_flux_y[i,j+1] - mass_flux_y[i,j]) / volume[i,j].
```

For sparse assembly, use `k = i*ny + j`, with north/south offsets ±1 and east/west offsets ±ny. Explicitly mask row transitions and boundary neighbors. Verify `(nx,ny) = (6,8)` and `(8,6)`; square tests alone are insufficient. A structured stencil container with five coefficients is adequate. Add wider-stencil storage only when a verified scheme needs it.

## Boundary and pressure contracts

Represent the four walls using simple named records/dictionaries with prescribed velocity. Start with impermeable stationary walls and a tangential moving lid; do not implement a universal boundary class hierarchy. West/east boundary vectors have length `ny`, south/north length `nx`.

Apply tangential wall values through the correct half-cell diffusion distance. Set normal mass flux exactly to zero at solid walls. At the top corners the lid and side-wall tangential values are discontinuous. They apply to distinct faces of the corner-adjacent control volume; there is no need to average them into a fictitious corner cell. If a plotting routine needs a corner point value, document its display convention separately.

Distinguish physical pressure treatment, pressure-correction boundary conditions, and pressure gauge. For prescribed wall-normal flux, derive the pressure-correction boundary condition so that the correction preserves that flux. Set a single `p_prime` reference to zero or constrain its mean; handle the associated matrix and right-hand side consistently. Normalize the accumulated pressure gauge separately. A closed cavity does not need an arbitrary prescribed absolute lid pressure.

## Momentum and SIMPLE remain closely connected

Keep momentum interpolation, pressure-correction assembly, and face correction in the same `simple.py` initially. They must use the same face mobility; separating them into independent configurable frameworks would make inconsistent coefficients easier to introduce.

The intended iteration is:

1. Use the current conservative face fluxes and pressure to assemble frozen-convection momentum equations.
2. Apply equation under-relaxation consistently to diagonal and source, retaining the effective diagonal needed for coupling.
3. Solve for predicted cell velocities and check both linear solves.
4. Form face mass fluxes with momentum interpolation containing the direct adjacent-cell pressure difference and a consistently weighted cell-gradient correction.
5. Assemble the pressure-correction operator from exactly the mobility used to correct those faces; impose a consistent gauge and solve it.
6. Correct face fluxes and cell velocities; under-relax pressure. Reapply prescribed wall fluxes.
7. Independently evaluate final continuity and unrelaxed nonlinear momentum residuals. Record solution increments, linear solve information, and stopping status.

For a uniform interior face, a schematic form is `u_f = interpolate(u*) + interpolate(d grad(p)) - d_f (p_N-p_P)/distance`, with `d` derived from the selected momentum/relaxation convention. This is not a license to mix interpolations: derive and test the exact coefficients, including the impact of velocity under-relaxation on the converged result. Constant and linear pressure tests, checkerboard response, gauge invariance, and the pressure-operator/flux-correction identity are mandatory.

`momentum.py` owns physical equation coefficients; `discretization.py` owns reusable geometric operations. Keep their mathematical relationship apparent. Independently recomputed conservative residuals must not simply reuse a potentially defective assembled right-hand side as their definition of correctness.

## Linear algebra and convergence

Use SciPy sparse direct solution as a small-grid reference and an explicitly selected iterative option for larger grids. Return solution, solver status, iteration information when available, and independently computed `b-Ax`. Do not call LGMRES “GMRES” in new configuration, ignore failure codes, or use a matrix determinant as a condition-number test.

Initially favor correct sparse assembly over clever reuse. After verification, cache the sparsity pattern and reuse allocated coefficient arrays; update numerical values when coefficients change. Factorization reuse requires genuinely unchanged coefficients. Pressure gauge handling must preserve the properties required by the solver; do not select conjugate gradients merely because the unmodified pressure stencil looks symmetric.

`convergence.py` separates linear error, outer nonlinear momentum residual, local continuity, global balance, and solution change. It reports `converged`, `iteration_limit`, `linear_failure`, or `nonfinite`, including a reason and last metrics. Convergence needs absolute nondimensional thresholds as well as useful relative histories. Relaxation is an iterative control, not a physical timestep.

## Output and post-processing

Save immutable snapshots with configuration, units/scales, axes, mesh counts, scheme, relaxation, linear solver tolerances, residual definitions, status, elapsed time, dependency versions, and source identity. NumPy arrays plus a small JSON metadata file are sufficient initially; HDF5 is optional when larger datasets or shared workflows justify it. Include face fluxes so continuity can be audited and a restart can preserve the coupling state.

Plots consume arrays without rotating the stored fields in place. Use coordinate vectors and a single documented transpose at the Matplotlib boundary. Extract exact geometric centerlines by interpolation, including for even cell counts. Compare values at benchmark coordinates, with velocity errors scaled by lid speed. Provide readable mathematical labels and residual plots; external LaTeX should not be required to run the solver.

## Defer until there is an implemented use

| Concern | Initial treatment | Reason to separate later |
|---|---|---|
| Temporal discretization | None: steady SIMPLE loop | Add real time state, old fields, and inner convergence for an unsteady solver |
| Alternative coupling | One verified SIMPLE path | SIMPLEC/PISO/projection requires independent derivation and comparisons |
| Nonuniform mesh | Uniform Cartesian geometry | Extend distance/area arrays after uniform operators pass |
| Generic mesh topology | No mesh inheritance framework | Introduce face ownership/connectivity for a second implemented topology |
| Computational backend | Direct calls to NumPy/SciPy functions | Add a narrow dispatch boundary when a profiled C++ kernel exists |
| Multiphysics | No general equation registry | Share geometry/output or operators only after a second solver demonstrates compatible contracts |
| Parallel execution | Serial process | Domain decomposition, halos, reductions, and distributed pressure solve require a separate design |

The eventual C++ interface should accept explicit dimensions and contiguous buffers with documented ownership. OpenMP loops, MPI halos, and GPU storage should not influence the initial scientific API beyond sensible array contracts. Compressible flow and FEM can share case/output conventions but should not be forced into the incompressible SIMPLE equation structure.
