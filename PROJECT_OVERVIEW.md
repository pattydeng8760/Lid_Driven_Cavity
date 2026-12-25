# Lid-driven cavity: project overview

Status: review and proposal only. Review date: 24 December 2026 (America/Edmonton).

## Purpose and source of truth

Revisit Patrick Deng's early finite-volume solver and develop a scientifically reliable Python implementation before extending its numerical methods, computational backends, or governing physics. Numerical correctness, physical consistency, understandable equations, and measured computational performance govern the design.

Patrick describes the project's origin as 2018. The available implementation is the confirmed review target at `../MIE1210/Assignment 4/Lid_Cavity/`; its assignment and report identify Fall 2022. There is no local Git metadata establishing an earlier revision or the transition between these dates. `Lid_Driven_Cavity/` was empty before this review and is the location for subsequent development, subject to review of these proposals. The legacy source remains in its original location.

The workspace [AGENTS.md](../AGENTS.md), [CODING_STYLE.md](../CODING_STYLE.md), [SCIENTIFIC_COMPUTING.md](../SCIENTIFIC_COMPUTING.md), and [REPOSITORY_INDEX.md](../REPOSITORY_INDEX.md) remain authoritative references. They have not been edited. In particular, organize work by physical tasks and numerical stages; use an editable runner for cases, ordinary functions for numerical kernels, and small state/workflow objects where useful. Preserve scientific attribution and recognizable equations. Do not treat defects in historical code as style conventions.

## Three objectives

1. **Modernize and establish correctness.** Reconstruct the actual discrete algorithm, isolate configuration and output, correct demonstrated numerical defects separately, define array/units contracts, and verify conservation, algebraic solves, boundary treatment, spatial accuracy, and benchmark agreement. Keep a readable Python reference implementation.
2. **Extend methods and performance.** After the baseline passes verification, introduce higher-order convection and limiters, physical time integration, alternative pressure coupling, nonuniform grids, improved linear solvers, and eventually three dimensions. Profile before optimizing. Consider C++/pybind11, OpenMP, MPI, and GPU work only against a verified reference and a defined workload.
3. **Grow into computational physics.** Add scalar/heat transport, turbulence closures, compressible flow, structural finite elements, and multiphysics only as independently verified solvers. Share infrastructure when at least two implemented uses demonstrate a common requirement. A general framework is a direction, not a justification for designing speculative abstractions now.

## Immediate scientific scope

The first reliable solver should address steady, two-dimensional, constant-property incompressible Newtonian flow in a Cartesian cavity. Retain collocated cell-centered pressure and velocity, conservative face mass fluxes, SIMPLE coupling with a correctly derived momentum interpolation, central diffusion, and first-order upwind convection as the initial robust reference. Verify rectangular array shapes early to expose indexing errors even while the primary benchmark remains square. Use double precision and a single CPU process on the Mac.

The initial numerical convention should be explicit nondimensional variables: length scaled by cavity width `L`, velocity by lid speed `U`, pressure by `rho U²`, and viscosity coefficient `1/Re`. The unit square has `L = U = rho = 1`. Dimensional input conversion can be added at the runner boundary when needed; do not retain ambiguous comments equating `1/Re` with a particular material viscosity.

A steady SIMPLE iteration is not a timestep. The first milestone makes no claim about transient accuracy, turbulent flow, three-dimensional cavity physics, or high-Reynolds-number stability. Start benchmark assessment at `Re = 100`; advance to 400 and 1000 after the baseline is sound. The legacy default `Re = 10000` is unsuitable as the first correctness gate.

## Main review conclusions

The legacy code already has useful physical decomposition, visible coefficients, sparse linear algebra, and convergence reporting. Its current numerical results are not a validated baseline. Confirmed problems include defective face-pressure interpolation, inconsistent pressure/flux corrections, a non-central scheme labelled central difference, an inactive QUICK lid source from rest, incomplete boundary semantics, and square-grid assumptions. Archived refinement data also contain mislabeled and duplicate cases.

The unchanged default executable fails with the installed SciPy API. A separate 20×20, `Re = 100`, direct-solver diagnostic run used unchanged numerical routines and only in-memory case settings. It reached the legacy convergence criterion after 1452 iterations in 7.98 seconds, but does not meet the proposed conservation and accuracy gates. These outcomes are evidence about the legacy behavior, not certification of the governing-equation solution. Details, source references, and reproduction instructions are in [LEGACY_SOLVER_REVIEW.md](LEGACY_SOLVER_REVIEW.md).

## Development philosophy

- Separate behavior-preserving restructuring, mathematical corrections, and performance work into reviewable steps. Preserve a reference for each step and record why numerical results change.
- Validate equations independently of implementation agreement. Matching two versions can preserve the same defect.
- Use shared face fluxes for both momentum transport and continuity; a small net boundary flux alone does not establish local conservation.
- Record solver failure, nonfinite values, exhausted iterations, discretization errors, and physical-model limitations distinctly.
- Prefer NumPy/SciPy and Matplotlib already familiar in the workspace. Add dependencies only for a concrete need and with approval during implementation.
- Preserve original-author credits and the legacy evidence. Keep plots read-only with respect to solution arrays, and save data with the exact case and numerical configuration.
- Treat benchmark comparison as numerical verification. Experimental validation requires separate physical evidence and uncertainty estimates.

## Deliverables and review decisions

| Document | Purpose |
|---|---|
| [LEGACY_SOLVER_REVIEW.md](LEGACY_SOLVER_REVIEW.md) | Actual algorithm, numerical/software findings, execution evidence, source locations |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Initial modules, numerical contracts, and reasons to defer abstractions |
| [VALIDATION.md](VALIDATION.md) | Verification cases, benchmark provenance, quantitative proposed acceptance gates |
| [ROADMAP.md](ROADMAP.md) | Ordered stages, dependencies, evidence, and completion criteria |

Review the collocated SIMPLE choice, initial upwind baseline, proposed acceptance thresholds, and phased scope before implementation. Thresholds are project proposals, not results already attained or tolerances prescribed by Ghia et al.

## Optional project instructions for later review

No project-specific `AGENTS.md` has been created. If useful, a future short supplement could state:

> Preserve the original coursework snapshot. Document field locations, axis order, units, face orientation, and pressure gauge. Separate numerical changes from restructuring and optimization. Require local continuity and equation residual checks, not only residual reduction. Keep the Python implementation as the reference for additional backends. Record benchmark provenance and do not alter benchmark values to improve agreement.

This is a proposal within this document, not an adopted instruction file. This stage does not implement the architecture, modify the solver, install dependencies, or create commits.
