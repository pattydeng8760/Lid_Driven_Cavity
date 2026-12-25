# Lid-driven cavity

Run from this directory with Python 3.11+, NumPy and SciPy.

```sh
python3 run_cavity.py cavity.toml
python3 -m unittest -v
```

Copy the TOML for each case and choose a distinct output directory. All entries are required. The positive lid speed U sets the velocity scale, density and length are unity, and viscosity is U/Re. The top moves right and the other three walls are fixed. All walls are impermeable. The default case uses 40 by 40 uniform cells at Re 100.

## Numerical formulation

The solver seeks steady two-dimensional incompressible flow with constant viscosity. It integrates convection, diffusion and pressure forces over each cell per unit depth. The collocated SIMPLE loop freezes shared oriented volume fluxes, solves both relaxed momentum predictors with one sparse LU factorization, then solves for a pressure increment pinned at the first cell. Cell velocity and pressure live at cell centers. Internal normal face velocities combine averaged predictors with a mobility-weighted gradient correction and a direct two-cell pressure difference (Rhie–Chow interpolation). The relaxed cell mobility is alpha times volume divided by the original momentum diagonal. The same interpolated mobility enters the pressure matrix and flux correction. Pressure alone receives the pressure relaxation factor.

The initial scheme uses first-order donor-cell convection and centered diffusion with half-cell wall distances. Each corner cell receives contributions from both adjoining faces. Pressure gradients use centered interior and one-sided second-order edge differences. The sharp lid discontinuity limits corner accuracy.

- grid.py defines Mesh and Fields. operators.py defines wall coefficients and conservative spatial kernels. Arrays use x first, y second, float64. Face arrays include both boundary planes.
- simple.py handles equation assembly, predictor and correction, and stopping. Array kernels can later move behind a compiled interface.
- run_cavity.py manages TOML, progress and CSV history. output.py reconstructs diagnostics and samples profiles.

History records maximum absolute integrated momentum defects divided by cell volume and U², predicted and corrected maximum absolute divergence divided by U, and elapsed seconds. All four must pass tolerance. The iteration cap raises an error. The interval controls console reporting. SIMPLE iterations have no physical time coordinate.

Open solution.vtu in ParaView and select cell data. Velocity and gauge pressure use cell values. Vorticity is dv/dx minus du/dy from averaged tangential face speeds with exact wall data. Divergence uses corrected normal fluxes. ParaView's derivative of interpolated velocity can differ. u.csv samples x=0.5 and v.csv samples y=0.5 with linear interpolation and wall endpoints.

## Legacy review and verification

Patrick Deng's [coursework](<../MIE1210/Assignment 4/Lid_Cavity/>) supplies the reference. The available assignment dates to 2022. Source locations below refer to that snapshot.

| Evidence                                                                                                                    | Correction                                      |
| --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Pressure_Gradient.py 47 and Face_Velocity.py 33–36 average gradients twice, missing alternating pressure                   | Direct pressure jump at each interior face      |
| Discritize.py 171–189 and Correction.py 63–74 use different mobility factors and discard east-column corrections          | Shared coefficients and unique face storage     |
| Discritize.py 211–221 retains the gauge RHS                                                                                | Zero correction by elimination                  |
| Discritize.py 43–46 and Discritize_Boundary.py 263–278 misrepresent central convection and lose QUICK lid forcing at rest | Support the original default upwind scheme only |
| Reconstruct_Matrix.py 21 and Pressure_Gradient.py 55 assume square arrays                                                   | Explicit y stride and axis-specific geometry    |
| Linear_Solver.py 47–49 and FVM_Solver.py 53–55 use obsolete tolerance arguments and predictor diagnostics                 | Direct solves and fresh nonlinear balances      |

The original default stopped at SciPy 1.15.2 LGMRES. The review's 20² direct Re 100 run took 1452 iterations and 7.98 s with center velocities (-0.18618, 0.04947). Its final maximum cell imbalance was 1.49e-6. Archive size_320_1en3 duplicates size_160_1en3. Use fresh grids for refinement.

Tests sample five interior stations per component from [Ghia, Ghia and Shin (1982), Tables I and II](https://doi.org/10.1016/0021-9991(82)90058-4), cross-checked with [Sandia Table 22.1-1](https://www.osti.gov/servlets/purl/2547076#page=187). Errors use lid speed as scale. The regression ceiling of 0.06 detects gross changes. For accuracy studies target maximum below 0.01 on refined meshes and verify decreasing errors across three grids. Use smooth manufactured solutions for formal order. High Reynolds numbers need further resolution and stability studies. Sparse direct factorization limits large grids.

At Re 100 the 40² run converged in 757 iterations (2.73 s), with maximum normalized corrected divergence 4.67e-15. At 64² it took 1900 iterations (18.50 s), with divergence 6.66e-15 and center velocities (-0.19696, 0.05112). Maximum sampled u and v errors fell from (0.01873, 0.01644) to (0.01108, 0.00726). The vertical profile still exceeds the proposed 0.01 target. Timings include output to history during iteration and vary by machine.

## Package and visualization

Run `python3 -m cavity_core cavity.toml` or import `LidDrivenCavity` from `cavity_core` and call `LidDrivenCavity(case).main()` with a parsed TOML dictionary. The workflow prepares the grid, runs SIMPLE and writes results. Progress goes to stdout and a dated log in the output directory. Each iteration goes to history.csv.

In ParaView open results/solution.vtu, click Apply, turn on the eye and reset the camera with R. Choose Surface With Edges and color by velocity Magnitude. Rescale to Data Range. The explicit quadrilateral mesh carries cell arrays. Corrected divergence is near roundoff, so use pressure or velocity to see the circulation. The older solution.vtk belongs to the previous run format.
