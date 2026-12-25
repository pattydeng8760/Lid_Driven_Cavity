#ifndef CAVITY_STENCIL_H
#define CAVITY_STENCIL_H

/// @brief Solve both relaxed momentum equations using Jacobi-preconditioned BiCGSTAB.
/// @param n Total number of control volumes, nx * ny.
/// @param ny Cells along y, the stride between adjacent x locations.
/// @param threads Requested OpenMP team size.
/// @param a Five coefficient blocks (5, n) in P, W, E, S, N order.
/// @param b Integrated momentum sources (n, 2), u followed by v per cell.
/// @param[in,out] x Initial guess overwritten by predicted velocities (n, 2).
/// @param tolerance Relative L2 tolerance for each velocity component.
/// @return 1 if both components converge, 0 after 500 unsuccessful iterations.
extern "C" int momentum_solve(int n, int ny, int threads, const double* a,
                              const double* b, double* x, double tolerance);

#endif // CAVITY_STENCIL_H
