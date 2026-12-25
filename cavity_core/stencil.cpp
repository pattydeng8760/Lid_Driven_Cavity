/// @file stencil.cpp
/// @brief Patrick Deng's cavity solver. Two independent diagonally preconditioned
// BiCGSTAB recurrences share one five-point stencil and OpenMP team.
#include "stencil.h"
#include <rarray>
#include <cmath>
#include <omp.h>

/// @brief Advance two independent momentum systems with one OpenMP team.
/// @param n Number of cells, nx * ny.
/// @param ny Row stride in cells.
/// @param threads Requested CPU thread count.
/// @param a Stencil coefficients (5, n) in P, W, E, S, N order.
/// @param b Momentum sources (n, 2).
/// @param[in,out] x Interleaved velocity guesses and solutions (n, 2).
/// @param tolerance Relative L2 stopping threshold per component.
/// @return Integer convergence flag, 1 on success and 0 at the iteration limit.
extern "C" int momentum_solve(int n, int ny, int threads, const double* a,
                              const double* b, double* x, double tolerance) {
    // Contiguous [cell, component] storage with interleaved u and v.
    rarray<double,2> residual(n,2), reference(n,2), search(n,2), product(n,2), work(n,2);
    double* r = residual.data();
    double* shadow = reference.data();
    double* p = search.data();
    double* v = product.data();
    double* t = work.data();
    search.fill(0.0);
    product.fill(0.0);
    // Track independent recurrence scalars for u and v.
    double rho[2]={1,1}, alpha[2]={1,1}, omega[2]={1,1};
    double beta[2]={}, limit[2]={};
    bool done[2]={};
    // Apply one stencil row to one component of q (n, 2) and return a scalar.
    auto apply = [&](const double* q, int k) {
        int i=k/2;  // Cell index shared by u and v
        double value=a[i]*q[k];
        if(i>=ny) value+=a[n+i]*q[k-2*ny];
        if(i+ny<n) value+=a[2*n+i]*q[k+2*ny];
        if(i%ny) value+=a[3*n+i]*q[k-2];
        if(i%ny<ny-1) value+=a[4*n+i]*q[k+2];
        return value;
    };
    // Reduce two dot products per component using four shared slots.
    double sum[4]={};
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for reduction(+:sum[:4])
        for(int k=0;k<2*n;k++) {
            // Freeze the initial residual as the BiCGSTAB reference vector.
            shadow[k]=r[k]=b[k]-apply(x,k);
            sum[k%2]+=r[k]*r[k];
            sum[2+k%2]+=b[k]*b[k];
        }
        #pragma omp single
        for(int j=0;j<2;j++) {
            // Compare squared norms to avoid a square root in each iteration.
            limit[j]=tolerance*tolerance*sum[2+j];
            done[j]=sum[j]<=limit[j];
            rho[j]=sum[j];
            sum[j]=sum[2+j]=0;
        }
        // Keep converged components fixed while the other component advances.
        for(int iter=0;iter<500 && !(done[0] && done[1]);iter++) {
            #pragma omp for
            for(int k=0;k<2*n;k++) {
                int j=k%2;  // 0 for u, 1 for v
                // Apply the inverse momentum diagonal to the updated search direction.
                if(!done[j]) p[k]=(r[k]+beta[j]*(a[k/2]*p[k]-omega[j]*v[k]))/a[k/2];
            }
            #pragma omp for reduction(+:sum[:4])
            for(int k=0;k<2*n;k++) {
                // Form the reference projection used to determine alpha.
                v[k]=apply(p,k);
                sum[k%2]+=shadow[k]*v[k];
            }
            #pragma omp single
            for(int j=0;j<2;j++) {
                if(!done[j]) alpha[j]=rho[j]/sum[j];
                sum[j]=0;
            }
            #pragma omp for reduction(+:sum[:4])
            for(int k=0;k<2*n;k++) {
                int j=k%2;  // 0 for u, 1 for v
                if(!done[j]) {
                    // Update the predictor and compute the intermediate residual.
                    x[k]+=alpha[j]*p[k];
                    r[k]-=alpha[j]*v[k];
                    sum[j]+=r[k]*r[k];
                    t[k]=r[k]/a[k/2];
                }
            }
            #pragma omp single
            for(int j=0;j<2;j++) {
                done[j]=done[j] || sum[j]<=limit[j];
                sum[j]=0;
            }
            if(done[0] && done[1]) break;
            #pragma omp for reduction(+:sum[:4])
            for(int k=0;k<2*n;k++) {
                // Minimize the residual along the preconditioned intermediate direction.
                v[k]=apply(t,k);
                sum[k%2]+=v[k]*r[k];
                sum[2+k%2]+=v[k]*v[k];
            }
            #pragma omp single
            for(int j=0;j<2;j++) {
                if(!done[j]) omega[j]=sum[j]/sum[2+j];
                sum[j]=sum[2+j]=0;
            }
            #pragma omp for reduction(+:sum[:4])
            for(int k=0;k<2*n;k++) {
                int j=k%2;  // 0 for u, 1 for v
                if(!done[j]) {
                    // Apply the stabilizing correction and accumulate both stopping products.
                    x[k]+=omega[j]*t[k];
                    r[k]-=omega[j]*v[k];
                    sum[j]+=r[k]*shadow[k];
                    sum[2+j]+=r[k]*r[k];
                }
            }
            #pragma omp single
            for(int j=0;j<2;j++) {
                done[j]=done[j] || sum[2+j]<=limit[j];
                if(!done[j]) {
                    // Update the recurrence only for unconverged components.
                    beta[j]=sum[j]/rho[j]*alpha[j]/omega[j];
                    rho[j]=sum[j];
                }
                sum[j]=sum[2+j]=0;
            }
        }
    }
    return done[0] && done[1];
}
