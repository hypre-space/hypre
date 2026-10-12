/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

/* MGR pressure convection-diffusion coarse solver. See hypre_MGRPCDData. */

#include "_hypre_parcsr_ls.h"
#include "par_mgr.h"

void *
hypre_MGRPCDCreate(void)
{
   hypre_MGRPCDData *pcd_data = hypre_CTAlloc(hypre_MGRPCDData, 1, HYPRE_MEMORY_HOST);

   hypre_SolverSetup(&pcd_data->base)   = (HYPRE_PtrToSolverFcn) hypre_MGRPCDSetup;
   hypre_SolverSolve(&pcd_data->base)   = (HYPRE_PtrToSolverFcn) hypre_MGRPCDSolve;
   hypre_SolverDestroy(&pcd_data->base) = (HYPRE_PtrToDestroyFcn) hypre_MGRPCDDestroy;
   pcd_data->schur_sign = -1;

   return pcd_data;
}

/* hypre_error_flag is sticky across calls, so a failure of a single call is
 * detected by isolating the flag around it. Non-convergence is not a failure
 * for a preconditioner. */
static HYPRE_Int
hypre_MGRPCDCall(HYPRE_Int (*fcn)(void*, void*, void*, void*),
                 void *solver, void *A, void *x, void *y)
{
   HYPRE_Int saved = hypre_error_flag;
   HYPRE_Int failed;

   hypre_error_flag = 0;
   fcn(solver, A, x, y);
   failed = hypre_error_flag & ~HYPRE_ERROR_CONV;
   hypre_error_flag |= saved;

   return failed;
}

/* Only setup data and the default Ap solver are owned here. */
static void
hypre_MGRPCDDestroyInternals(hypre_MGRPCDData *pcd_data)
{
   if (pcd_data->ap_solver_owned)
   {
      HYPRE_SolverDestroy(pcd_data->ap_solver);
      pcd_data->ap_solver = NULL;
      pcd_data->ap_solver_owned = 0;
      pcd_data->ap_setup = NULL;
      pcd_data->ap_solve = NULL;
   }
   hypre_ParVectorDestroy(pcd_data->mass_diag);
   hypre_ParVectorDestroy(pcd_data->r_work);
   hypre_ParVectorDestroy(pcd_data->z_work);
   hypre_ParVectorDestroy(pcd_data->w_work);
   pcd_data->mass_diag = NULL;
   pcd_data->r_work = NULL;
   pcd_data->z_work = NULL;
   pcd_data->w_work = NULL;
   hypre_SolverResetIsSetup(&pcd_data->base);
}

HYPRE_Int
hypre_MGRPCDDestroy(void *pcd_vdata)
{
   hypre_MGRPCDData *pcd_data = (hypre_MGRPCDData *) pcd_vdata;

   if (pcd_data)
   {
      hypre_MGRPCDDestroyInternals(pcd_data);
      hypre_TFree(pcd_data, HYPRE_MEMORY_HOST);
   }
   return hypre_error_flag;
}

HYPRE_Int
hypre_MGRPCDSetOperators(void *mgr_vdata, hypre_ParCSRMatrix *Fp,
                         hypre_ParCSRMatrix *Ap, hypre_ParCSRMatrix *Mp)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   hypre_MGRPCDData *pcd_data;

   if (!mgr_data)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   if ((Fp != NULL) != (Ap != NULL) || (Ap != NULL) != (Mp != NULL))
   {
      hypre_error_w_msg(HYPRE_ERROR_ARG, "MGR PCD requires all three operators, or all NULL!");
      return hypre_error_flag;
   }

   pcd_data = mgr_data->pcd_data;
   if (!Fp)
   {
      if ((void *) mgr_data->coarse_grid_solver == (void *) pcd_data)
      {
         hypre_MGRReleaseCoarseGridSolver(mgr_data);
      }
      hypre_MGRPCDDestroyInternals(pcd_data);
   }
   pcd_data->Fp = Fp;
   pcd_data->Ap = Ap;
   pcd_data->Mp = Mp;
   hypre_SolverResetIsSetup(&pcd_data->base);

   /* PCD replaces any other coarse solver, until another one is set */
   if (Fp && (void *) mgr_data->coarse_grid_solver != (void *) pcd_data)
   {
      hypre_MGRReleaseCoarseGridSolver(mgr_data);
      mgr_data->coarse_grid_solver       = (HYPRE_Solver) pcd_data;
      mgr_data->coarse_grid_solver_owner = HYPRE_MGR_SOLVER_OWNER_INTERNAL;
      mgr_data->coarse_grid_solver_setup =
         (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_SolverSetup(&pcd_data->base);
      mgr_data->coarse_grid_solver_solve =
         (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_SolverSolve(&pcd_data->base);
      mgr_data->use_default_cgrid_solver = 0;
   }

   return hypre_error_flag;
}

/* Discover callbacks once, with the same contract for both injected solvers. */
static HYPRE_Int
hypre_MGRPCDSetSolver(void *mgr_vdata, HYPRE_Solver solver, HYPRE_Int is_ap)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   hypre_MGRPCDData *pcd_data;
   hypre_Solver *base = (hypre_Solver *) solver;
   HYPRE_Int (*setup)(void*, void*, void*, void*) = NULL;
   HYPRE_Int (*solve)(void*, void*, void*, void*) = NULL;

   if (!mgr_data)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   if (base)
   {
      if (!hypre_SolverSetup(base) || !hypre_SolverSolve(base))
      {
         hypre_error_w_msg(HYPRE_ERROR_ARG, "PCD requires a solver with base setup and solve callbacks!");
         return hypre_error_flag;
      }
      setup = (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_SolverSetup(base);
      solve = (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_SolverSolve(base);
   }
   pcd_data = mgr_data->pcd_data;
   if (is_ap)
   {
      if (pcd_data->ap_solver_owned && pcd_data->ap_solver != solver)
      {
         HYPRE_SolverDestroy(pcd_data->ap_solver);
      }
      pcd_data->ap_solver = solver;
      pcd_data->ap_solver_owned = 0;
      pcd_data->ap_setup = setup;
      pcd_data->ap_solve = solve;
   }
   else
   {
      pcd_data->mp_solver = solver;
      pcd_data->mp_setup = setup;
      pcd_data->mp_solve = solve;
   }
   hypre_SolverResetIsSetup(&pcd_data->base);
   return hypre_error_flag;
}

HYPRE_Int
hypre_MGRPCDSetApSolver(void *mgr_vdata, HYPRE_Solver ap_solver)
{
   return hypre_MGRPCDSetSolver(mgr_vdata, ap_solver, 1);
}

HYPRE_Int
hypre_MGRPCDSetMpSolver(void *mgr_vdata, HYPRE_Solver mp_solver)
{
   return hypre_MGRPCDSetSolver(mgr_vdata, mp_solver, 0);
}

HYPRE_Int
hypre_MGRPCDSetApplyOrder(void *mgr_vdata, HYPRE_Int apply_order)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   if (!mgr_data || (apply_order != 0 && apply_order != 1))
   {
      hypre_error_in_arg((mgr_data ? 2 : 1));
      return hypre_error_flag;
   }
   mgr_data->pcd_data->apply_order = apply_order;
   return hypre_error_flag;
}

HYPRE_Int
hypre_MGRPCDSetMassInvType(void *mgr_vdata, HYPRE_Int mass_inv_type)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   hypre_MGRPCDData *pcd_data;
   if (!mgr_data || (mass_inv_type != 0 && mass_inv_type != 1))
   {
      hypre_error_in_arg((mgr_data ? 2 : 1));
      return hypre_error_flag;
   }
   pcd_data = mgr_data->pcd_data;
   if (pcd_data->mass_inv_type != mass_inv_type)
   {
      pcd_data->mass_inv_type = mass_inv_type;
      hypre_SolverResetIsSetup(&pcd_data->base);
   }
   return hypre_error_flag;
}

HYPRE_Int
hypre_MGRPCDSetSchurSign(void *mgr_vdata, HYPRE_Int schur_sign)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   if (!mgr_data || (schur_sign != -1 && schur_sign != 1))
   {
      hypre_error_in_arg((mgr_data ? 2 : 1));
      return hypre_error_flag;
   }
   mgr_data->pcd_data->schur_sign = schur_sign;
   return hypre_error_flag;
}

static HYPRE_Int
hypre_MGRPCDMatchingMatrix(hypre_ParCSRMatrix *A, hypre_ParCSRMatrix *P)
{
   return hypre_ParCSRMatrixGlobalNumRows(P) == hypre_ParCSRMatrixGlobalNumRows(A) &&
          hypre_ParCSRMatrixGlobalNumCols(P) == hypre_ParCSRMatrixGlobalNumRows(A) &&
          hypre_ParCSRMatrixRowStarts(P)[0] == hypre_ParCSRMatrixRowStarts(A)[0] &&
          hypre_ParCSRMatrixRowStarts(P)[1] == hypre_ParCSRMatrixRowStarts(A)[1] &&
          hypre_ParCSRMatrixColStarts(P)[0] == hypre_ParCSRMatrixRowStarts(A)[0] &&
          hypre_ParCSRMatrixColStarts(P)[1] == hypre_ParCSRMatrixRowStarts(A)[1] &&
          hypre_ParCSRMatrixMemoryLocation(P) == hypre_ParCSRMatrixMemoryLocation(A);
}

static HYPRE_Int
hypre_MGRPCDMatchingVector(hypre_ParCSRMatrix *A, hypre_ParVector *v)
{
   return v && hypre_ParVectorGlobalSize(v) == hypre_ParCSRMatrixGlobalNumRows(A) &&
          hypre_ParVectorPartitioning(v)[0] == hypre_ParCSRMatrixRowStarts(A)[0] &&
          hypre_ParVectorPartitioning(v)[1] == hypre_ParCSRMatrixRowStarts(A)[1] &&
          hypre_ParVectorLocalSize(v) == hypre_ParCSRMatrixNumRows(A) &&
          hypre_ParVectorNumVectors(v) == 1 &&
          hypre_ParVectorMemoryLocation(v) == hypre_ParCSRMatrixMemoryLocation(A);
}

static hypre_ParVector *
hypre_MGRPCDCreateVector(hypre_ParCSRMatrix *A)
{
   hypre_ParVector *v = hypre_ParVectorCreate(hypre_ParCSRMatrixComm(A),
                                              hypre_ParCSRMatrixGlobalNumRows(A),
                                              hypre_ParCSRMatrixRowStarts(A));
   hypre_ParVectorInitialize_v2(v, hypre_ParCSRMatrixMemoryLocation(A));
   return v;
}

/* Reject cancellation in lumped row sums, subnormal divisors, and nonfinite data.
 * Copy only the two diagnostic arrays to host so this also works on devices.
 * Returns nonzero if the mass diagonal is unusable. */
static HYPRE_Int
hypre_MGRPCDCheckMassDiagonal(hypre_MGRPCDData *pcd_data)
{
   hypre_ParCSRMatrix *Mp = pcd_data->Mp;
   HYPRE_MemoryLocation location = hypre_ParCSRMatrixMemoryLocation(Mp);
   HYPRE_Int n = hypre_ParCSRMatrixNumRows(Mp);
   HYPRE_Int bad = 0, any_bad;
   HYPRE_Complex *diag = hypre_TAlloc(HYPRE_Complex, n, HYPRE_MEMORY_HOST);
   HYPRE_Complex *scale = hypre_TAlloc(HYPRE_Complex, n, HYPRE_MEMORY_HOST);
   HYPRE_Complex *work = hypre_ParVectorLocalData(pcd_data->w_work);

   hypre_TMemcpy(diag, hypre_ParVectorLocalData(pcd_data->mass_diag),
                 HYPRE_Complex, n, HYPRE_MEMORY_HOST, location);
   /* Check finiteness before hypre_cabs: its real-valued comparison can trap
    * on NaNs in builds with floating-point exceptions enabled. */
   for (HYPRE_Int i = 0; i < n; i++)
   {
      if (!isfinite(hypre_creal(diag[i])) || !isfinite(hypre_cimag(diag[i])))
      {
         bad = 1;
      }
   }
   hypre_MPI_Allreduce(&bad, &any_bad, 1, HYPRE_MPI_INT, hypre_MPI_MAX,
                       hypre_ParCSRMatrixComm(Mp));
   if (!any_bad)
   {
      hypre_CSRMatrixComputeRowSum(hypre_ParCSRMatrixDiag(Mp), NULL, NULL, work, 1, 1.0, "set");
      hypre_CSRMatrixComputeRowSum(hypre_ParCSRMatrixOffd(Mp), NULL, NULL, work, 1, 1.0, "add");
      hypre_TMemcpy(scale, work, HYPRE_Complex, n, HYPRE_MEMORY_HOST, location);
      for (HYPRE_Int i = 0; i < n; i++)
      {
         if (!isfinite(hypre_creal(scale[i])) || !isfinite(hypre_cimag(scale[i])))
         {
            bad = 1;
         }
         else if (hypre_cabs(diag[i]) <=
                  hypre_max(HYPRE_REAL_MIN, HYPRE_REAL_EPSILON * hypre_cabs(scale[i])))
         {
            bad = 1;
         }
      }
   }
   else
   {
      bad = 1;
   }
   hypre_TFree(diag, HYPRE_MEMORY_HOST);
   hypre_TFree(scale, HYPRE_MEMORY_HOST);
   hypre_MPI_Allreduce(&bad, &any_bad, 1, HYPRE_MPI_INT, hypre_MPI_MAX,
                       hypre_ParCSRMatrixComm(Mp));
   if (any_bad)
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC,
                        "MGR PCD mass diagonal is zero, too small, or nonfinite; use a different mass inverse!");
   }
   return any_bad;
}

HYPRE_Int
hypre_MGRPCDSetup(void *pcd_vdata, hypre_ParCSRMatrix *A,
                  hypre_ParVector *f, hypre_ParVector *u)
{
   hypre_MGRPCDData *pcd_data = (hypre_MGRPCDData *) pcd_vdata;
   HYPRE_Int bad, any_bad;

   if (!pcd_data)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   hypre_SolverResetIsSetup(&pcd_data->base);
   if (!pcd_data->Fp || !pcd_data->Ap || !pcd_data->Mp)
   {
      hypre_error_w_msg(HYPRE_ERROR_ARG, "MGR PCD requires Fp, Ap, and Mp operators!");
      return hypre_error_flag;
   }
   if (!A)
   {
      A = pcd_data->Ap;
   }
   bad = !hypre_MGRPCDMatchingMatrix(A, A) ||
         !hypre_MGRPCDMatchingMatrix(A, pcd_data->Fp) ||
         !hypre_MGRPCDMatchingMatrix(A, pcd_data->Ap) ||
         !hypre_MGRPCDMatchingMatrix(A, pcd_data->Mp) ||
         (f && !hypre_MGRPCDMatchingVector(A, f)) ||
         (u && !hypre_MGRPCDMatchingVector(A, u));
   hypre_MPI_Allreduce(&bad, &any_bad, 1, HYPRE_MPI_INT, hypre_MPI_MAX,
                       hypre_ParCSRMatrixComm(A));
   if (any_bad)
   {
      hypre_error_w_msg(HYPRE_ERROR_ARG,
                        "MGR PCD requires square operators and vectors with matching partitions and memory locations!");
      return hypre_error_flag;
   }

   /* Matrix addresses do not track changed values, dimensions, or allocations.
    * Rebuild owned data on every setup; only injected solvers may request reuse
    * (hypre_SolverSetSetupReuse, or e.g. BoomerAMG's setup type 0). */
   hypre_MGRPCDDestroyInternals(pcd_data);
   pcd_data->r_work = hypre_MGRPCDCreateVector(A);
   pcd_data->z_work = hypre_MGRPCDCreateVector(A);
   pcd_data->w_work = hypre_MGRPCDCreateVector(A);

   if (!pcd_data->mp_solver)
   {
      pcd_data->mass_diag = hypre_MGRPCDCreateVector(pcd_data->Mp);
      if (pcd_data->mass_inv_type == 1)
      {
         hypre_CSRMatrixExtractDiagonal(hypre_ParCSRMatrixDiag(pcd_data->Mp),
                                        hypre_ParVectorLocalData(pcd_data->mass_diag), 0);
      }
      else
      {
         /* Row sums are local: no communication is needed */
         hypre_CSRMatrixComputeRowSum(hypre_ParCSRMatrixDiag(pcd_data->Mp), NULL, NULL,
                                      hypre_ParVectorLocalData(pcd_data->mass_diag), 0, 1.0, "set");
         hypre_CSRMatrixComputeRowSum(hypre_ParCSRMatrixOffd(pcd_data->Mp), NULL, NULL,
                                      hypre_ParVectorLocalData(pcd_data->mass_diag), 0, 1.0, "add");
      }
      if (hypre_MGRPCDCheckMassDiagonal(pcd_data))
      {
         return hypre_error_flag;
      }
   }
   else if (!hypre_SolverSetupReuseRequested((hypre_Solver *) pcd_data->mp_solver) &&
            hypre_MGRPCDCall(pcd_data->mp_setup, pcd_data->mp_solver, pcd_data->Mp,
                             pcd_data->r_work, pcd_data->z_work))
   {
      return hypre_error_flag;
   }

   if (!pcd_data->ap_solver)
   {
      pcd_data->ap_solver = (HYPRE_Solver) hypre_BoomerAMGCreate();
      pcd_data->ap_solver_owned = 1;
      pcd_data->ap_setup = (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_BoomerAMGSetup;
      pcd_data->ap_solve = (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_BoomerAMGSolve;
      /* Otherwise default options: a single V-cycle */
      hypre_BoomerAMGSetMaxIter(pcd_data->ap_solver, 1);
      hypre_BoomerAMGSetTol(pcd_data->ap_solver, 0.0);
   }
   if (!hypre_SolverSetupReuseRequested((hypre_Solver *) pcd_data->ap_solver) &&
       hypre_MGRPCDCall(pcd_data->ap_setup, pcd_data->ap_solver, pcd_data->Ap,
                        pcd_data->r_work, pcd_data->z_work))
   {
      return hypre_error_flag;
   }
   hypre_SolverSetIsSetup(&pcd_data->base);
   return hypre_error_flag;
}

/* Apply a linear coarse preconditioner: u = schur_sign * PCD * f. MGR supplies a
 * zero initial correction; no coarse residual matvec is needed here. */
HYPRE_Int
hypre_MGRPCDSolve(void *pcd_vdata, hypre_ParCSRMatrix *A,
                  hypre_ParVector *f, hypre_ParVector *u)
{
   hypre_MGRPCDData *pcd_data = (hypre_MGRPCDData *) pcd_vdata;
   hypre_ParVector *r, *z, *w;
#if defined(HYPRE_DEBUG)
   HYPRE_Int bad, any_bad;
#endif
   HYPRE_UNUSED_VAR(A);

   if (!pcd_data || !hypre_SolverSetupIsDone(&pcd_data->base))
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "MGR PCD solver has not been set up!");
      return hypre_error_flag;
   }
#if defined(HYPRE_DEBUG)
   /* Setup validates the MGR vectors collectively. Keep direct-call checks in
    * debug builds without adding a reduction to every production cycle. */
   bad = !hypre_MGRPCDMatchingVector(pcd_data->Ap, f) ||
         !hypre_MGRPCDMatchingVector(pcd_data->Ap, u);
   hypre_MPI_Allreduce(&bad, &any_bad, 1, HYPRE_MPI_INT, hypre_MPI_MAX,
                       hypre_ParCSRMatrixComm(pcd_data->Ap));
   if (any_bad)
   {
      hypre_error_w_msg(HYPRE_ERROR_ARG, "MGR PCD solve vectors do not match the pressure operators!");
      return hypre_error_flag;
   }
#endif
   r = pcd_data->r_work;
   z = pcd_data->z_work;
   w = pcd_data->w_work;
   hypre_ParVectorCopy(f, r);

   if (pcd_data->apply_order == 0)
   {
      hypre_ParVectorSetZeros(z);
      if (hypre_MGRPCDCall(pcd_data->ap_solve, pcd_data->ap_solver, pcd_data->Ap, r, z))
      {
         return hypre_error_flag;
      }
      hypre_ParCSRMatrixMatvec(1.0, pcd_data->Fp, z, 0.0, w);
      hypre_ParVectorSetZeros(r);
      if (pcd_data->mp_solver)
      {
         if (hypre_MGRPCDCall(pcd_data->mp_solve, pcd_data->mp_solver, pcd_data->Mp, w, r))
         {
            return hypre_error_flag;
         }
      }
      else
      {
         hypre_ParVectorPointwiseDivpy(w, pcd_data->mass_diag, r);
      }
   }
   else
   {
      hypre_ParVectorSetZeros(w);
      if (pcd_data->mp_solver)
      {
         if (hypre_MGRPCDCall(pcd_data->mp_solve, pcd_data->mp_solver, pcd_data->Mp, r, w))
         {
            return hypre_error_flag;
         }
      }
      else
      {
         hypre_ParVectorPointwiseDivpy(r, pcd_data->mass_diag, w);
      }
      hypre_ParCSRMatrixMatvec(1.0, pcd_data->Fp, w, 0.0, z);
      hypre_ParVectorSetZeros(r);
      if (hypre_MGRPCDCall(pcd_data->ap_solve, pcd_data->ap_solver, pcd_data->Ap, z, r))
      {
         return hypre_error_flag;
      }
   }
   hypre_ParVectorCopy(r, u);
   hypre_ParVectorScale((HYPRE_Complex) pcd_data->schur_sign, u);
   return hypre_error_flag;
}
