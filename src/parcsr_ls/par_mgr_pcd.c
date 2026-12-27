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

   hypre_SolverSetCallbacks(&pcd_data->base, hypre_MGRPCDSetup, hypre_MGRPCDSolve,
                            hypre_MGRPCDDestroy);
   pcd_data->schur_sign = -1;

   return pcd_data;
}

/* Keep the parent setup flag in sync only while PCD is installed. */
static void
hypre_MGRPCDInvalidateSetup(hypre_ParMGRData *mgr_data)
{
   hypre_SolverResetIsSetup(&mgr_data->pcd_data->base);
   if (hypre_MGRCoarseGridSolverIsPCD(mgr_data))
   {
      hypre_SolverResetIsSetup(&mgr_data->base);
   }
}

/* Isolate the callback's return code and the sticky hypre error flag. Ranks
 * must agree on setup failures and on errors from injected solvers before
 * continuing to the next collective. The owned AMG cycle needs no extra
 * reduction during application. */
static HYPRE_Int
hypre_MGRPCDCall(hypre_MGRPCDData *pcd_data, HYPRE_Int setup, HYPRE_Solver solver,
                 hypre_ParCSRMatrix *A, hypre_ParVector *b, hypre_ParVector *x)
{
   HYPRE_Int saved = hypre_error_flag;
   HYPRE_Int ierr;

   hypre_error_flag = 0;
   if (setup)
   {
      ierr = HYPRE_SolverSetup(solver, (HYPRE_Matrix) A, (HYPRE_Vector) b, (HYPRE_Vector) x);
   }
   else
   {
      hypre_ParVectorSetZeros(x);
      ierr = HYPRE_SolverSolve(solver, (HYPRE_Matrix) A, (HYPRE_Vector) b, (HYPRE_Vector) x);
      /* Non-convergence is allowed when applying a preconditioner. */
      ierr &= ~HYPRE_ERROR_CONV;
      hypre_error_flag &= ~HYPRE_ERROR_CONV;
   }

   hypre_error_flag |= ierr;
   if (setup || !pcd_data->ap_solver_owned || solver != pcd_data->ap_solver)
   {
      hypre_error_flag = HYPRE_GetGlobalError(hypre_ParCSRMatrixComm(A));
   }
   ierr = hypre_error_flag;
   hypre_error_flag |= saved;
   return ierr;
}

/* Create the owned default Ap solver: one BoomerAMG V-cycle. With pivoted,
 * the coarsest level is factored with partial pivoting (coarse relax type 99),
 * since pressure coarse operators may have small pivots after device/MPI
 * coarsening. Otherwise, BoomerAMG's default coarse solve is used. */
static void
hypre_MGRPCDCreateDefaultApSolver(hypre_MGRPCDData *pcd_data, HYPRE_Int pivoted)
{
   pcd_data->ap_solver = (HYPRE_Solver) hypre_BoomerAMGCreate();
   pcd_data->ap_solver_owned = 1;
   hypre_BoomerAMGSetMaxIter(pcd_data->ap_solver, 1);
   hypre_BoomerAMGSetTol(pcd_data->ap_solver, 0.0);
   if (pivoted)
   {
      hypre_BoomerAMGSetCycleRelaxType(pcd_data->ap_solver, 99, 3);
   }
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
   }
   hypre_ParVectorDestroy(pcd_data->mass_diag);
   hypre_ParVectorDestroy(pcd_data->z_work);
   hypre_ParVectorDestroy(pcd_data->w_work);
   pcd_data->mass_diag = NULL;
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
      if (hypre_MGRCoarseGridSolverIsPCD(mgr_data))
      {
         hypre_MGRReleaseCoarseGridSolver(mgr_data);
      }
      hypre_MGRPCDDestroyInternals(pcd_data);
   }
   pcd_data->Fp = Fp;
   pcd_data->Ap = Ap;
   pcd_data->Mp = Mp;
   hypre_MGRPCDInvalidateSetup(mgr_data);

   /* PCD replaces any other coarse solver, until another one is set. MGR
    * destroys pcd_data itself, so it is installed as a caller-owned solver. */
   if (Fp && !hypre_MGRCoarseGridSolverIsPCD(mgr_data))
   {
      hypre_MGRSetCoarseSolver(mgr_data,
                               (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_MGRPCDSolve,
                               (HYPRE_Int (*)(void*, void*, void*, void*)) hypre_MGRPCDSetup,
                               pcd_data);
   }

   return hypre_error_flag;
}

/* Shared by the Ap and Mp setters. Injected solvers are called through
 * their base callbacks. */
static HYPRE_Int
hypre_MGRPCDSetSolver(void *mgr_vdata, HYPRE_Solver solver, HYPRE_Int is_ap)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   hypre_Solver     *base = (hypre_Solver *) solver;

   if (!mgr_data)
   {
      hypre_error_in_arg(1);
      return hypre_error_flag;
   }
   if (base && (!hypre_SolverSetup(base) || !hypre_SolverSolve(base)))
   {
      hypre_error_w_msg(HYPRE_ERROR_ARG, "PCD requires a solver with base setup and solve callbacks!");
      return hypre_error_flag;
   }

   /* This also destroys the default Ap solver, if any */
   hypre_MGRPCDDestroyInternals(mgr_data->pcd_data);
   hypre_MGRPCDInvalidateSetup(mgr_data);
   if (is_ap)
   {
      mgr_data->pcd_data->ap_solver = solver;
   }
   else
   {
      mgr_data->pcd_data->mp_solver = solver;
   }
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
      hypre_error_in_arg(((mgr_data) ? 2 : 1));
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
      hypre_error_in_arg(((mgr_data) ? 2 : 1));
      return hypre_error_flag;
   }
   pcd_data = mgr_data->pcd_data;
   if (pcd_data->mass_inv_type != mass_inv_type)
   {
      pcd_data->mass_inv_type = mass_inv_type;
      hypre_MGRPCDInvalidateSetup(mgr_data);
   }
   return hypre_error_flag;
}

HYPRE_Int
hypre_MGRPCDSetSchurSign(void *mgr_vdata, HYPRE_Int schur_sign)
{
   hypre_ParMGRData *mgr_data = (hypre_ParMGRData *) mgr_vdata;
   if (!mgr_data || (schur_sign != -1 && schur_sign != 1))
   {
      hypre_error_in_arg(((mgr_data) ? 2 : 1));
      return hypre_error_flag;
   }
   mgr_data->pcd_data->schur_sign = schur_sign;
   return hypre_error_flag;
}

static HYPRE_Int
hypre_MGRPCDMatchingMatrix(hypre_ParCSRMatrix *A, hypre_ParCSRMatrix *P)
{
#ifndef HYPRE_SEQUENTIAL
   /* No hypre_MPI_Comm_compare wrapper exists. This MPI-only check verifies
    * matching rank order; serial communicators contain a single rank. */
   int comparison;
   MPI_Comm_compare(hypre_ParCSRMatrixComm(A), hypre_ParCSRMatrixComm(P), &comparison);
   if (comparison != MPI_IDENT && comparison != MPI_CONGRUENT)
   {
      return 0;
   }
#endif
   return hypre_ParCSRMatrixGlobalNumRows(P) == hypre_ParCSRMatrixGlobalNumRows(A) &&
          hypre_ParCSRMatrixGlobalNumCols(P) == hypre_ParCSRMatrixGlobalNumRows(A) &&
          hypre_ParCSRMatrixRowStarts(P)[0] == hypre_ParCSRMatrixRowStarts(A)[0] &&
          hypre_ParCSRMatrixRowStarts(P)[1] == hypre_ParCSRMatrixRowStarts(A)[1] &&
          hypre_ParCSRMatrixColStarts(P)[0] == hypre_ParCSRMatrixRowStarts(A)[0] &&
          hypre_ParCSRMatrixColStarts(P)[1] == hypre_ParCSRMatrixRowStarts(A)[1] &&
          hypre_ParCSRMatrixMemoryLocation(P) == hypre_ParCSRMatrixMemoryLocation(A);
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
   hypre_ParCSRMatrix   *Mp = pcd_data->Mp;
   HYPRE_MemoryLocation  location = hypre_ParCSRMatrixMemoryLocation(Mp);
   HYPRE_Int             n = hypre_ParCSRMatrixNumRows(Mp);
   HYPRE_Int             i, bad = 0, any_bad;
   HYPRE_Complex        *diag = hypre_TAlloc(HYPRE_Complex, n, HYPRE_MEMORY_HOST);
   HYPRE_Complex        *scale = hypre_TAlloc(HYPRE_Complex, n, HYPRE_MEMORY_HOST);
   HYPRE_Complex        *work = hypre_ParVectorLocalData(pcd_data->w_work);

   hypre_TMemcpy(diag, hypre_ParVectorLocalData(pcd_data->mass_diag),
                 HYPRE_Complex, n, HYPRE_MEMORY_HOST, location);

   /* Check finiteness before computing the scale: abs() and comparisons of
    * NaNs trap in builds with floating-point exceptions enabled. The row
    * sums are local, so ranks may skip them independently. */
   for (i = 0; i < n && !bad; i++)
   {
      bad = !isfinite(hypre_creal(diag[i])) || !isfinite(hypre_cimag(diag[i]));
   }
   if (!bad)
   {
      /* Absolute row sums of Mp give the scale */
      hypre_CSRMatrixComputeRowSum(hypre_ParCSRMatrixDiag(Mp), NULL, NULL, work, 1, 1.0, "set");
      hypre_CSRMatrixComputeRowSum(hypre_ParCSRMatrixOffd(Mp), NULL, NULL, work, 1, 1.0, "add");
      hypre_TMemcpy(scale, work, HYPRE_Complex, n, HYPRE_MEMORY_HOST, location);
      for (i = 0; i < n && !bad; i++)
      {
         bad = !isfinite(hypre_creal(scale[i])) || !isfinite(hypre_cimag(scale[i])) ||
               hypre_cabs(diag[i]) <= hypre_max(HYPRE_REAL_MIN,
                                                HYPRE_REAL_EPSILON * hypre_cabs(scale[i]));
      }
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
   HYPRE_UNUSED_VAR(f);
   HYPRE_UNUSED_VAR(u);

   hypre_SolverResetIsSetup(&pcd_data->base);
   /* The pressure operators must match MGR's coarse operator A */
   bad = !hypre_MGRPCDMatchingMatrix(A, pcd_data->Fp) ||
         !hypre_MGRPCDMatchingMatrix(A, pcd_data->Ap) ||
         !hypre_MGRPCDMatchingMatrix(A, pcd_data->Mp);
   hypre_MPI_Allreduce(&bad, &any_bad, 1, HYPRE_MPI_INT, hypre_MPI_MAX,
                       hypre_ParCSRMatrixComm(A));
   if (any_bad)
   {
      hypre_error_w_msg(HYPRE_ERROR_ARG,
                        "MGR PCD requires square operators with matching communicators, partitions, and memory locations!");
      return hypre_error_flag;
   }

   /* Matrix addresses do not track changed values, dimensions, or allocations.
    * Rebuild owned data on every setup; only injected solvers may request reuse
    * (hypre_SolverSetSetupReuse, or e.g. BoomerAMG's setup type 0). */
   hypre_MGRPCDDestroyInternals(pcd_data);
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
            hypre_MGRPCDCall(pcd_data, 1, pcd_data->mp_solver, pcd_data->Mp,
                             pcd_data->w_work, pcd_data->z_work))
   {
      return hypre_error_flag;
   }

   if (!pcd_data->ap_solver)
   {
      hypre_MGRPCDCreateDefaultApSolver(pcd_data, 1);
   }
   if (!hypre_SolverSetupReuseRequested((hypre_Solver *) pcd_data->ap_solver))
   {
      HYPRE_Int saved = hypre_error_flag;
      HYPRE_Int ierr = hypre_MGRPCDCall(pcd_data, 1, pcd_data->ap_solver, pcd_data->Ap,
                                        pcd_data->w_work, pcd_data->z_work);

      /* An exactly singular pressure Laplacian can give a zero pivot. Only
       * retry this specific failure of the owned solver. The default coarse
       * elimination skips zero pivots. */
      if (ierr == HYPRE_ERROR_GENERIC && pcd_data->ap_solver_owned &&
          hypre_ParAMGDataGSSetup((hypre_ParAMGData *) pcd_data->ap_solver) == HYPRE_GE_ZERO_PIVOT)
      {
         hypre_error_flag = saved;
         HYPRE_SolverDestroy(pcd_data->ap_solver);
         hypre_MGRPCDCreateDefaultApSolver(pcd_data, 0);
         ierr = hypre_MGRPCDCall(pcd_data, 1, pcd_data->ap_solver, pcd_data->Ap,
                                 pcd_data->w_work, pcd_data->z_work);
      }
      if (ierr)
      {
         return hypre_error_flag;
      }
   }
   hypre_SolverSetIsSetup(&pcd_data->base);
   return hypre_error_flag;
}

/* Mp^{-1} b: the injected solver or the (lumped) mass diagonal scaling */
static HYPRE_Int
hypre_MGRPCDMassSolve(hypre_MGRPCDData *pcd_data, hypre_ParVector *b, hypre_ParVector *x)
{
   if (pcd_data->mp_solver)
   {
      return hypre_MGRPCDCall(pcd_data, 0, pcd_data->mp_solver, pcd_data->Mp, b, x);
   }
   hypre_ParVectorSetZeros(x);
   hypre_ParVectorPointwiseDivpy(b, pcd_data->mass_diag, x);
   return 0;
}

/* Apply a linear coarse preconditioner: u = schur_sign * PCD * f. The initial
 * value of u is ignored; no coarse residual matvec is needed here. */
HYPRE_Int
hypre_MGRPCDSolve(void *pcd_vdata, hypre_ParCSRMatrix *A,
                  hypre_ParVector *f, hypre_ParVector *u)
{
   hypre_MGRPCDData *pcd_data = (hypre_MGRPCDData *) pcd_vdata;
   hypre_ParVector  *z = pcd_data->z_work;
   hypre_ParVector  *w = pcd_data->w_work;
   HYPRE_UNUSED_VAR(A);

   if (!hypre_SolverSetupIsDone(&pcd_data->base))
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "MGR PCD solver has not been set up!");
      return hypre_error_flag;
   }

   if (pcd_data->apply_order == 0)
   {
      /* u = Mp^{-1} Fp Ap^{-1} f */
      if (hypre_MGRPCDCall(pcd_data, 0, pcd_data->ap_solver, pcd_data->Ap, f, z))
      {
         return hypre_error_flag;
      }
      hypre_ParCSRMatrixMatvec(1.0, pcd_data->Fp, z, 0.0, w);
      if (hypre_MGRPCDMassSolve(pcd_data, w, u))
      {
         return hypre_error_flag;
      }
   }
   else
   {
      /* u = Ap^{-1} Fp Mp^{-1} f */
      if (hypre_MGRPCDMassSolve(pcd_data, f, w))
      {
         return hypre_error_flag;
      }
      hypre_ParCSRMatrixMatvec(1.0, pcd_data->Fp, w, 0.0, z);
      if (hypre_MGRPCDCall(pcd_data, 0, pcd_data->ap_solver, pcd_data->Ap, z, u))
      {
         return hypre_error_flag;
      }
   }
   hypre_ParVectorScale((HYPRE_Complex) pcd_data->schur_sign, u);
   return hypre_error_flag;
}
