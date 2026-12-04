/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

/* Test PCG with an exact initial solution of 2*x = 2. */

#include "HYPRE.h"
#include "HYPRE_krylov.h"
#include "HYPRE_parcsr_ls.h"
#include "_hypre_parcsr_mv.h"
#include "hypre_unit.h"

HYPRE_Int
main(HYPRE_Int argc, char *argv[])
{
   HYPRE_BigInt       starts[2] = {0, 1};
   HYPRE_Int          error = 0, my_id;
   hypre_ParCSRMatrix *A;
   hypre_CSRMatrix    *diag;
   hypre_ParVector    *b, *x;

   hypre_MPI_Init(&argc, &argv);
   hypre_MPI_Comm_rank(hypre_MPI_COMM_WORLD, &my_id);
   HYPRE_Initialize();
   HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
   HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);

   A = hypre_ParCSRMatrixCreate(hypre_MPI_COMM_SELF, 1, 1, starts, starts, 0, 1, 0);
   hypre_ParCSRMatrixInitialize_v2(A, HYPRE_MEMORY_HOST);
   diag = hypre_ParCSRMatrixDiag(A);
   hypre_CSRMatrixI(diag)[0] = 0;
   hypre_CSRMatrixI(diag)[1] = 1;
   hypre_CSRMatrixJ(diag)[0] = 0;
   hypre_CSRMatrixData(diag)[0] = 2.0;
   b = hypre_ParVectorCreate(hypre_MPI_COMM_SELF, 1, starts);
   hypre_ParVectorInitialize_v2(b, HYPRE_MEMORY_HOST);
   hypre_ParVectorSetConstantValues(b, 2.0);
   x = hypre_ParVectorCloneDeep_v2(b, HYPRE_MEMORY_HOST);

   /* Include solver defaults, both norms, logging, and relative change. */
   for (HYPRE_Int options = 0; options < 8; options++)
   {
      HYPRE_Solver solver;
      HYPRE_Int    status, iterations = -1, converged = -1;
      HYPRE_Real   norm = -1.0;

      hypre_ParVectorSetConstantValues(x, 1.0);
      HYPRE_ParCSRPCGCreate(hypre_MPI_COMM_SELF, &solver);
      if (options & 1) { HYPRE_PCGSetTwoNorm(solver, 1); }
      if (options & 2) { HYPRE_PCGSetLogging(solver, 1); }
      if (options & 4) { HYPRE_PCGSetRelChange(solver, 1); }
      HYPRE_UNIT_CHECK_INT(error, "PCGSetup",
                           HYPRE_ParCSRPCGSetup(solver, (HYPRE_ParCSRMatrix) A,
                                               (HYPRE_ParVector) b, (HYPRE_ParVector) x), 0);
      status = HYPRE_ParCSRPCGSolve(solver, (HYPRE_ParCSRMatrix) A,
                                   (HYPRE_ParVector) b, (HYPRE_ParVector) x);
      /* Solve errors accumulate, so clear them before querying diagnostics. */
      HYPRE_ClearAllErrors();
      HYPRE_PCGGetNumIterations(solver, &iterations);
      HYPRE_PCGGetConverged(solver, &converged);
      HYPRE_PCGGetFinalRelativeResidualNorm(solver, &norm);
      HYPRE_UNIT_CHECK_INT(error, "PCGSolve", status, 0);
      HYPRE_UNIT_CHECK_INT(error, "iterations", iterations, 0);
      HYPRE_UNIT_CHECK_INT(error, "converged", converged, 1);
      HYPRE_UNIT_CHECK_INT(error, "residual norm is zero", norm == 0.0, 1);
      HYPRE_UNIT_CHECK_INT(error, "solution is unchanged",
                           hypre_VectorData(hypre_ParVectorLocalVector(x))[0] == 1.0, 1);
      HYPRE_ParCSRPCGDestroy(solver);
   }

   hypre_ParVectorDestroy(x);
   hypre_ParVectorDestroy(b);
   hypre_ParCSRMatrixDestroy(A);
   HYPRE_UNIT_CHECK_INT(error, "hypre errors", HYPRE_GetError(), 0);
   if (my_id == 0)
   {
      hypre_printf("Test1_PCGExactInitialGuess: %s\n", error ? "FAILED" : "PASSED");
   }
   HYPRE_Finalize();
   hypre_MPI_Finalize();
   return error;
}
