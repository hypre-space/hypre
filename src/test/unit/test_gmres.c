/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "HYPRE_parcsr_ls.h"
#include "hypre_unit.h"

hypre_int
main(hypre_int argc, char *argv[])
{
   MPI_Comm           comm = hypre_MPI_COMM_SELF;
   HYPRE_IJMatrix     matrix;
   HYPRE_IJVector     rhs, solution;
   HYPRE_ParCSRMatrix A;
   HYPRE_ParVector    b, x;
   HYPRE_Solver       solver;
   HYPRE_BigInt       rows[2] = {0, 1};
   HYPRE_Int          counts[2] = {1, 1};
   HYPRE_Complex      diagonal[2] = {2.0, 3.0};
   HYPRE_Complex      zero[2] = {0.0, 0.0};
   HYPRE_Real         norm;
   HYPRE_Int          iterations;
   HYPRE_Int          error = 0;

   hypre_MPI_Init(&argc, &argv);
   HYPRE_Initialize();
   HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
   HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);

   hypre_printf("Test1_GMRESExactWarmStart: ");

   HYPRE_IJMatrixCreate(comm, 0, 1, 0, 1, &matrix);
   HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR);
   HYPRE_IJMatrixInitialize(matrix);
   HYPRE_IJMatrixSetValues(matrix, 2, counts, rows, rows, diagonal);
   HYPRE_IJMatrixAssemble(matrix);
   HYPRE_IJMatrixGetObject(matrix, (void **) &A);

   HYPRE_IJVectorCreate(comm, 0, 1, &rhs);
   HYPRE_IJVectorSetObjectType(rhs, HYPRE_PARCSR);
   HYPRE_IJVectorInitialize(rhs);
   HYPRE_IJVectorSetValues(rhs, 2, rows, diagonal);
   HYPRE_IJVectorAssemble(rhs);
   HYPRE_IJVectorGetObject(rhs, (void **) &b);

   HYPRE_IJVectorCreate(comm, 0, 1, &solution);
   HYPRE_IJVectorSetObjectType(solution, HYPRE_PARCSR);
   HYPRE_IJVectorInitialize(solution);
   HYPRE_IJVectorSetValues(solution, 2, rows, zero);
   HYPRE_IJVectorAssemble(solution);
   HYPRE_IJVectorGetObject(solution, (void **) &x);

   HYPRE_ParCSRGMRESCreate(comm, &solver);
   HYPRE_GMRESSetTol(solver, 0.25);
   HYPRE_ParCSRGMRESSetup(solver, A, b, x);
   HYPRE_ParCSRGMRESSolve(solver, A, b, x);
   HYPRE_GMRESGetFinalRelativeResidualNorm(solver, &norm);
   HYPRE_UNIT_CHECK_INT(error, "nonzero first residual", norm > 0.0 && norm <= 0.25, 1);

   /* Reuse the solver with the exact solution of the same system. */
   HYPRE_ParVectorSetConstantValues(x, 1.0);
   HYPRE_ParCSRGMRESSolve(solver, A, b, x);
   HYPRE_GMRESGetFinalRelativeResidualNorm(solver, &norm);
   HYPRE_GMRESGetNumIterations(solver, &iterations);
   HYPRE_UNIT_CHECK_REAL(error, "final relative residual", norm, 0.0, 0.0);
   HYPRE_UNIT_CHECK_INT(error, "iterations", iterations, 0);

   HYPRE_ParCSRGMRESDestroy(solver);
   HYPRE_IJVectorDestroy(solution);
   HYPRE_IJVectorDestroy(rhs);
   HYPRE_IJMatrixDestroy(matrix);
   HYPRE_UNIT_CHECK_INT(error, "HYPRE error", HYPRE_GetError(), 0);
   HYPRE_UNIT_PRINT_TEST_RESULT(0, error, comm);

   HYPRE_Finalize();
   hypre_MPI_Finalize();

   return error;
}
