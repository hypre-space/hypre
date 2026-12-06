/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

/* Test that all-entry IJ retrieval returns global column indices. */

#include "HYPRE.h"
#include "HYPRE_IJ_mv.h"
#include "hypre_unit.h"

hypre_int
main(hypre_int argc, char *argv[])
{
   MPI_Comm       comm = hypre_MPI_COMM_WORLD;
   HYPRE_Int      my_id, num_procs, base, i, j, k;
   HYPRE_Int      error = 0;

   hypre_MPI_Init(&argc, &argv);
   hypre_MPI_Comm_rank(comm, &my_id);
   hypre_MPI_Comm_size(comm, &num_procs);
   HYPRE_Initialize();
   HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST);
   HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST);

   for (base = 0; base <= 3; base++)
   {
      HYPRE_IJMatrix matrix;
      HYPRE_BigInt  lower = base + 2 * my_id;
      HYPRE_BigInt  rows[2] = {lower, lower + 1};
      HYPRE_BigInt  cols[4] = {lower, lower + 1, lower + 1,
                             base + (2 * my_id + 2) % (2 * num_procs)};
      HYPRE_Int     ncols[2] = {2, 2};
      HYPRE_Complex values[4] = {2.0, -1.0, 3.0, -2.0};
      HYPRE_BigInt  returned_cols[4] = {-1, -1, -1, -1};
      HYPRE_Complex returned_values[4] = {0.0, 0.0, 0.0, 0.0};
      HYPRE_Complex selected_values[4] = {0.0, 0.0, 0.0, 0.0};

      error |= HYPRE_IJMatrixCreate(comm, lower, lower + 1, lower, lower + 1, &matrix);
      error |= HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR);
      error |= HYPRE_IJMatrixInitialize_v2(matrix, HYPRE_MEMORY_HOST);
      error |= HYPRE_IJMatrixSetValues(matrix, 2, ncols, rows, cols, values);
      error |= HYPRE_IJMatrixAssemble(matrix);
      error |= HYPRE_IJMatrixGetValues(matrix, 2, ncols, rows, cols, selected_values);
      error |= HYPRE_IJMatrixGetValues(matrix, -2, ncols, rows,
                                      returned_cols, returned_values);

      for (i = 0; i < 2; i++)
      {
         for (j = 2 * i; j < 2 * i + 2; j++)
         {
            HYPRE_Int found = 0;
            HYPRE_UNIT_CHECK_INT(error, "selected value", selected_values[j] == values[j], 1);
            for (k = 2 * i; k < 2 * i + 2; k++)
            {
               if (returned_cols[k] == cols[j] && returned_values[k] == values[j])
               {
                  found = 1;
               }
            }
            HYPRE_UNIT_CHECK_INT(error, "global column and value", found, 1);
         }
      }
      error |= HYPRE_IJMatrixDestroy(matrix);
   }

   if (my_id == 0)
   {
      hypre_printf("Test1_IJMatrixGetValuesColumnOrigin: ");
   }
   HYPRE_UNIT_PRINT_TEST_RESULT(my_id, error, comm);
   HYPRE_Finalize();
   hypre_MPI_Finalize();

   return error;
}
