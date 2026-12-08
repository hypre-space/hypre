/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#include "_hypre_parcsr_ls.h"
#include "_hypre_utilities.hpp"

#if defined(HYPRE_USING_GPU)

/* The input permutation storage belongs to the caller, not these wrappers. */
static void
hypre_ILUSetupDeviceDestroyPermutations(hypre_IntArray *perm,
                                        hypre_IntArray *qperm,
                                        hypre_IntArray *rperm,
                                        hypre_IntArray *rqperm,
                                        hypre_IntArray *h_perm,
                                        hypre_IntArray *h_rperm)
{
   if (perm)  { hypre_IntArrayData(perm) = NULL; }
   if (qperm) { hypre_IntArrayData(qperm) = NULL; }

   hypre_IntArrayDestroy(perm);
   hypre_IntArrayDestroy(qperm);
   hypre_IntArrayDestroy(rperm);
   hypre_IntArrayDestroy(rqperm);
   hypre_IntArrayDestroy(h_perm);
   hypre_IntArrayDestroy(h_rperm);
}

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSComputeLevels
 *
 * Build lower and upper dependency levels from diagonal-first CSR.
 *--------------------------------------------------------------------------*/

static HYPRE_Int
hypre_ILUBJLSComputeLevels(hypre_CSRMatrix  *A,
                           HYPRE_Int       **low_set_offsets_ptr,
                           HYPRE_Int       **low_level_sets_ptr,
                           HYPRE_Int       **upp_set_offsets_ptr,
                           HYPRE_Int       **upp_level_sets_ptr,
                           HYPRE_Int        *num_levels_low_ptr,
                           HYPRE_Int        *num_levels_upp_ptr,
                           HYPRE_Int        *max_level_set_size,
                           HYPRE_Int         symmetric)
{
   HYPRE_Int   num_rows = hypre_CSRMatrixNumRows(A);
   HYPRE_Int  *A_i = hypre_CSRMatrixI(A), *A_j = hypre_CSRMatrixJ(A);
   HYPRE_Int  *row_level = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_HOST);

   *max_level_set_size = 0;
   /* Reuse the row-level buffer after emitting each schedule. Traversal order
    * initializes every dependency before it is read, so zeroing is unnecessary.
    * Keep ascending row order within levels, as in the original schedules. */
   for (HYPRE_Int upper = 0; upper < 2; upper++)
   {
      HYPRE_Int num_levels = 1;
      HYPRE_Int *offsets, *rows;
      if (symmetric && upper)
      {
         /* Structural symmetry reverses every lower dependency into an upper
          * dependency. Copy lower cohorts in reverse order, preserving stable
          * row order without another histogram or row-level traversal. */
         num_levels = *num_levels_low_ptr;
         HYPRE_Int *low_offsets = *low_set_offsets_ptr;
         HYPRE_Int *low_rows = *low_level_sets_ptr;
         offsets = hypre_TAlloc(HYPRE_Int, num_levels + 1, HYPRE_MEMORY_HOST);
         rows = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_HOST);
         offsets[0] = 0;
         for (HYPRE_Int level = 0; level < num_levels; level++)
         {
            HYPRE_Int low_level = num_levels - 1 - level;
            HYPRE_Int width = low_offsets[low_level + 1] - low_offsets[low_level];
            offsets[level + 1] = offsets[level] + width;
            if (width > 0)
            {
               hypre_TMemcpy(rows + offsets[level], low_rows + low_offsets[low_level],
                             HYPRE_Int, width, HYPRE_MEMORY_HOST, HYPRE_MEMORY_HOST);
            }
         }
         /* The copied upper cohorts have the same maximum width as lower. */
      }
      else
      {
         for (HYPRE_Int step = 0; step < num_rows; step++)
         {
            HYPRE_Int row = upper ? num_rows - 1 - step : step;
            HYPRE_Int level = 0;
            if (upper)
            {
               for (HYPRE_Int j = A_i[row + 1] - 1; j >= A_i[row] && A_j[j] > row; j--)
               {
                  level = hypre_max(level, row_level[A_j[j]] + 1);
               }
            }
            else
            {
               for (HYPRE_Int j = A_i[row] + 1; j < A_i[row + 1] && A_j[j] < row; j++)
               {
                  level = hypre_max(level, row_level[A_j[j]] + 1);
               }
            }
            row_level[row] = level;
            num_levels = hypre_max(num_levels, level + 1);
         }

         HYPRE_Int *positions = hypre_CTAlloc(HYPRE_Int, num_levels, HYPRE_MEMORY_HOST);
         offsets = hypre_TAlloc(HYPRE_Int, num_levels + 1, HYPRE_MEMORY_HOST);
         rows = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_HOST);
         for (HYPRE_Int row = 0; row < num_rows; row++)
         {
            positions[row_level[row]]++;
         }
         offsets[0] = 0;
         for (HYPRE_Int level = 0; level < num_levels; level++)
         {
            HYPRE_Int width = positions[level];
            offsets[level + 1] = offsets[level] + width;
            *max_level_set_size = hypre_max(*max_level_set_size, width);
            /* The histogram is no longer needed; reuse it as insertion cursors. */
            positions[level] = offsets[level];
         }
         for (HYPRE_Int row = 0; row < num_rows; row++)
         {
            rows[positions[row_level[row]]++] = row;
         }
         hypre_TFree(positions, HYPRE_MEMORY_HOST);
      }

      if (upper)
      {
         *num_levels_upp_ptr = num_levels;
         *upp_set_offsets_ptr = offsets;
         *upp_level_sets_ptr = rows;
      }
      else
      {
         *num_levels_low_ptr = num_levels;
         *low_set_offsets_ptr = offsets;
         *low_level_sets_ptr = rows;
      }
   }
   hypre_TFree(row_level, HYPRE_MEMORY_HOST);
   return hypre_error_flag;
}

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSCheckStructure
 *
 * Validate diagonal-first CSR with sorted, unique off-diagonals.
 * Check structural symmetry using all stored entries, including zeros.
 *--------------------------------------------------------------------------*/

static HYPRE_Int
hypre_ILUBJLSCheckStructure(hypre_CSRMatrix *A, HYPRE_Int *symmetric)
{
   HYPRE_Int n = hypre_CSRMatrixNumRows(A), *ia = hypre_CSRMatrixI(A);
   HYPRE_Int *ja = hypre_CSRMatrixJ(A);
   *symmetric = 1;
   if (n != hypre_CSRMatrixNumCols(A) || ia[0] != 0 ||
       ia[n] != hypre_CSRMatrixNumNonzeros(A))
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "ILU type 60 requires square valid local CSR");
      return hypre_error_flag;
   }
   HYPRE_Int *next_upper = hypre_TAlloc(HYPRE_Int, n, HYPRE_MEMORY_HOST);
   for (HYPRE_Int row = 0; row < n; row++)
   {
      if (ia[row] < 0 || ia[row] >= ia[row + 1] || ia[row + 1] > ia[n] || ja[ia[row]] != row)
      {
         char msg[128];
         hypre_sprintf(msg, "ILU type 60 missing diagonal or invalid CSR at factor row %d", row);
         hypre_error_w_msg(HYPRE_ERROR_GENERIC, msg);
         hypre_TFree(next_upper, HYPRE_MEMORY_HOST);
         return hypre_error_flag;
      }
      next_upper[row] = ia[row] + 1;
      for (HYPRE_Int p = ia[row] + 1; p < ia[row + 1]; p++)
      {
         HYPRE_Int col = ja[p];
         if (col < 0 || col >= n || col == row ||
             (p > ia[row] + 1 && ja[p - 1] >= col))
         {
            hypre_error_w_msg(HYPRE_ERROR_GENERIC,
                              "ILU type 60 requires bounded unique columns and sorted off-diagonals");
            hypre_TFree(next_upper, HYPRE_MEMORY_HOST);
            return hypre_error_flag;
         }
         if (col < row)
         {
            /* Sorted off-diagonals put all lower entries before the upper
             * suffix. Its cursor is ready when a later row visits this row. */
            next_upper[row]++;
            if (*symmetric)
            {
               /* Every lower neighbor is an earlier, fully validated row.
                * Reverse upper edges arrive in ascending order, so validation
                * and symmetry matching can share this single CSR traversal. */
               HYPRE_Int reverse = next_upper[col];
               if (reverse == ia[col + 1] || ja[reverse] != row)
               {
                  *symmetric = 0;
               }
               else
               {
                  next_upper[col]++;
               }
            }
         }
      }
   }
   /* Matched lower edges form an injection into the upper edges. Exhausting
    * every upper cursor also rules out unmatched upper edges, without an
    * additional CSR traversal or relying on equal edge counts. Continue all
    * structural validation above even after discovering asymmetry. */
   for (HYPRE_Int row = 0; row < n && *symmetric; row++)
   {
      if (next_upper[row] != ia[row + 1]) { *symmetric = 0; }
   }
   hypre_TFree(next_upper, HYPRE_MEMORY_HOST);
   return 0;
}

/*--------------------------------------------------------------------------
 * hypre_ILUSetupDevice
 *
 * ILU(0), ILUK, ILUT setup on the device
 *
 * Arguments:
 *    A = input matrix
 *    perm_data  = permutation array indicating ordering of rows.
 *                 Could come from a CF_marker array or a reordering routine.
 *    qperm_data = permutation array indicating ordering of columns
 *    nI  = number of internal unknowns
 *    nLU = size of incomplete factorization, nLU should obey nLU <= nI.
 *          Schur complement is formed if nLU < n
 *
 * This function will form the global Schur Matrix if nLU < n
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_ILUSetupDevice(hypre_ParILUData       *ilu_data,
                     hypre_ParCSRMatrix     *A,
                     HYPRE_Int              *perm_data,
                     HYPRE_Int              *qperm_data,
                     HYPRE_Int               n,
                     HYPRE_Int               nLU,
                     hypre_CSRMatrix       **BLUptr,
                     hypre_ParCSRMatrix    **matSptr,
                     hypre_CSRMatrix       **Eptr,
                     hypre_CSRMatrix       **Fptr)
{
   /* Input ILU data */
   HYPRE_Int                ilu_type            = hypre_ParILUDataIluType(ilu_data);
   HYPRE_Int                fill_level          = hypre_ParILUDataLfil(ilu_data);
   HYPRE_Int                max_row_nnz         = hypre_ParILUDataMaxRowNnz(ilu_data);
   HYPRE_Real              *droptol             = hypre_ParILUDataDroptol(ilu_data);
   HYPRE_Int                iter_setup_type     = hypre_ParILUDataIterativeSetupType(ilu_data);
   HYPRE_Int                iter_setup_option   = hypre_ParILUDataIterativeSetupOption(ilu_data);
   HYPRE_Int                iter_setup_max_iter = hypre_ParILUDataIterativeSetupMaxIter(ilu_data);
   HYPRE_Complex            iter_setup_tol      = hypre_ParILUDataIterativeSetupTolerance(ilu_data);

   /* Input matrix data */
   MPI_Comm                 comm                = hypre_ParCSRMatrixComm(A);
   HYPRE_MemoryLocation     memory_location     = hypre_ParCSRMatrixMemoryLocation(A);
   hypre_ParCSRMatrix      *matS                = NULL;
   hypre_CSRMatrix         *A_diag              = NULL;
   hypre_CSRMatrix         *A_offd              = hypre_ParCSRMatrixOffd(A);
   hypre_CSRMatrix         *h_A_offd            = NULL;
   HYPRE_Int               *A_offd_i            = NULL;
   HYPRE_Int               *A_offd_j            = NULL;
   HYPRE_Real              *A_offd_data         = NULL;
   hypre_CSRMatrix         *SLU                 = NULL;

   /* Permutation arrays */
   HYPRE_Int               *rperm_data          = NULL;
   HYPRE_Int               *rqperm_data         = NULL;
   hypre_IntArray          *perm                = NULL;
   hypre_IntArray          *rperm               = NULL;
   hypre_IntArray          *qperm               = NULL;
   hypre_IntArray          *rqperm              = NULL;
   hypre_IntArray          *h_perm              = NULL;
   hypre_IntArray          *h_rperm             = NULL;

   /* Variables for matS */
   HYPRE_Int                m                   = n - nLU;
   HYPRE_Int                nI                  = nLU; //use default
   HYPRE_Int                e                   = 0;
   HYPRE_Int                m_e                 = m;
   HYPRE_Int               *S_diag_i            = NULL;
   hypre_CSRMatrix         *S_offd              = NULL;
   HYPRE_Int               *S_offd_i            = NULL;
   HYPRE_Int               *S_offd_j            = NULL;
   HYPRE_Real              *S_offd_data         = NULL;
   HYPRE_BigInt            *S_offd_colmap       = NULL;
   HYPRE_Int                S_offd_nnz;
   HYPRE_Int                S_offd_ncols;
   HYPRE_Int                S_diag_nnz;

   hypre_ParCSRMatrix      *Apq                 = NULL;
   hypre_ParCSRMatrix      *ALU                 = NULL;
   hypre_ParCSRMatrix      *parL                = NULL;
   hypre_ParCSRMatrix      *parU                = NULL;
   hypre_ParCSRMatrix      *parS                = NULL;
   HYPRE_Real              *parD                = NULL;
   HYPRE_Int               *uend                = NULL;

   /* Local variables */
   HYPRE_BigInt             big_m               = (HYPRE_BigInt) m;
   HYPRE_BigInt            *send_buf            = NULL;
   hypre_ParCSRCommPkg     *comm_pkg;
   hypre_ParCSRCommHandle  *comm_handle;
   HYPRE_Int                num_sends, begin, end;
   HYPRE_BigInt             total_rows, col_starts[2];
   HYPRE_Int                i, j, k1, k2, k3, col;
   HYPRE_Int                my_id, num_procs;

   hypre_MPI_Comm_size(comm, &num_procs);
   hypre_MPI_Comm_rank(comm, &my_id);

   /* Sanity checks */
#if !defined(HYPRE_USING_UNIFIED_MEMORY)
   if (ilu_type == 0 && fill_level)
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC,
                        "ILUK setup on device runs requires unified memory!");
      return hypre_error_flag;
   }
   else if (ilu_type == 10 && fill_level)
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC,
                        "GMRES+ILUK setup on device runs requires unified memory!");
      return hypre_error_flag;
   }
#endif

   /* Build the inverse permutation arrays */
   if (perm_data && qperm_data)
   {
      /* Create arrays */
      perm   = hypre_IntArrayCreate(n);
      qperm  = hypre_IntArrayCreate(n);

      /* Set existing data */
      hypre_IntArrayData(perm)  = perm_data;
      hypre_IntArrayData(qperm) = qperm_data;

      /* Initialize arrays */
      hypre_IntArrayInitialize_v2(perm, memory_location);
      hypre_IntArrayInitialize_v2(qperm, memory_location);

      /* Compute inverse permutation arrays */
      hypre_IntArrayInverseMapping(perm, &rperm);
      hypre_IntArrayInverseMapping(qperm, &rqperm);

      rqperm_data = hypre_IntArrayData(rqperm);
   }

   /* Only call ILU when we really have a matrix on this processor */
   if (n > 0)
   {
      /*
       * Apply ILU factorization to the entire A_diag
       *
       * | L \ U (B) L^{-1}F  |
       * | EU^{-1}   L \ U (S)|
       *
       * Extract submatrix L_B U_B, L_S U_S, EU_B^{-1}, L_B^{-1}F
       * Note that in this function after ILU, all rows are sorted
       * in a way different than HYPRE. Diagonal is not listed in the front
       */

      if (ilu_type == 60)
      {
#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)
         /*
          * Level-set ILU0 factorization on permuted matrix.
          * The factorized matrix is kept in hypre's diagonal-first CSR format
          * and the level-set row arrays are stored in ilu_data for the solve phase.
          */

         HYPRE_ANNOTATE_REGION_BEGIN("ILUBJLSPrepareStructure");
         /* Permute A_diag: A_diag = A_diag(perm, qperm) */
         hypre_CSRMatrixPermute(hypre_ParCSRMatrixDiag(A), perm_data, rqperm_data, &A_diag);

         hypre_CSRMatrixSortRow(A_diag);

         /* Move diagonal to first position in each row (required by level-set kernels) */
         hypre_CSRMatrixMoveDiagFirstOrderedDevice(A_diag);

         HYPRE_ANNOTATE_REGION_END("ILUBJLSPrepareStructure");
         HYPRE_ANNOTATE_REGION_BEGIN("ILUBJLSHostStructure");
         /* Only the CSR structure is needed on the host. Clone_v2 would also
          * allocate and zero an unused nnz-sized values array. */
         HYPRE_Int num_rows = hypre_CSRMatrixNumRows(A_diag);
         HYPRE_Int nnz = hypre_CSRMatrixNumNonzeros(A_diag);
         hypre_CSRMatrix *A_diag_h = hypre_CSRMatrixCreate(num_rows,
                                                           hypre_CSRMatrixNumCols(A_diag), nnz);
         hypre_CSRMatrixMemoryLocation(A_diag_h) = HYPRE_MEMORY_HOST;
         hypre_CSRMatrixI(A_diag_h) = hypre_TAlloc(HYPRE_Int, num_rows + 1, HYPRE_MEMORY_HOST);
         hypre_CSRMatrixJ(A_diag_h) = hypre_TAlloc(HYPRE_Int, nnz, HYPRE_MEMORY_HOST);
         hypre_TMemcpy(hypre_CSRMatrixI(A_diag_h), hypre_CSRMatrixI(A_diag), HYPRE_Int,
                       num_rows + 1, HYPRE_MEMORY_HOST, HYPRE_MEMORY_DEVICE);
         hypre_TMemcpy(hypre_CSRMatrixJ(A_diag_h), hypre_CSRMatrixJ(A_diag), HYPRE_Int,
                       nnz, HYPRE_MEMORY_HOST, HYPRE_MEMORY_DEVICE);
         HYPRE_ANNOTATE_REGION_END("ILUBJLSHostStructure");

         HYPRE_Int symmetric;
         if (hypre_ILUBJLSCheckStructure(A_diag_h, &symmetric))
         {
            hypre_CSRMatrixDestroy(A_diag_h);
            hypre_CSRMatrixDestroy(A_diag);
            hypre_ILUSetupDeviceDestroyPermutations(perm, qperm, rperm, rqperm, h_perm, h_rperm);
            return hypre_error_flag;
         }

         /* Compute lower and upper level sets on the permuted sparsity structure */
         HYPRE_Int *h_low_set_offsets = NULL;
         HYPRE_Int *h_low_level_sets  = NULL;
         HYPRE_Int *h_upp_set_offsets = NULL;
         HYPRE_Int *h_upp_level_sets  = NULL;
         HYPRE_Int  low_num_levels, upp_num_levels, max_level_set_size;

         HYPRE_ANNOTATE_REGION_BEGIN("ILUBJLSHostLevels");
         hypre_ILUBJLSComputeLevels(A_diag_h,
                                    &h_low_set_offsets, &h_low_level_sets,
                                    &h_upp_set_offsets, &h_upp_level_sets,
                                    &low_num_levels,    &upp_num_levels,
                                    &max_level_set_size, symmetric);

         HYPRE_ANNOTATE_REGION_END("ILUBJLSHostLevels");
         hypre_CSRMatrixDestroy(A_diag_h);

         /* Copy level-set row arrays to device */
         HYPRE_Int *d_low_level_set_rows = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_DEVICE);
         HYPRE_Int *d_upp_level_set_rows = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_DEVICE);

         hypre_TMemcpy(d_low_level_set_rows, h_low_level_sets, HYPRE_Int, num_rows,
                       HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
         hypre_TMemcpy(d_upp_level_set_rows, h_upp_level_sets, HYPRE_Int, num_rows,
                       HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);

         hypre_TFree(h_low_level_sets, HYPRE_MEMORY_HOST);
         hypre_TFree(h_upp_level_sets, HYPRE_MEMORY_HOST);

         HYPRE_Int *d_low_set_offsets = hypre_TAlloc(HYPRE_Int, low_num_levels + 1,
                                                     HYPRE_MEMORY_DEVICE);
         hypre_TMemcpy(d_low_set_offsets, h_low_set_offsets, HYPRE_Int, low_num_levels + 1,
                       HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);

         /* Run level-set ILU0 factorization on the permuted device matrix */
         HYPRE_ANNOTATE_REGION_BEGIN("ILUBJLSFactorization");
         hypre_CSRMatrixILU0LevelSetFactorization(A_diag, low_num_levels,
                                                  h_low_set_offsets, d_low_set_offsets,
                                                  d_low_level_set_rows);
         HYPRE_ANNOTATE_REGION_END("ILUBJLSFactorization");

         if (hypre_error_flag)
         {
            hypre_TFree(h_low_set_offsets, HYPRE_MEMORY_HOST);
            hypre_TFree(h_upp_set_offsets, HYPRE_MEMORY_HOST);
            hypre_TFree(d_low_set_offsets, HYPRE_MEMORY_DEVICE);
            hypre_TFree(d_low_level_set_rows, HYPRE_MEMORY_DEVICE);
            hypre_TFree(d_upp_level_set_rows, HYPRE_MEMORY_DEVICE);
            hypre_CSRMatrixDestroy(A_diag);
            hypre_ILUSetupDeviceDestroyPermutations(perm, qperm, rperm, rqperm, h_perm, h_rperm);
            return hypre_error_flag;
         }

         HYPRE_ANNOTATE_REGION_BEGIN("ILUBJLSReorderFactor");
         hypre_CSRMatrix *A_diag_ls = A_diag;
         HYPRE_Int *d_combined_perm = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_DEVICE);
         HYPRE_Int *d_ls_iperm = NULL, *d_low_old = NULL, *d_upp_old = NULL;
         /* Symmetric sparsity guarantees every upper dependency has a reverse
          * lower edge. Lower-level ordering therefore preserves both triangular
          * memberships, including stored zeros. Without that reverse edge a
          * storage permutation can move a U entry below the numeric diagonal. */
         if (symmetric)
         {
            /* Reorder the factor so rows belonging to the same lower level set are
             * stored contiguously. The permutation is applied after factorization,
             * so this changes only storage and vector indexing, not factor values. */
            d_ls_iperm = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_DEVICE);
            HYPRE_THRUST_CALL(scatter,
                              thrust::make_counting_iterator(0),
                              thrust::make_counting_iterator(num_rows),
                              d_low_level_set_rows,
                              d_ls_iperm);

            /* Remap upper level-set rows into the reordered factor's index space. */
            HYPRE_Int *d_upp_level_set_rows_ls = hypre_TAlloc(HYPRE_Int, num_rows,
                                                              HYPRE_MEMORY_DEVICE);
            HYPRE_THRUST_CALL(gather,
                              d_upp_level_set_rows,
                              d_upp_level_set_rows + num_rows,
                              d_ls_iperm,
                              d_upp_level_set_rows_ls);
            d_upp_old = d_upp_level_set_rows;
            d_upp_level_set_rows = d_upp_level_set_rows_ls;

            /* Compose the original permutation with the level-set row permutation. */
            if (perm_data)
            {
               HYPRE_THRUST_CALL(gather,
                                 d_low_level_set_rows,
                                 d_low_level_set_rows + num_rows,
                                 perm_data,
                                 d_combined_perm);
            }
            else
            {
               HYPRE_THRUST_CALL(copy, d_low_level_set_rows,
                                 d_low_level_set_rows + num_rows, d_combined_perm);
            }

            /* Apply the same row and inverse-column permutation to the factor.
             * Sorting restores the ordering required by the triangular kernels. */
            A_diag_ls = NULL;
            hypre_CSRMatrixPermute(A_diag, d_low_level_set_rows, d_ls_iperm, &A_diag_ls);
            hypre_CSRMatrixSortRow(A_diag_ls);
            hypre_CSRMatrixMoveDiagFirstOrderedDevice(A_diag_ls);

            /* Rows are now stored in lower level-set order. */
            HYPRE_Int *d_low_level_set_rows_ls = hypre_TAlloc(HYPRE_Int, num_rows,
                                                              HYPRE_MEMORY_DEVICE);
            HYPRE_THRUST_CALL(sequence, d_low_level_set_rows_ls,
                              d_low_level_set_rows_ls + num_rows, 0);
            d_low_old = d_low_level_set_rows;
            d_low_level_set_rows = d_low_level_set_rows_ls;

         }
         else
         {
            if (perm_data)
            {
               hypre_TMemcpy(d_combined_perm, perm_data, HYPRE_Int, num_rows,
                             HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_DEVICE);
            }
            else
            {
               HYPRE_THRUST_CALL(sequence, d_combined_perm, d_combined_perm + num_rows, 0);
            }
         }

         HYPRE_ANNOTATE_REGION_END("ILUBJLSReorderFactor");
         HYPRE_Int *d_upp_set_offsets = hypre_TAlloc(HYPRE_Int, upp_num_levels + 1,
                                                     HYPRE_MEMORY_DEVICE);
         hypre_TMemcpy(d_upp_set_offsets, h_upp_set_offsets, HYPRE_Int, upp_num_levels + 1,
                       HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);
         ilu_data->d_low_level_set_offsets = d_low_set_offsets;
         ilu_data->d_upp_level_set_offsets = d_upp_set_offsets;
         ilu_data->ls_singleblock = max_level_set_size <= HYPRE_MAX_NTHREADS_BLOCK ?
                                    max_level_set_size : 0;
         /* Store level-set data in ilu_data for the solve phase */
         hypre_ParILUDataNumLowLevels(ilu_data)       = low_num_levels;
         hypre_ParILUDataLowLevelSetOffsets(ilu_data) = h_low_set_offsets;
         hypre_ParILUDataDLowLevelSetRows(ilu_data)   = d_low_level_set_rows;
         hypre_ParILUDataNumUppLevels(ilu_data)       = upp_num_levels;
         hypre_ParILUDataUppLevelSetOffsets(ilu_data) = h_upp_set_offsets;
         hypre_ParILUDataDUppLevelSetRows(ilu_data)   = d_upp_level_set_rows;
         hypre_ParILUDataCombinedPermD(ilu_data)      = d_combined_perm;

         /* Type 60 has no Schur complement. Transfer factor ownership instead
          * of allocating/copying the entire CSR again just to destroy it below. */
         HYPRE_ANNOTATE_REGION_BEGIN("ILUBJLSStoreFactor");
         if (nLU == num_rows)
         {
            *BLUptr = A_diag_ls;
            *Eptr = hypre_CSRMatrixCreate(0, 0, 0);
            *Fptr = hypre_CSRMatrixCreate(0, 0, 0);
            hypre_CSRMatrixInitialize_v2(*Eptr, 0, memory_location);
            hypre_CSRMatrixInitialize_v2(*Fptr, 0, memory_location);
         }
         else
         {
            hypre_ParILUExtractEBFC(A_diag_ls, nLU, BLUptr, &SLU, Eptr, Fptr);
         }
         /* Thrust no-sync and HIP D2D copies may still reference the old row
          * arrays, inverse permutation and factor storage. Pool deallocation
          * does not wait for them. Synchronize once at the setup boundary. */
         hypre_ForceSyncComputeStream();
         hypre_TFree(d_ls_iperm, HYPRE_MEMORY_DEVICE);
         hypre_TFree(d_low_old, HYPRE_MEMORY_DEVICE);
         hypre_TFree(d_upp_old, HYPRE_MEMORY_DEVICE);
         if (A_diag_ls != A_diag && A_diag_ls != *BLUptr)
         {
            hypre_CSRMatrixDestroy(A_diag_ls);
         }
         if (A_diag != *BLUptr) { hypre_CSRMatrixDestroy(A_diag); }
         HYPRE_ANNOTATE_REGION_END("ILUBJLSStoreFactor");
#else
         hypre_error_w_msg(HYPRE_ERROR_GENERIC, "ILU type 60 requires CUDA/HIP device execution");
         hypre_ILUSetupDeviceDestroyPermutations(perm, qperm, rperm, rqperm, h_perm, h_rperm);
         return hypre_error_flag;
#endif
      }
      else
      {
#if !defined(HYPRE_USING_SYCL)
         if ((fill_level == 0) && !(ilu_type % 10))
         {
            /* Copy diagonal matrix into a new place with permutation
             * That is, A_diag = A_diag(perm,qperm); */
            hypre_CSRMatrixPermute(hypre_ParCSRMatrixDiag(A), perm_data, rqperm_data, &A_diag);

            /* Compute ILU0 on the device */
            if (iter_setup_type)
            {
               hypre_ILUSetupIterativeILU0Device(A_diag, iter_setup_type, iter_setup_option,
                                                 iter_setup_max_iter, iter_setup_tol,
                                                 &hypre_ParILUDataIterativeSetupNumIter(ilu_data),
                                                 &hypre_ParILUDataIterativeSetupHistory(ilu_data));
            }
            else
            {
               hypre_CSRMatrixILU0(A_diag);
            }

            hypre_ParILUExtractEBFC(A_diag, nLU, BLUptr, &SLU, Eptr, Fptr);
            hypre_CSRMatrixDestroy(A_diag);
         }
         else
#endif
         {
            hypre_ParILURAPReorder(A, perm_data, rqperm_data, &Apq);
#if defined(HYPRE_USING_SYCL)
            /* WM: note - ILU0 is not yet available in oneMKL sparse */
            if (fill_level == 0 && !(ilu_type % 10))
            {
               hypre_ILUSetupILU0(Apq, NULL, NULL, n, n, &parL, &parD, &parU, &parS, &uend);
            }
#endif
            if (fill_level != 0 && !(ilu_type % 10))
            {
               hypre_ILUSetupILUK(Apq, fill_level, NULL, NULL, n, n, &parL, &parD, &parU, &parS, &uend);
            }
            else if ((ilu_type % 10) == 1)
            {
               hypre_ParCSRMatrixMigrate(Apq, HYPRE_MEMORY_HOST);
               hypre_ILUSetupILUT(Apq, max_row_nnz, droptol, NULL, NULL, n, n,
                                  &parL, &parD, &parU, &parS, &uend);
            }

            hypre_ParCSRMatrixDestroy(Apq);
            hypre_TFree(uend, HYPRE_MEMORY_HOST);
            hypre_ParCSRMatrixDestroy(parS);

            hypre_ILUSetupLDUtoVendor(parL, parD, parU, &ALU);
            if ((ilu_type % 10) == 1)
            {
               hypre_TFree(parD, HYPRE_MEMORY_HOST);
            }
            else
            {
               hypre_TFree(parD, HYPRE_MEMORY_DEVICE);
            }
            hypre_ParCSRMatrixDestroy(parL);
            hypre_ParCSRMatrixDestroy(parU);

            hypre_ParILUExtractEBFC(hypre_ParCSRMatrixDiag(ALU), nLU,
                                    BLUptr, &SLU, Eptr, Fptr);
            hypre_ParCSRMatrixDestroy(ALU);
         }
      } /* end else (ilu_type != 60) */
   }
   else
   {
      *BLUptr = NULL;
      *Eptr = NULL;
      *Fptr = NULL;
      SLU = NULL;
   }

   /* Type 60 is block Jacobi (nLU == n) and never forms a Schur block.
    * Both successful/empty ranks and rank-local factorization failures return
    * to the same outer failure reduction; an extra Schur reduction here would
    * mismatch that reduction when only one rank fails. */
   if (ilu_type == 60)
   {
      hypre_CSRMatrixDestroy(SLU);
      *matSptr = NULL;
      hypre_ILUSetupDeviceDestroyPermutations(perm, qperm, rperm, rqperm, h_perm, h_rperm);
      return hypre_error_flag;
   }

   /* Compute total rows in Schur block */

   hypre_MPI_Allreduce(&big_m, &total_rows, 1, HYPRE_MPI_BIG_INT, hypre_MPI_SUM, comm);

   /* only form when total_rows > 0 */
   if (total_rows > 0)
   {
      /* now create S - need to get new column start */
      {
         HYPRE_BigInt global_start;
         hypre_MPI_Scan(&big_m, &global_start, 1, HYPRE_MPI_BIG_INT, hypre_MPI_SUM, comm);
         col_starts[0] = global_start - m;
         col_starts[1] = global_start;
      }

      if (!SLU)
      {
         SLU = hypre_CSRMatrixCreate(0, 0, 0);
         hypre_CSRMatrixInitialize(SLU);
      }

      S_diag_i = hypre_CSRMatrixI(SLU);
      hypre_TMemcpy(&S_diag_nnz, S_diag_i + m, HYPRE_Int, 1,
                    HYPRE_MEMORY_HOST, hypre_CSRMatrixMemoryLocation(SLU));

      /* Build ParCSRMatrix matS
       * For example when np == 3 the new matrix takes the following form
       * |IS_1 E_12 E_13|
       * |E_21 IS_2 E_22| = S
       * |E_31 E_32 IS_3|
       * In which IS_i is the cusparse ILU factorization of S_i in one matrix
       * */

      /* We did nothing to A_offd, so all the data kept, just reorder them
       * The create function takes comm, global num rows/cols,
       *    row/col start, num cols offd, nnz diag, nnz offd
       */
      S_offd_nnz = hypre_CSRMatrixNumNonzeros(A_offd);
      S_offd_ncols = hypre_CSRMatrixNumCols(A_offd);

      matS = hypre_ParCSRMatrixCreate(comm,
                                      total_rows,
                                      total_rows,
                                      col_starts,
                                      col_starts,
                                      S_offd_ncols,
                                      S_diag_nnz,
                                      S_offd_nnz);

      /* first put diagonal data in */
      hypre_CSRMatrixDestroy(hypre_ParCSRMatrixDiag(matS));
      hypre_ParCSRMatrixDiag(matS) = SLU;

      /* now start to construct offdiag of S */
      S_offd = hypre_ParCSRMatrixOffd(matS);
      hypre_CSRMatrixInitialize_v2(S_offd, 0, HYPRE_MEMORY_HOST);
      S_offd_i = hypre_CSRMatrixI(S_offd);
      S_offd_j = hypre_CSRMatrixJ(S_offd);
      S_offd_data = hypre_CSRMatrixData(S_offd);
      S_offd_colmap = hypre_CTAlloc(HYPRE_BigInt, S_offd_ncols, HYPRE_MEMORY_HOST);

      /* Set/Move A_offd to host */
      h_A_offd = (hypre_GetActualMemLocation(memory_location) == hypre_MEMORY_DEVICE) ?
                 hypre_CSRMatrixClone_v2(A_offd, 1, HYPRE_MEMORY_HOST) : A_offd;
      A_offd_i    = hypre_CSRMatrixI(h_A_offd);
      A_offd_j    = hypre_CSRMatrixJ(h_A_offd);
      A_offd_data = hypre_CSRMatrixData(h_A_offd);

      /* Clone permutation arrays on the host */
      if (rperm && perm)
      {
         h_perm  = hypre_IntArrayCloneDeep_v2(perm, HYPRE_MEMORY_HOST);
         h_rperm = hypre_IntArrayCloneDeep_v2(rperm, HYPRE_MEMORY_HOST);

         perm_data  = hypre_IntArrayData(h_perm);
         rperm_data = hypre_IntArrayData(h_rperm);
      }

      /* simply use a loop to copy data from A_offd */
      S_offd_i[0] = 0;
      k3 = 0;
      for (i = 1; i <= e; i++)
      {
         S_offd_i[i] = k3;
      }
      for (i = 0; i < m_e; i++)
      {
         col = (perm_data) ? perm_data[i + nI] : i + nI;
         k1 = A_offd_i[col];
         k2 = A_offd_i[col + 1];
         for (j = k1; j < k2; j++)
         {
            S_offd_j[k3] = A_offd_j[j];
            S_offd_data[k3++] = A_offd_data[j];
         }
         S_offd_i[i + 1 + e] = k3;
      }

      /* give I, J, DATA to S_offd */
      hypre_CSRMatrixI(S_offd) = S_offd_i;
      hypre_CSRMatrixJ(S_offd) = S_offd_j;
      hypre_CSRMatrixData(S_offd) = S_offd_data;

      /* now we need to update S_offd_colmap */
      comm_pkg = hypre_ParCSRMatrixCommPkg(A);

      /* setup comm_pkg if not yet built */
      if (!comm_pkg)
      {
         hypre_MatvecCommPkgCreate(A);
         comm_pkg = hypre_ParCSRMatrixCommPkg(A);
      }

      /* get total num of send */
      num_sends = hypre_ParCSRCommPkgNumSends(comm_pkg);
      begin = hypre_ParCSRCommPkgSendMapStart(comm_pkg, 0);
      end = hypre_ParCSRCommPkgSendMapStart(comm_pkg, num_sends);
      send_buf = hypre_TAlloc(HYPRE_BigInt, end - begin, HYPRE_MEMORY_HOST);

      /* copy new index into send_buf */
      for (i = 0; i < (end - begin); i++)
      {
         send_buf[i] = (rperm_data) ?
                       rperm_data[hypre_ParCSRCommPkgSendMapElmt(comm_pkg, i + begin)] -
                       nLU + col_starts[0] :
                       hypre_ParCSRCommPkgSendMapElmt(comm_pkg, i + begin) -
                       nLU + col_starts[0];
      }

      /* main communication */
      comm_handle = hypre_ParCSRCommHandleCreate(21, comm_pkg, send_buf, S_offd_colmap);
      hypre_ParCSRCommHandleDestroy(comm_handle);

      /* setup index */
      hypre_ParCSRMatrixColMapOffd(matS) = S_offd_colmap;

      hypre_ILUSortOffdColmap(matS);

      /* Move S_offd to final memory location */
      hypre_CSRMatrixMigrate(S_offd, memory_location);

      /* Free memory */
      hypre_TFree(send_buf, HYPRE_MEMORY_HOST);
      if (h_A_offd != A_offd)
      {
         hypre_CSRMatrixDestroy(h_A_offd);
      }
   } /* end of forming S */
   else
   {
      hypre_CSRMatrixDestroy(SLU);
   }

   /* Set output pointer */
   *matSptr = matS;

   hypre_ILUSetupDeviceDestroyPermutations(perm, qperm, rperm, rqperm, h_perm, h_rperm);

   return hypre_error_flag;
}

/*--------------------------------------------------------------------------
 * hypre_ILUSetupIterativeILU0Device
 *
 * This function computes an ILU0 iteratively with rocSPARSE.
 *
 * Input arguments:
 *   A - input matrix
 *   type - algorithm for computing iterative ILU0
 *   option - internal flags used by rocSPARSE
 *   max_iter - max. number of iterations
 *   tolerance - stopping criteria in iterative algorithm
 *
 * Output arguments:
 *   num_iter_ptr - number of iterations
 *   history_ptr - list of corrections and residual values for each iteration
 *                 (computed only when the 5th bit of option is active)
 *
 * Note: This function requires rocSPARSE 2.4.0 at least.
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_ILUSetupIterativeILU0Device(hypre_CSRMatrix  *A,
                                  HYPRE_Int         type,
                                  HYPRE_Int         option,
                                  HYPRE_Int         max_iter,
                                  HYPRE_Real        tolerance,
                                  HYPRE_Int        *num_iter_ptr,
                                  HYPRE_Real      **history_ptr)
{
#if defined (HYPRE_USING_ROCSPARSE) && (ROCSPARSE_VERSION >= 200400)
   /* Input matrix data */
   HYPRE_Int                 num_rows      = hypre_CSRMatrixNumRows(A);
   HYPRE_Int                 num_cols      = hypre_CSRMatrixNumCols(A);
   HYPRE_Int                 num_nonzeros  = hypre_CSRMatrixNumNonzeros(A);
   HYPRE_Int                *A_i           = hypre_CSRMatrixI(A);
   HYPRE_Int                *A_j           = hypre_CSRMatrixJ(A);
   HYPRE_Complex            *A_data        = hypre_CSRMatrixData(A);
   HYPRE_Complex            *A_data_new;

   /* Vendor math sparse libraries data */
   void                     *buffer        = NULL;
   rocsparse_index_base      idx_base      = rocsparse_index_base_zero;
   rocsparse_handle          handle        = hypre_HandleCusparseHandle(hypre_handle());
   rocsparse_datatype        data_type;
   size_t                    buffer_size;
   HYPRE_Int                 history_size;
#if (ROCSPARSE_VERSION >= 300400)
   HYPRE_Int                 num_free_iter = 10;
#endif

   /* Set default output */
   *num_iter_ptr = 0;

   /*-------------------------------------------------------------------------------------
    * 0. Sanity checks
    *-------------------------------------------------------------------------------------*/

   if (num_rows != num_cols)
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Not a square matrix!");
      return hypre_error_flag;
   }

#if defined(HYPRE_COMPLEX)
   hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Complex data type is not supported!");
   return hypre_error_flag;

#elif defined(HYPRE_LONG_DOUBLE)
   hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Long-double type is not supported!");
   return hypre_error_flag;

#elif defined(HYPRE_SINGLE)
   data_type = rocsparse_datatype_f32_r;

#else
   data_type = rocsparse_datatype_f64_r;
#endif

   HYPRE_ANNOTATE_FUNC_BEGIN;
   hypre_GpuProfilingPushRange("CSRMatrixITILU0");

   /*-------------------------------------------------------------------------------------
    * 1. Sort columns belonging to each row, then copy result to new matrix
    *-------------------------------------------------------------------------------------*/

   hypre_CSRMatrixSortRow(A);

   /* TODO (VPM): make use of a non-zero initial guess if available. */
   A_data_new = hypre_CTAlloc(HYPRE_Complex, num_nonzeros, HYPRE_MEMORY_DEVICE);

   /*-------------------------------------------------------------------------------------
    * 2. Get work array size
    *-------------------------------------------------------------------------------------*/

   HYPRE_ROCSPARSE_CALL(rocsparse_csritilu0_buffer_size(handle,
                                                        (rocsparse_itilu0_alg) type,
                                                        (rocsparse_int) option,
                                                        (rocsparse_int) max_iter,
                                                        (rocsparse_int) num_rows,
                                                        (rocsparse_int) num_nonzeros,
                                                        (const rocsparse_int*) A_i,
                                                        (const rocsparse_int*) A_j,
                                                        idx_base,
                                                        data_type,
                                                        &buffer_size));

   /*-------------------------------------------------------------------------------------
    * 3. Create work array on the device
    *-------------------------------------------------------------------------------------*/

   buffer = hypre_TAlloc(char, buffer_size, HYPRE_MEMORY_DEVICE);

   /*-------------------------------------------------------------------------------------
    * 4. Perform the analysis (pre-processing)
    *-------------------------------------------------------------------------------------*/

   hypre_GpuProfilingPushRange("Analysis");
   HYPRE_ROCSPARSE_CALL(rocsparse_csritilu0_preprocess(handle,
                                                       (rocsparse_itilu0_alg) type,
                                                       (rocsparse_int) option,
                                                       (rocsparse_int) max_iter,
                                                       (rocsparse_int) num_rows,
                                                       (rocsparse_int) num_nonzeros,
                                                       (const rocsparse_int*) A_i,
                                                       (const rocsparse_int*) A_j,
                                                       idx_base,
                                                       data_type,
                                                       buffer_size,
                                                       buffer));
   hypre_GpuProfilingPopRange();

   /*-------------------------------------------------------------------------------------
    * 5. Compute the numerical factorization iteratively
    *-------------------------------------------------------------------------------------*/

   *num_iter_ptr = max_iter;
   hypre_GpuProfilingPushRange("Factorization");
   HYPRE_ROCSPARSE_CALL(hypre_rocsparse_csritilu0_compute(handle,
                                                          (rocsparse_itilu0_alg) type,
                                                          (rocsparse_int) option,
                                                          (rocsparse_int*) num_iter_ptr,
#if (ROCSPARSE_VERSION >= 300400)
                                                          (rocsparse_int) num_free_iter,
#endif
                                                          tolerance,
                                                          (rocsparse_int) num_rows,
                                                          (rocsparse_int) num_nonzeros,
                                                          (const rocsparse_int*) A_i,
                                                          (const rocsparse_int*) A_j,
                                                          (const HYPRE_Complex*) A_data,
                                                          A_data_new,
                                                          idx_base,
                                                          buffer_size,
                                                          buffer));
   hypre_GpuProfilingPopRange();
   hypre_CSRMatrixData(A) = A_data_new;
   hypre_TFree(A_data, HYPRE_MEMORY_DEVICE);

   /*-------------------------------------------------------------------------------------
    * 6. Compute history if requested
    *-------------------------------------------------------------------------------------*/

   if (option & rocsparse_itilu0_option_convergence_history)
   {
      history_size = (*num_iter_ptr) * 2;
      *history_ptr = hypre_TAlloc(HYPRE_Complex, history_size, HYPRE_MEMORY_HOST);

      HYPRE_ROCSPARSE_CALL(hypre_rocsparse_csritilu0_history(handle,
                                                             (rocsparse_itilu0_alg) type,
                                                             (rocsparse_int*) num_iter_ptr,
                                                             *history_ptr,
                                                             buffer_size,
                                                             buffer));
   }

   /*-------------------------------------------------------------------------------------
    * 7. Free memory
    *-------------------------------------------------------------------------------------*/

   /* Free buffer */
   hypre_TFree(buffer, HYPRE_MEMORY_DEVICE);

   hypre_GpuProfilingPopRange();
   HYPRE_ANNOTATE_FUNC_END;
#else
   HYPRE_UNUSED_VAR(A);
   HYPRE_UNUSED_VAR(type);
   HYPRE_UNUSED_VAR(option);
   HYPRE_UNUSED_VAR(max_iter);
   HYPRE_UNUSED_VAR(tolerance);
   HYPRE_UNUSED_VAR(num_iter_ptr);
   HYPRE_UNUSED_VAR(history_ptr);

   hypre_error_w_msg(HYPRE_ERROR_GENERIC, "Iterative ILU0 requires rocSPARSE 2.4.0 at least!");
#endif

   return hypre_error_flag;
}

#endif /* defined(HYPRE_USING_GPU) */
