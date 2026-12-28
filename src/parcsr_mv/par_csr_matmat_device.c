/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#include "_hypre_onedpl.hpp"
#include "_hypre_parcsr_mv.h"
#include "_hypre_utilities.hpp"

#if defined(HYPRE_USING_GPU)

/*--------------------------------------------------------------------------
 * hypre_ParCSRMatMatDiagFindCol
 *
 * Binary search for col in the entries [begin, end) of j, which are sorted by
 * column. If col_map is given, columns are compared by their global indices.
 * Returns the position of the entry or -1 if there is none.
 *--------------------------------------------------------------------------*/

static __device__ __forceinline__
HYPRE_Int
hypre_ParCSRMatMatDiagFindCol(HYPRE_BigInt   col,
                              HYPRE_Int      begin,
                              HYPRE_Int      end,
                              HYPRE_Int     *j,
                              HYPRE_BigInt  *col_map)
{
   while (begin < end)
   {
      const HYPRE_Int    mid     = begin + (end - begin) / 2;
      const HYPRE_BigInt col_mid = col_map ? col_map[j[mid]] : (HYPRE_BigInt) j[mid];

      if (col_mid == col)
      {
         return mid;
      }
      else if (col_mid < col)
      {
         begin = mid + 1;
      }
      else
      {
         end = mid;
      }
   }

   return -1;
}

/*--------------------------------------------------------------------------
 * hypre_GPUKernelParCSRMatMatDiag
 *
 * The rows of BT must be sorted by column (hypre_ParCSRMatrixTranspose does it).
 * The rows of A can have any order.
 *--------------------------------------------------------------------------*/

__global__ void
hypre_GPUKernelParCSRMatMatDiag(hypre_DeviceItem &item,
                                HYPRE_Int         num_rows,
                                HYPRE_Int        *A_diag_i,
                                HYPRE_Int        *A_diag_j,
                                HYPRE_Complex    *A_diag_data,
                                HYPRE_Int        *A_offd_i,
                                HYPRE_Int        *A_offd_j,
                                HYPRE_Complex    *A_offd_data,
                                HYPRE_Int        *BT_diag_i,
                                HYPRE_Int        *BT_diag_j,
                                HYPRE_Complex    *BT_diag_data,
                                HYPRE_Int        *BT_offd_i,
                                HYPRE_Int        *BT_offd_j,
                                HYPRE_Complex    *BT_offd_data,
                                HYPRE_BigInt     *A_col_map_offd,
                                HYPRE_BigInt     *BT_col_map_offd,
                                HYPRE_Complex    *C_diag_data)
{
   const HYPRE_Int row = hypre_gpu_get_grid_thread_id<1, 1>(item);

   if (row < num_rows)
   {
      HYPRE_Complex sum = 0.0;

      /* Process diagonal part of A */
      for (HYPRE_Int kA = A_diag_i[row]; kA < A_diag_i[row + 1]; kA++)
      {
         const HYPRE_Int kB = hypre_ParCSRMatMatDiagFindCol(A_diag_j[kA],
                                                            BT_diag_i[row], BT_diag_i[row + 1],
                                                            BT_diag_j, NULL);
         if (kB >= 0)
         {
            sum += A_diag_data[kA] * BT_diag_data[kB];
         }
      }

      /* Process off-diagonal part of A */
      for (HYPRE_Int kA = A_offd_i[row]; kA < A_offd_i[row + 1]; kA++)
      {
         const HYPRE_Int kB = hypre_ParCSRMatMatDiagFindCol(A_col_map_offd[A_offd_j[kA]],
                                                            BT_offd_i[row], BT_offd_i[row + 1],
                                                            BT_offd_j, BT_col_map_offd);
         if (kB >= 0)
         {
            sum += A_offd_data[kA] * BT_offd_data[kB];
         }
      }

      C_diag_data[row] = sum;
   }
}

/*--------------------------------------------------------------------------
 * hypre_ParCSRMatMatDiagDevice
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_ParCSRMatMatDiagDevice(hypre_ParCSRMatrix  *A,
                             hypre_ParCSRMatrix  *BT,
                             hypre_ParCSRMatrix  *C)
{
   HYPRE_Int             num_rows        = hypre_ParCSRMatrixNumRows(A);
   hypre_CSRMatrix      *A_diag          = hypre_ParCSRMatrixDiag(A);
   hypre_CSRMatrix      *A_offd          = hypre_ParCSRMatrixOffd(A);
   hypre_CSRMatrix      *BT_diag         = hypre_ParCSRMatrixDiag(BT);
   hypre_CSRMatrix      *BT_offd         = hypre_ParCSRMatrixOffd(BT);
   hypre_CSRMatrix      *C_diag          = hypre_ParCSRMatrixDiag(C);

   HYPRE_Int            *C_diag_i        = hypre_CSRMatrixI(C_diag);
   HYPRE_Int            *C_diag_j        = hypre_CSRMatrixJ(C_diag);

   hypre_GpuProfilingPushRange("ParCSRMatMatDiag");

   /* Set up C_diag_i and C_diag_j */
#if defined(HYPRE_USING_SYCL)
   hypre_SequenceSycl(C_diag_i, C_diag_i + num_rows + 1, 0);
   hypre_SequenceSycl(C_diag_j, C_diag_j + num_rows, 0);
#else
   HYPRE_THRUST_CALL(sequence, C_diag_i, C_diag_i + num_rows + 1, 0);
   HYPRE_THRUST_CALL(sequence, C_diag_j, C_diag_j + num_rows, 0);
#endif

   /* Update device column maps if needed */
   hypre_ParCSRMatrixCopyColMapOffdToDevice(A);
   hypre_ParCSRMatrixCopyColMapOffdToDevice(BT);

   /* Launch GPU kernel */
   const dim3 bDim = hypre_GetDefaultDeviceBlockDimension();
   const dim3 gDim = hypre_GetDefaultDeviceGridDimension(num_rows, "threads", bDim);

   HYPRE_GPU_LAUNCH( hypre_GPUKernelParCSRMatMatDiag, gDim, bDim,
                     num_rows,
                     hypre_CSRMatrixI(A_diag),
                     hypre_CSRMatrixJ(A_diag),
                     hypre_CSRMatrixData(A_diag),
                     hypre_CSRMatrixI(A_offd),
                     hypre_CSRMatrixJ(A_offd),
                     hypre_CSRMatrixData(A_offd),
                     hypre_CSRMatrixI(BT_diag),
                     hypre_CSRMatrixJ(BT_diag),
                     hypre_CSRMatrixData(BT_diag),
                     hypre_CSRMatrixI(BT_offd),
                     hypre_CSRMatrixJ(BT_offd),
                     hypre_CSRMatrixData(BT_offd),
                     hypre_ParCSRMatrixDeviceColMapOffd(A),
                     hypre_ParCSRMatrixDeviceColMapOffd(BT),
                     hypre_CSRMatrixData(C_diag) );

   hypre_GpuProfilingPopRange();

   return hypre_error_flag;
}

#endif /* if defined(HYPRE_USING_GPU) */
