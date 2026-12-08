/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#include "_hypre_parcsr_ls.h"
#include "_hypre_utilities.hpp"

#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)

/* Locate each upper-triangular suffix once, instead of rescanning a pivot
 * row's lower prefix every time that row is used by another row. */
__global__ void
hypreGPUKernel_CSRMatrixILU0UpperStarts(hypre_DeviceItem &item,
                                        HYPRE_Int        num_rows,
                                        HYPRE_Int       *A_i,
                                        HYPRE_Int       *A_j,
                                        HYPRE_Int       *upper_starts)
{
   const HYPRE_Int row = (HYPRE_Int) hypre_gpu_get_grid_thread_id<1, 1>(item);
   if (row >= num_rows) { return; }
   HYPRE_Int first = A_i[row] + 1;
   HYPRE_Int last = A_i[row + 1];
   while (first < last)
   {
      const HYPRE_Int middle = first + (last - first) / 2;
      if (A_j[middle] < row) { first = middle + 1; }
      else { last = middle; }
   }
   upper_starts[row] = first;
}

/* One scalar row with ordered sparse updates and exact pivot checks. */
static __device__ __forceinline__ void
hypre_ILUBJLSFactorRow(HYPRE_Int row, HYPRE_Int *A_i, HYPRE_Int *A_j,
                       HYPRE_Complex *A_data, HYPRE_Int *upper_starts,
                       HYPRE_Int *error_row)
{
   const HYPRE_Int row_start = A_i[row];
   const HYPRE_Int row_end   = A_i[row + 1];

   for (HYPRE_Int p = row_start; p < row_end; p++)
   {
      if (!isfinite(A_data[p]))
      {
         atomicMin(error_row, row);
         A_data[row_start] = 0;
         return;
      }
   }

   /*
    * Iterate lower-triangular entries of row
    */
   for (HYPRE_Int k_pos = row_start + 1; k_pos < row_end; k_pos++)
   {
      // k is column index of the current lower-triangular entry being processed
      const HYPRE_Int k = A_j[k_pos];
      if (k >= row) { break; } /* do not pass diagonal*/

      const HYPRE_Int k_start = A_i[k];
      const HYPRE_Int k_end   = A_i[k + 1];

      /* A[k,k] is at k_start (diagonal-first); compute L multiplier */
      /* Validate exactly the pivot used by the division. */
      const HYPRE_Complex pivot = A_data[k_start];
      if (pivot == 0 || !isfinite(pivot))
      {
         atomicMin(error_row, row);
         A_data[row_start] = 0;
         return;
      }
      A_data[k_pos] /= pivot;
      const HYPRE_Complex mult = A_data[k_pos];

      /*
       * Update A[row,j] -= mult * A[k,j] for j > k common to both rows.
       */
      HYPRE_Int pk = upper_starts[k];

      /* All update columns are greater than k. Entries through k_pos
       * therefore cannot match; do not rescan that prefix for every pivot. */
      HYPRE_Int pi = k_pos + 1;
      while (pk < k_end)
      {
         const HYPRE_Int j = A_j[pk];
         if (j == row)
         {
            /* j is the diagonal position of row 'row' */
            A_data[row_start] -= mult * A_data[pk];
            pk++;
         }
         else
         {
            while (pi < row_end && A_j[pi] < j) { pi++; }
            /* The separately stored diagonal can still match while j < row.
             * Once j > row, exhausting the off-diagonal entries is final. */
            if (pi == row_end && j > row) { break; }
            if (pi < row_end && A_j[pi] == j)
            {
               A_data[pi] -= mult * A_data[pk];
            }
            pk++;
         }
      }
   }
   HYPRE_Int bad = A_data[row_start] == 0;
   for (HYPRE_Int p = row_start; p < row_end; p++) { bad |= !isfinite(A_data[p]); }
   if (bad)
   {
      atomicMin(error_row, row);
      A_data[row_start] = 0;
   }

}

__global__ void
hypreGPUKernel_CSRMatrixILU0LevelSetFactorize(hypre_DeviceItem &item,
                                              HYPRE_Int level_set_size,
                                              HYPRE_Int *level_set_rows,
                                              HYPRE_Int *A_i, HYPRE_Int *A_j,
                                              HYPRE_Complex *A_data,
                                              HYPRE_Int *upper_starts,
                                              HYPRE_Int *error_row)
{
   const HYPRE_Int tid = (HYPRE_Int) hypre_gpu_get_grid_thread_id<1, 1>(item);
   if (tid < level_set_size)
   {
      hypre_ILUBJLSFactorRow(level_set_rows[tid], A_i, A_j, A_data,
                             upper_starts, error_row);
   }
}

/* Every level in this bounded batch fits the one block. Synchronizing all
 * threads orders predecessor factor writes before the next dependent level. */
__global__ void
hypreGPUKernel_CSRMatrixILU0LevelSetFactorizeSingleBlock(hypre_DeviceItem &item,
                                                         HYPRE_Int num_levels,
                                                         HYPRE_Int *level_set_offsets,
                                                         HYPRE_Int *level_set_rows,
                                                         HYPRE_Int *A_i, HYPRE_Int *A_j,
                                                         HYPRE_Complex *A_data,
                                                         HYPRE_Int *upper_starts,
                                                         HYPRE_Int *error_row)
{
   const HYPRE_Int tid = (HYPRE_Int) hypre_gpu_get_thread_id<1>(item);
   for (HYPRE_Int lvl = 0; lvl < num_levels; lvl++)
   {
      const HYPRE_Int offset = level_set_offsets[lvl];
      const HYPRE_Int size = level_set_offsets[lvl + 1] - offset;
      if (tid < size)
      {
         hypre_ILUBJLSFactorRow(level_set_rows[offset + tid], A_i, A_j, A_data,
                                upper_starts, error_row);
      }
      __syncthreads();
   }
}

/* Consecutive levels that fit in one block can share a kernel. Scalar
 * batches use the full legal block capacity and size the block to their
 * widest level. Block synchronization preserves the dependency order. */
static HYPRE_Int
hypre_ILUBJLSSingleBlockBatchEnd(HYPRE_Int *offsets, HYPRE_Int first,
                                 HYPRE_Int num_levels, HYPRE_Int block_size,
                                 HYPRE_Int *max_width)
{
   /* Bound the number of synchronizations per launch for deep schedules. */
   const HYPRE_Int max_batch_levels = 1024;
   HYPRE_Int end = first + 1;
   *max_width = offsets[end] - offsets[first];
   if (*max_width > block_size) { return end; }
   while (end < num_levels && end - first < max_batch_levels &&
          offsets[end + 1] - offsets[end] <= block_size)
   {
      *max_width = hypre_max(*max_width, offsets[end + 1] - offsets[end]);
      end++;
   }
   return end;
}

HYPRE_Int
hypre_CSRMatrixILU0LevelSetFactorization(hypre_CSRMatrix *A,
                                         HYPRE_Int        num_low_levels,
                                         HYPRE_Int       *low_set_offsets,
                                         HYPRE_Int       *d_low_set_offsets,
                                         HYPRE_Int       *d_low_level_set_rows)
{
   HYPRE_Int      *A_i    = hypre_CSRMatrixI(A);
   HYPRE_Int      *A_j    = hypre_CSRMatrixJ(A);
   HYPRE_Complex  *A_data = hypre_CSRMatrixData(A);

   HYPRE_Int error_row = hypre_CSRMatrixNumRows(A);
   HYPRE_Int *d_error_row = hypre_TAlloc(HYPRE_Int, 1, HYPRE_MEMORY_DEVICE);
   hypre_TMemcpy(d_error_row, &error_row, HYPRE_Int, 1, HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);

   HYPRE_ANNOTATE_FUNC_BEGIN;

   dim3 bDim = hypre_GetDefaultDeviceBlockDimension();

   HYPRE_Int num_rows = hypre_CSRMatrixNumRows(A);
   HYPRE_Int *d_upper_starts = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_DEVICE);
   if (num_rows)
   {
      dim3 gDim = hypre_GetDefaultDeviceGridDimension(num_rows, "thread", bDim);
      HYPRE_GPU_LAUNCH(hypreGPUKernel_CSRMatrixILU0UpperStarts, gDim, bDim,
                       num_rows, A_i, A_j, d_upper_starts);
   }

   /*
    * Compute level sets sequentially.
    */
   for (HYPRE_Int lvl = 0; lvl < num_low_levels; lvl++)
   {
      const HYPRE_Int level_offset   = low_set_offsets[lvl];
      const HYPRE_Int level_set_size = low_set_offsets[lvl + 1] - level_offset;

      if (level_set_size <= 0)
      {
         continue;
      }

      if (d_low_set_offsets)
      {
         HYPRE_Int width;
         HYPRE_Int end = hypre_ILUBJLSSingleBlockBatchEnd(low_set_offsets, lvl,
                                                          num_low_levels, bDim.x, &width);
         if (end > lvl + 1)
         {
            HYPRE_GPU_LAUNCH(hypreGPUKernel_CSRMatrixILU0LevelSetFactorizeSingleBlock,
                             dim3(1), dim3(width), end - lvl, d_low_set_offsets + lvl,
                             d_low_level_set_rows, A_i, A_j, A_data, d_upper_starts, d_error_row);
            lvl = end - 1;
            continue;
         }
      }

      {
         dim3 gDim = hypre_GetDefaultDeviceGridDimension(level_set_size, "thread", bDim);

         HYPRE_GPU_LAUNCH(hypreGPUKernel_CSRMatrixILU0LevelSetFactorize, gDim, bDim,
                          level_set_size,
                          d_low_level_set_rows + level_offset,
                          A_i, A_j, A_data, d_upper_starts, d_error_row);
      }
   }

   hypre_TMemcpy(&error_row, d_error_row, HYPRE_Int, 1, HYPRE_MEMORY_HOST, HYPRE_MEMORY_DEVICE);
   /* Pool deallocation may not wait for asynchronous kernels/copies. */
   hypre_ForceSyncComputeStream();
   hypre_TFree(d_upper_starts, HYPRE_MEMORY_DEVICE);
   hypre_TFree(d_error_row, HYPRE_MEMORY_DEVICE);
   if (error_row < hypre_CSRMatrixNumRows(A))
   {
      char msg[128];
      hypre_sprintf(msg, "ILU type 60 zero/nonfinite pivot or result at factorization row %d", error_row);
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, msg);
   }
   hypre_SyncComputeStream();
   HYPRE_ANNOTATE_FUNC_END;

   return hypre_error_flag;
}

/* One thread solves each row, preserving the serial arithmetic order. */
template <HYPRE_Int upper>
__device__ __forceinline__ void
hypre_ILUBJLSSolveRow(HYPRE_Int row,
                      HYPRE_Int *A_i, HYPRE_Int *A_j,
                      HYPRE_Complex *A_data, HYPRE_Complex *f)
{
   const HYPRE_Int first = A_i[row];
   const HYPRE_Int end = A_i[row + 1];
   HYPRE_Complex value = f[row];
   if (upper)
   {
      for (HYPRE_Int p = end - 1; p > first; p--)
      {
         if (A_j[p] < row) { break; }
         value -= A_data[p] * f[A_j[p]];
      }
      f[row] = value / A_data[first];
   }
   else
   {
      for (HYPRE_Int p = first + 1; p < end; p++)
      {
         if (A_j[p] >= row) { break; }
         value -= A_data[p] * f[A_j[p]];
      }
      f[row] = value;
   }

}

/*--------------------------------------------------------------------------
 * GPU kernel for one triangular level-set substitution step.
 * Levels are supplied in dependency order for the selected direction.
 * Uses diagonal-first CSR format.
 *
 * Each thread solves one row in the level.
 *--------------------------------------------------------------------------*/

template <HYPRE_Int upper>
__global__ void
hypreGPUKernel_CSRMatrixILU0LevelSetSolve(hypre_DeviceItem  &item,
                                          HYPRE_Int          level_set_size,
                                          HYPRE_Int         *level_set_rows,
                                          HYPRE_Int         *A_i,
                                          HYPRE_Int         *A_j,
                                          HYPRE_Complex     *A_data,
                                          HYPRE_Complex     *f)
{
   const HYPRE_Int row_index = hypre_gpu_get_block_id<1>(item) *
                               hypre_gpu_get_num_threads<1>(item) +
                               hypre_gpu_get_thread_id<1>(item);
   if (row_index < level_set_size)
   {
      hypre_ILUBJLSSolveRow<upper>(level_set_rows[row_index],
                                   A_i, A_j, A_data, f);
   }
}


template <HYPRE_Int upper>
__global__ void __launch_bounds__(1024u)
hypreGPUKernel_CSRMatrixILU0LevelSetSolveSingleBlock(hypre_DeviceItem  &item,
                                                     HYPRE_Int          num_levels,
                                                     HYPRE_Int         *level_set_offsets,
                                                     HYPRE_Int         *level_set_rows,
                                                     HYPRE_Int         *A_i,
                                                     HYPRE_Int         *A_j,
                                                     HYPRE_Complex     *A_data,
                                                     HYPRE_Complex     *f)
{
   const HYPRE_Int row_index = (HYPRE_Int) hypre_gpu_get_thread_id<1>(item);
   for (HYPRE_Int lvl = 0; lvl < num_levels; lvl++)
   {
      const HYPRE_Int offset = level_set_offsets[lvl];
      const HYPRE_Int size = level_set_offsets[lvl + 1] - offset;
      if (row_index < size)
      {
         hypre_ILUBJLSSolveRow<upper>(level_set_rows[offset + row_index],
                                      A_i, A_j, A_data, f);
      }
      __syncthreads();
   }
}

/* A Debug launch must not synchronize while a graph capture is active.
 * Check native launch status after each enqueue in both build modes. */
#define hypre_ILUBJLSLaunch(kernel, grid, block, stream, ...) do { \
   hypre_DeviceItem item = NULL; \
   kernel <<< (grid), (block), 0, (stream) >>> \
      (item, __VA_ARGS__); \
} while (0)
HYPRE_Int
hypre_CSRMatrixILU0LevelSetTraverse(hypre_CSRMatrix *A, HYPRE_Int upper,
                                    HYPRE_Int num_levels, HYPRE_Int *offsets,
                                    HYPRE_Int *d_offsets, HYPRE_Int *rows, HYPRE_Complex *f,
                                    HYPRE_Int block_capacity, void *stream_handle)
{
   /* Preserve the scalar-level launch width; batching has its own capacity. */
   dim3 bDim(128);
   auto stream = static_cast<hypre_DeviceStream>(stream_handle);
   for (HYPRE_Int level = 0; level < num_levels; level++)
   {
      HYPRE_Int size = offsets[level + 1] - offsets[level];
      if (!size) { continue; }
      HYPRE_Int width, end = level + 1;
      if (d_offsets)
      {
         end = hypre_ILUBJLSSingleBlockBatchEnd(offsets, level, num_levels,
                                                block_capacity, &width);
      }
      dim3 gDim = hypre_GetDefaultDeviceGridDimension(size, "thread", bDim);
      if (d_offsets && (end > level + 1 ||
                        (block_capacity == HYPRE_MAX_NTHREADS_BLOCK && size <= block_capacity)))
      {
         if (upper)
         {
            hypre_ILUBJLSLaunch(hypreGPUKernel_CSRMatrixILU0LevelSetSolveSingleBlock<1>,
                                dim3(1), dim3(width), stream, end - level, d_offsets + level,
                                rows, hypre_CSRMatrixI(A), hypre_CSRMatrixJ(A), hypre_CSRMatrixData(A), f);
         }
         else
         {
            hypre_ILUBJLSLaunch(hypreGPUKernel_CSRMatrixILU0LevelSetSolveSingleBlock<0>,
                                dim3(1), dim3(width), stream, end - level, d_offsets + level,
                                rows, hypre_CSRMatrixI(A), hypre_CSRMatrixJ(A), hypre_CSRMatrixData(A), f);
         }
         level = end - 1;
      }
      else if (upper)
      {
         hypre_ILUBJLSLaunch(hypreGPUKernel_CSRMatrixILU0LevelSetSolve<1>, gDim, bDim, stream,
                             size, rows + offsets[level], hypre_CSRMatrixI(A),
                             hypre_CSRMatrixJ(A), hypre_CSRMatrixData(A), f);
      }
      else
      {
         hypre_ILUBJLSLaunch(hypreGPUKernel_CSRMatrixILU0LevelSetSolve<0>, gDim, bDim, stream,
                             size, rows + offsets[level], hypre_CSRMatrixI(A),
                             hypre_CSRMatrixJ(A), hypre_CSRMatrixData(A), f);
      }
#if defined(HYPRE_USING_CUDA)
      cudaError_t error = cudaGetLastError();
      if (error != cudaSuccess) { return (HYPRE_Int) error; }
#else
      hipError_t error = hipGetLastError();
      if (error != hipSuccess) { return (HYPRE_Int) error; }
#endif
   }
   return 0;
}


#undef hypre_ILUBJLSLaunch

HYPRE_Int
hypre_CSRMatrixILU0LevelSetLSolve(hypre_CSRMatrix *A, HYPRE_Int num_levels,
                                  HYPRE_Int *offsets, HYPRE_Int *rows,
                                  HYPRE_Complex *f)
{
   if (hypre_CSRMatrixILU0LevelSetTraverse(A, 0, num_levels, offsets, NULL, rows, f, 0,
                                           hypre_HandleComputeStream(hypre_handle())))
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "ILUBJLS uncaptured triangular launch failed");
   }
   return hypre_error_flag;
}

HYPRE_Int
hypre_CSRMatrixILU0LevelSetUSolve(hypre_CSRMatrix *A, HYPRE_Int num_levels,
                                  HYPRE_Int *offsets, HYPRE_Int *rows,
                                  HYPRE_Complex *f)
{
   if (hypre_CSRMatrixILU0LevelSetTraverse(A, 1, num_levels, offsets, NULL, rows, f, 0,
                                           hypre_HandleComputeStream(hypre_handle())))
   {
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, "ILUBJLS uncaptured triangular launch failed");
   }
   return hypre_error_flag;
}

#endif
