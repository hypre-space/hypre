/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#include "_hypre_parcsr_ls.h"
#include "_hypre_utilities.hpp"
#include "par_ilu_device.h"

#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSFactorRow
 *
 * Factor one row using ordered sparse updates and check for invalid pivots.
 *--------------------------------------------------------------------------*/

static __device__ __forceinline__ void
hypre_ILUBJLSFactorRow(HYPRE_Int       row,
                       HYPRE_Int      *A_i,
                       HYPRE_Int      *A_j,
                       HYPRE_Complex  *A_data,
                       HYPRE_Int      *upper_starts,
                       HYPRE_Int      *error_row)
{
   const HYPRE_Int row_start = A_i[row];
   const HYPRE_Int row_end   = A_i[row + 1];

   /* Process the lower-triangular entries of the row. */
   for (HYPRE_Int k_pos = row_start + 1; k_pos < row_end; k_pos++)
   {
      const HYPRE_Int k = A_j[k_pos];
      if (k >= row)
      {
         break;
      }

      const HYPRE_Int k_start = A_i[k];
      const HYPRE_Int k_end   = A_i[k + 1];

      /* Check the diagonal-first pivot before computing the L multiplier. */
      const HYPRE_Complex pivot = A_data[k_start];
      if (pivot == 0 || !isfinite(pivot))
      {
         atomicMin(error_row, row);
         A_data[row_start] = 0;
         return;
      }
      A_data[k_pos] /= pivot;
      const HYPRE_Complex mult = A_data[k_pos];

      /* Update A[row,j] -= mult * A[k,j] for j > k common to both rows. */
      HYPRE_Int pk = upper_starts[k];

      /* All update columns are greater than k. Start the search after k_pos. */
      HYPRE_Int pi = k_pos + 1;
      while (pk < k_end)
      {
         const HYPRE_Int j = A_j[pk];
         if (j == row)
         {
            /* The diagonal is stored separately from the sorted columns. */
            A_data[row_start] -= mult * A_data[pk];
            pk++;
         }
         else
         {
            while (pi < row_end && A_j[pi] < j)
            {
               pi++;
            }

            /* The separately stored diagonal can still match while j < row. */
            if (pi == row_end && j > row)
            {
               break;
            }
            if (pi < row_end && A_j[pi] == j)
            {
               A_data[pi] -= mult * A_data[pk];
            }
            pk++;
         }
      }
   }

   /* Nonfinite inputs remain nonfinite through the row updates. */
   HYPRE_Int bad = A_data[row_start] == 0;
   for (HYPRE_Int p = row_start; p < row_end; p++)
   {
      bad |= !isfinite(A_data[p]);
   }
   if (bad)
   {
      atomicMin(error_row, row);
      A_data[row_start] = 0;
   }
}

/*--------------------------------------------------------------------------
 * hypreGPUKernel_CSRMatrixILU0LevelSetFactorize
 *
 * Factor one level with one thread per row.
 *--------------------------------------------------------------------------*/

__global__ void
hypreGPUKernel_CSRMatrixILU0LevelSetFactorize(hypre_DeviceItem  &item,
                                              HYPRE_Int          level_set_size,
                                              HYPRE_Int         *level_set_rows,
                                              HYPRE_Int         *A_i,
                                              HYPRE_Int         *A_j,
                                              HYPRE_Complex     *A_data,
                                              HYPRE_Int         *upper_starts,
                                              HYPRE_Int         *error_row)
{
   const HYPRE_Int tid = (HYPRE_Int) hypre_gpu_get_grid_thread_id<1, 1>(item);
   if (tid < level_set_size)
   {
      hypre_ILUBJLSFactorRow(level_set_rows[tid], A_i, A_j, A_data,
                             upper_starts, error_row);
   }
}

/*--------------------------------------------------------------------------
 * hypreGPUKernel_CSRMatrixILU0LevelSetFactorizeSingleBlock
 *
 * Factor a batch of levels and synchronize the block between levels.
 *--------------------------------------------------------------------------*/

__global__ void
hypreGPUKernel_CSRMatrixILU0LevelSetFactorizeSingleBlock(hypre_DeviceItem  &item,
                                                         HYPRE_Int          num_levels,
                                                         HYPRE_Int         *level_set_offsets,
                                                         HYPRE_Int         *level_set_rows,
                                                         HYPRE_Int         *A_i,
                                                         HYPRE_Int         *A_j,
                                                         HYPRE_Complex     *A_data,
                                                         HYPRE_Int         *upper_starts,
                                                         HYPRE_Int         *error_row)
{
   const HYPRE_Int tid = (HYPRE_Int) hypre_gpu_get_thread_id<1>(item);
   for (HYPRE_Int lvl = 0; lvl < num_levels; lvl++)
   {
      const HYPRE_Int offset = level_set_offsets[lvl];
      const HYPRE_Int size   = level_set_offsets[lvl + 1] - offset;
      if (tid < size)
      {
         hypre_ILUBJLSFactorRow(level_set_rows[offset + tid], A_i, A_j, A_data,
                                upper_starts, error_row);
      }
      block_sync(item);
   }
}

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSSingleBlockBatchEnd
 *
 * Find the end of a batch that fits in one block and report its widest level.
 *--------------------------------------------------------------------------*/

static HYPRE_Int
hypre_ILUBJLSSingleBlockBatchEnd(HYPRE_Int *offsets,
                                 HYPRE_Int  first,
                                 HYPRE_Int  num_levels,
                                 HYPRE_Int  block_size,
                                 HYPRE_Int *max_width)
{
   /* Bound the number of synchronizations per launch for deep schedules. */
   const HYPRE_Int max_batch_levels = 1024;
   HYPRE_Int       end              = first + 1;

   *max_width = offsets[end] - offsets[first];
   if (*max_width > block_size)
   {
      return end;
   }

   while (end < num_levels && end - first < max_batch_levels &&
          offsets[end + 1] - offsets[end] <= block_size)
   {
      *max_width = hypre_max(*max_width, offsets[end + 1] - offsets[end]);
      end++;
   }
   return end;
}

/*--------------------------------------------------------------------------
 * hypre_CSRMatrixILU0LevelSetFactorization
 *
 * Compute the ILU(0) factors in place in lower level-set order.
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_CSRMatrixILU0LevelSetFactorization(hypre_CSRMatrix *A,
                                         HYPRE_Int        num_low_levels,
                                         HYPRE_Int       *low_set_offsets,
                                         HYPRE_Int       *d_low_set_offsets,
                                         HYPRE_Int       *d_low_level_set_rows)
{
   HYPRE_Int      *A_i         = hypre_CSRMatrixI(A);
   HYPRE_Int      *A_j         = hypre_CSRMatrixJ(A);
   HYPRE_Complex  *A_data      = hypre_CSRMatrixData(A);

   HYPRE_Int       error_row   = hypre_CSRMatrixNumRows(A);
   HYPRE_Int      *d_error_row = hypre_TAlloc(HYPRE_Int, 1, HYPRE_MEMORY_DEVICE);
   hypre_TMemcpy(d_error_row, &error_row, HYPRE_Int, 1, HYPRE_MEMORY_DEVICE, HYPRE_MEMORY_HOST);

   HYPRE_ANNOTATE_FUNC_BEGIN;

   dim3 bDim = hypre_GetDefaultDeviceBlockDimension();

   HYPRE_Int  num_rows       = hypre_CSRMatrixNumRows(A);
   HYPRE_Int *d_upper_starts = hypre_TAlloc(HYPRE_Int, num_rows, HYPRE_MEMORY_DEVICE);
   if (num_rows)
   {
      /* Cache the start of each upper suffix in the sorted off-diagonal columns. */
      const auto row_begin = thrust::make_counting_iterator<HYPRE_Int>(0);
      HYPRE_THRUST_CALL(transform, row_begin, row_begin + num_rows, d_upper_starts,
                        [ = ] __device__ (HYPRE_Int row)
      {
         const HYPRE_Int *first = A_j + A_i[row] + 1;
         const HYPRE_Int *last  = A_j + A_i[row + 1];
         return (HYPRE_Int) (thrust::lower_bound(thrust::seq, first, last, row) - A_j);
      });
   }

   /* Factor the level sets in dependency order. */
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

      dim3 gDim = hypre_GetDefaultDeviceGridDimension(level_set_size, "thread", bDim);

      HYPRE_GPU_LAUNCH(hypreGPUKernel_CSRMatrixILU0LevelSetFactorize, gDim, bDim,
                       level_set_size, d_low_level_set_rows + level_offset,
                       A_i, A_j, A_data, d_upper_starts, d_error_row);
   }

   hypre_TMemcpy(&error_row, d_error_row, HYPRE_Int, 1, HYPRE_MEMORY_HOST, HYPRE_MEMORY_DEVICE);
   /* Wait for asynchronous kernels and copies before releasing pool allocations. */
   hypre_ForceSyncComputeStream();
   hypre_TFree(d_upper_starts, HYPRE_MEMORY_DEVICE);
   hypre_TFree(d_error_row, HYPRE_MEMORY_DEVICE);
   if (error_row < hypre_CSRMatrixNumRows(A))
   {
      char msg[128];
      hypre_sprintf(msg, "ILU type 60 zero/nonfinite pivot or result at factorization row %d",
                    error_row);
      hypre_error_w_msg(HYPRE_ERROR_GENERIC, msg);
   }
   hypre_SyncComputeStream();
   HYPRE_ANNOTATE_FUNC_END;

   return hypre_error_flag;
}

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSSolveRow
 *
 * Substitute one row in serial arithmetic order and update the RHS in place.
 *--------------------------------------------------------------------------*/

template <HYPRE_Int upper>
__device__ __forceinline__ void
hypre_ILUBJLSSolveRow(HYPRE_Int       row,
                      HYPRE_Int      *A_i,
                      HYPRE_Int      *A_j,
                      HYPRE_Complex  *A_data,
                      HYPRE_Complex  *f)
{
   const HYPRE_Int first = A_i[row];
   const HYPRE_Int end   = A_i[row + 1];
   HYPRE_Complex   value = f[row];

   if (upper)
   {
      for (HYPRE_Int p = end - 1; p > first; p--)
      {
         if (A_j[p] < row)
         {
            break;
         }
         value -= A_data[p] * f[A_j[p]];
      }
      f[row] = value / A_data[first];
   }
   else
   {
      for (HYPRE_Int p = first + 1; p < end; p++)
      {
         if (A_j[p] >= row)
         {
            break;
         }
         value -= A_data[p] * f[A_j[p]];
      }
      f[row] = value;
   }
}

/*--------------------------------------------------------------------------
 * hypreGPUKernel_CSRMatrixILU0LevelSetSolve
 *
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

/*--------------------------------------------------------------------------
 * hypreGPUKernel_CSRMatrixILU0LevelSetSolveSingleBlock
 *
 * Solve a batch of triangular levels and synchronize the block between levels.
 *--------------------------------------------------------------------------*/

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
      const HYPRE_Int size   = level_set_offsets[lvl + 1] - offset;
      if (row_index < size)
      {
         hypre_ILUBJLSSolveRow<upper>(level_set_rows[offset + row_index],
                                      A_i, A_j, A_data, f);
      }
      block_sync(item);
   }
}

/*--------------------------------------------------------------------------
 * hypre_CSRMatrixILU0LevelSetTraverse
 *
 * Enqueue a triangular solve on the supplied stream for execution or capture.
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_CSRMatrixILU0LevelSetTraverse(hypre_CSRMatrix  *A,
                                    HYPRE_Int         upper,
                                    HYPRE_Int         num_levels,
                                    HYPRE_Int        *offsets,
                                    HYPRE_Int        *d_offsets,
                                    HYPRE_Int        *rows,
                                    HYPRE_Complex    *f,
                                    HYPRE_Int         block_capacity,
                                    void             *stream_handle)
{
   /* Use a separate block size for single-level launches. */
   dim3 bDim(128);
   hypre_DeviceStream stream = static_cast<hypre_DeviceStream>(stream_handle);

   const auto solve_level = (upper) ? hypreGPUKernel_CSRMatrixILU0LevelSetSolve<1> :
                            hypreGPUKernel_CSRMatrixILU0LevelSetSolve<0>;
   const auto solve_batch = (upper) ? hypreGPUKernel_CSRMatrixILU0LevelSetSolveSingleBlock<1> :
                            hypreGPUKernel_CSRMatrixILU0LevelSetSolveSingleBlock<0>;

   for (HYPRE_Int level = 0; level < num_levels; level++)
   {
      HYPRE_Int size = offsets[level + 1] - offsets[level];
      if (!size)
      {
         continue;
      }

      HYPRE_Int width;
      HYPRE_Int end = level + 1;
      if (d_offsets)
      {
         end = hypre_ILUBJLSSingleBlockBatchEnd(offsets, level, num_levels,
                                                block_capacity, &width);
      }
      dim3 gDim = hypre_GetDefaultDeviceGridDimension(size, "thread", bDim);
      if (d_offsets && (end > level + 1 ||
                        (block_capacity == HYPRE_MAX_NTHREADS_BLOCK && size <= block_capacity)))
      {
         HYPRE_GPU_LAUNCH_ASYNC(solve_batch, dim3(1), dim3(width), 0, stream,
                                end - level, d_offsets + level, rows, hypre_CSRMatrixI(A),
                                hypre_CSRMatrixJ(A), hypre_CSRMatrixData(A), f);
         level = end - 1;
      }
      else
      {
         HYPRE_GPU_LAUNCH_ASYNC(solve_level, gDim, bDim, 0, stream,
                                size, rows + offsets[level], hypre_CSRMatrixI(A),
                                hypre_CSRMatrixJ(A), hypre_CSRMatrixData(A), f);
      }

      /* Check native launch status without synchronizing a capture in progress. */
#if defined(HYPRE_USING_CUDA)
      cudaError_t status = cudaGetLastError();
#else
      hipError_t status = hipGetLastError();
#endif
      if (hypre_ILUBJLSGraphError(status))
      {
         return hypre_error_flag;
      }
   }
   return hypre_error_flag;
}

/*--------------------------------------------------------------------------
 * hypre_CSRMatrixILU0LevelSetLSolve
 *
 * Solve the unit lower-triangular system on the compute stream.
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_CSRMatrixILU0LevelSetLSolve(hypre_CSRMatrix  *A,
                                  HYPRE_Int         num_levels,
                                  HYPRE_Int        *offsets,
                                  HYPRE_Int        *rows,
                                  HYPRE_Complex    *f)
{
   hypre_CSRMatrixILU0LevelSetTraverse(A, 0, num_levels, offsets, NULL, rows, f, 0,
                                       hypre_HandleComputeStream(hypre_handle()));

   return hypre_error_flag;
}

/*--------------------------------------------------------------------------
 * hypre_CSRMatrixILU0LevelSetUSolve
 *
 * Solve the upper-triangular system on the compute stream.
 *--------------------------------------------------------------------------*/

HYPRE_Int
hypre_CSRMatrixILU0LevelSetUSolve(hypre_CSRMatrix  *A,
                                  HYPRE_Int         num_levels,
                                  HYPRE_Int        *offsets,
                                  HYPRE_Int        *rows,
                                  HYPRE_Complex    *f)
{
   hypre_CSRMatrixILU0LevelSetTraverse(A, 1, num_levels, offsets, NULL, rows, f, 0,
                                       hypre_HandleComputeStream(hypre_handle()));

   return hypre_error_flag;
}

#endif /* defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP) */
