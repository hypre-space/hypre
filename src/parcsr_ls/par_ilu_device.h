/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#ifndef hypre_ILU_DEVICE_HEADER
#define hypre_ILU_DEVICE_HEADER

#include "_hypre_utilities.hpp"

#if defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP)

/* ILU retires these cached graphs before replacing schedules or factors. */
struct hypre_ILUBJLSGraphCache
{
   hypre_DeviceGraphData  handler;
   hypre_DeviceStream     stream;
   const void            *ia;
   const void            *ja;
   const void            *values;
   const void            *rows;
   const void            *offsets;
   const void            *device_offsets;
   const void            *rhs;
   HYPRE_Int              num_levels;
};

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSDeviceSynchronize
 *
 * Wait for device work to finish before retiring graphs or factor data.
 *--------------------------------------------------------------------------*/

#if defined(HYPRE_USING_CUDA)
static inline cudaError_t
#else
static inline hipError_t
#endif
hypre_ILUBJLSDeviceSynchronize(void)
{
#if defined(HYPRE_USING_CUDA)
   return cudaDeviceSynchronize();
#else
   return hipDeviceSynchronize();
#endif
}

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSGraphError
 *
 * Report native launch and graph errors through hypre, including in release builds.
 *--------------------------------------------------------------------------*/

static inline HYPRE_Int
#if defined(HYPRE_USING_CUDA)
hypre_ILUBJLSGraphError(cudaError_t status)
#else
hypre_ILUBJLSGraphError(hipError_t status)
#endif
{
#if defined(HYPRE_USING_CUDA)
   if (status == cudaSuccess)
   {
      return 0;
   }
   hypre_error_w_msg(HYPRE_ERROR_GENERIC, cudaGetErrorString(status));
#else
   if (status == hipSuccess)
   {
      return 0;
   }
   hypre_error_w_msg(HYPRE_ERROR_GENERIC, hipGetErrorString(status));
#endif
   return 1;
}

/*--------------------------------------------------------------------------
 * hypre_ILUBJLSCacheReset
 *
 * Retire graph handles after the caller waits for outstanding launches.
 * Clear each handle after destruction so cleanup can be retried.
 *--------------------------------------------------------------------------*/

static inline HYPRE_Int
hypre_ILUBJLSCacheReset(hypre_ILUBJLSGraphCache *cache)
{
   hypre_DeviceGraphData &handler = cache->handler;

   handler.is_ready = 0;
   if (handler.graph_exec)
   {
      if (hypre_ILUBJLSGraphError(hypre_DeviceGraphExecDestroy(handler.graph_exec)))
      {
         return 1;
      }
      handler.graph_exec = NULL;
   }
   if (handler.graph)
   {
      if (hypre_ILUBJLSGraphError(hypre_DeviceGraphDestroy(handler.graph)))
      {
         return 1;
      }
      handler.graph = NULL;
   }
   return 0;
}

#endif /* defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP) */

#endif /* hypre_ILU_DEVICE_HEADER */
