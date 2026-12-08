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

#if defined(HYPRE_MIXED_PRECISION)
#define hypre_ILUBJLSGraphCache HYPRE_FIXEDPRECISION_FUNC(hypre_ILUBJLSGraphCache)
#endif

/* ILU retires these cached graphs before replacing schedules or factors. */
struct hypre_ILUBJLSGraphCache
{
   hypre_DeviceGraphData  handler;
   hypre_DeviceStream     stream;
   const HYPRE_Int       *ia;
   const HYPRE_Int       *ja;
   const HYPRE_Complex   *values;
   const HYPRE_Int       *rows;
   const HYPRE_Int       *offsets;
   const HYPRE_Int       *device_offsets;
   const HYPRE_Complex   *rhs;
   HYPRE_Int              num_levels;
};

#define hypre_ILUBJLSGraphCacheHandler(cache)       ((cache) -> handler)
#define hypre_ILUBJLSGraphCacheStream(cache)        ((cache) -> stream)
#define hypre_ILUBJLSGraphCacheI(cache)             ((cache) -> ia)
#define hypre_ILUBJLSGraphCacheJ(cache)             ((cache) -> ja)
#define hypre_ILUBJLSGraphCacheData(cache)          ((cache) -> values)
#define hypre_ILUBJLSGraphCacheRows(cache)          ((cache) -> rows)
#define hypre_ILUBJLSGraphCacheOffsets(cache)       ((cache) -> offsets)
#define hypre_ILUBJLSGraphCacheDeviceOffsets(cache) ((cache) -> device_offsets)
#define hypre_ILUBJLSGraphCacheRhs(cache)           ((cache) -> rhs)
#define hypre_ILUBJLSGraphCacheNumLevels(cache)     ((cache) -> num_levels)

#endif /* defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP) */

#endif /* hypre_ILU_DEVICE_HEADER */
