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
template <typename T>
struct hypre_ILUBJLSGraphCache_struct
{
   hypre_DeviceGraphData  handler;
   hypre_DeviceStream     stream;
   const HYPRE_Int       *ia_d;
   const HYPRE_Int       *ja_d;
   const T               *values_d;
   const HYPRE_Int       *rows_d;
   const HYPRE_Int       *offsets;
   const HYPRE_Int       *offsets_d;
   const T               *rhs_d;
   HYPRE_Int              num_levels;
};

typedef hypre_ILUBJLSGraphCache_struct<HYPRE_Complex> hypre_ILUBJLSGraphCache;

#define hypre_ILUBJLSGraphCacheHandler(cache)       ((cache) -> handler)
#define hypre_ILUBJLSGraphCacheStream(cache)        ((cache) -> stream)
#define hypre_ILUBJLSGraphCacheI(cache)             ((cache) -> ia_d)
#define hypre_ILUBJLSGraphCacheJ(cache)             ((cache) -> ja_d)
#define hypre_ILUBJLSGraphCacheData(cache)          ((cache) -> values_d)
#define hypre_ILUBJLSGraphCacheRows(cache)          ((cache) -> rows_d)
#define hypre_ILUBJLSGraphCacheOffsets(cache)       ((cache) -> offsets)
#define hypre_ILUBJLSGraphCacheOffsetsD(cache)      ((cache) -> offsets_d)
#define hypre_ILUBJLSGraphCacheRhs(cache)           ((cache) -> rhs_d)
#define hypre_ILUBJLSGraphCacheNumLevels(cache)     ((cache) -> num_levels)

#endif /* defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP) */

#endif /* hypre_ILU_DEVICE_HEADER */
