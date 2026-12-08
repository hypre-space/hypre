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

#endif /* defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP) */

#endif /* hypre_ILU_DEVICE_HEADER */
