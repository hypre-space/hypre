/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include "_hypre_utilities.h"

/* This file is compiled once per precision in mixed-precision builds. The
 * OpenMP thread functions below have no precision suffix, so they are defined
 * in the double-precision pass only, as the mixed-precision globals are. */
#if defined(HYPRE_USING_OPENMP) && (!defined(hypre_MP_BUILD) || defined(hypre_DEFINE_GLOBAL_MP))

HYPRE_Int
hypre_NumThreads( void )
{
   HYPRE_Int num_threads;

   num_threads = omp_get_max_threads();

   return num_threads;
}

/* This next function must be called from within a parallel region! */

HYPRE_Int
hypre_NumActiveThreads( void )
{
   HYPRE_Int num_threads;

   num_threads = omp_get_num_threads();

   return num_threads;
}

/* This next function must be called from within a parallel region! */

HYPRE_Int
hypre_GetThreadNum( void )
{
   HYPRE_Int my_thread_num;

   my_thread_num = omp_get_thread_num();

   return my_thread_num;
}

void
hypre_SetNumThreads( HYPRE_Int nt )
{
   omp_set_num_threads(nt);
}

#endif

/* This next function must be called from within a parallel region! */

void
hypre_GetSimpleThreadPartition( HYPRE_Int *begin, HYPRE_Int *end, HYPRE_Int n )
{
   HYPRE_Int num_threads = hypre_NumActiveThreads();
   HYPRE_Int my_thread_num = hypre_GetThreadNum();

   HYPRE_Int n_per_thread = (n + num_threads - 1) / num_threads;

   *begin = hypre_min(n_per_thread * my_thread_num, n);
   *end = hypre_min(*begin + n_per_thread, n);
}

/*--------------------------------------------------------------------------
 * HYPRE_SetNumThreads
 *
 * Sets the number of threads to use. Must be called from outside of a
 * parallel region.
 *--------------------------------------------------------------------------*/

HYPRE_Int
HYPRE_SetNumThreads( HYPRE_Int num_threads )
{
#ifdef HYPRE_USING_OPENMP
   HYPRE_Int num_available_threads = hypre_min(omp_get_num_procs(), omp_get_thread_limit());

   if (num_threads < 1 || num_threads > num_available_threads)
   {
      hypre_error_in_arg(1);
   }
   else
   {
      hypre_SetNumThreads(num_threads);
   }
#else
   HYPRE_UNUSED_VAR(num_threads);
#endif

   return hypre_error_flag;
}
