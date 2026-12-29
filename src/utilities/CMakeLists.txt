# Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

set(HDRS
  HYPRE_error_f.h
  HYPRE_utilities.h
  _hypre_utilities.h
  _hypre_utilities.hpp
  _hypre_fortran.h
  _hypre_fortran_matrix.h
)

if(HYPRE_ENABLE_SYCL)
  list(APPEND HDRS _hypre_onedpl.hpp)
endif()

# Add MUP headers
if(HYPRE_ENABLE_MIXED_PRECISION)
  list(APPEND HDRS
    HYPRE_utilities_mup.h
    _hypre_mup_def.h
    _hypre_utilities_mup.h
    _hypre_utilities_mup.hpp
    _hypre_utilities_mup_def.h
    _hypre_utilities_mup_undef.h
  )
endif()

# Regular sources
set(REGULAR_SRCS
  base_solver.c
  F90_HYPRE_error.c
  F90_HYPRE_general.c
  HYPRE_handle.c
  HYPRE_version.c
  amg_linklist.c
  binsearch.c
  exchange_data.c
  fortran_matrix.c
  ap.c
  log.c
  complex.c
  device_markers.c
  device_utils.c
  error.c
  int_array.c
  hopscotch_hash.c
  matrix_stats.c
  magma.c
  memory_tracker.c
  merge_sort.c
  mmio.c
  prefix_sum.c
  printf.c
  qsort.c
  unique.c
  utilities.c
  mpistubs.c
  qsplit.c
  random.c
  state.c
  threading.c
  timer.c
  timing.c
  general.c
  handle.c
  int_array_device.c
  memory.c
  omp_device.c
  stl_ops.c
  caliper_instrumentation.c
)

# Mixed precision sources
set(MUP_SRCS
  multiprecision.c
  mup_fixed.c
  mup_functions.c
  mup_pre.c
  # Also provide unsuffixed variadic functions for the configured default.
  printf.c
  utilities_mp.c
)

if(HYPRE_USING_GPU)
  list(APPEND MUP_SRCS
    mup_fixed_gpu.c
    mup_functions_gpu.c
    mup_pre_gpu.c
    utilities_mp_device.c
  )
endif()

set(COMMON_SRCS)

if (HYPRE_ENABLE_UMPIRE)
  list(APPEND COMMON_SRCS umpire.c)
endif()

if (HYPRE_ENABLE_MIXED_PRECISION)
  setup_mixed_precision_compilation("utilities" SRCS "${REGULAR_SRCS}")
  target_sources(${PROJECT_NAME} PRIVATE ${MUP_SRCS} ${COMMON_SRCS} ${HDRS})
else()
  list(APPEND REGULAR_SRCS multiprecision.c)
  target_sources(${PROJECT_NAME} PRIVATE ${REGULAR_SRCS} ${COMMON_SRCS} ${HDRS})
endif()

if (HYPRE_USING_GPU)
  set(GPU_SRCS
    device_markers.c
    device_utils.c
    general.c
    handle.c
    int_array_device.c
    memory.c
    memory_tracker.c
    omp_device.c
    stl_ops.c
    HYPRE_handle.c
    mup_fixed_gpu.c
    mup_functions_gpu.c
    mup_pre_gpu.c
    utilities_mp_device.c
  )
  if (HYPRE_ENABLE_UMPIRE)
    list(APPEND GPU_SRCS umpire.c)
  endif()
  mark_hypre_gpu_sources(${GPU_SRCS})
  convert_filenames_to_full_paths(GPU_SRCS)
  set(HYPRE_GPU_SOURCES ${HYPRE_GPU_SOURCES} ${GPU_SRCS} PARENT_SCOPE)
endif ()

convert_filenames_to_full_paths(HDRS)
set(HYPRE_HEADERS ${HYPRE_HEADERS} ${HDRS} PARENT_SCOPE)
