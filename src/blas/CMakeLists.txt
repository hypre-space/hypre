# Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

set(HDRS
  _hypre_blas.h
  f2c.h
  hypre_blas.h
)

# Regular sources
set(REGULAR_SRCS
  dasum.c
  daxpy.c
  dcopy.c
  ddot.c
  dgemm.c
  dgemv.c
  dger.c
  dnrm2.c
  drot.c
  dscal.c
  dswap.c
  dsymm.c
  dsymv.c
  dsyr2.c
  dsyr2k.c
  dsyrk.c
  dtrmm.c
  dtrmv.c
  dtrsm.c
  dtrsv.c
  f2c.c
  idamax.c
  lsame.c
  xerbla.c
)

set(MUP_SRCS
  mup_fixed.c
  mup_functions.c
  mup_pre.c
)

if (NOT HYPRE_USING_HYPRE_BLAS)
  # When BLAS is external, LAPACK builds its own f2c support.
  list(REMOVE_ITEM REGULAR_SRCS f2c.c)
  setup_mixed_precision_compilation(blas SRCS ${REGULAR_SRCS}
    PRECISIONS ${HYPRE_BLAS_FALLBACK_PRECISIONS})
elseif (HYPRE_ENABLE_MIXED_PRECISION)
  setup_mixed_precision_compilation("blas" SRCS "${REGULAR_SRCS}")
  target_sources(${PROJECT_NAME} PRIVATE ${MUP_SRCS} ${HDRS})
else()
  target_sources(${PROJECT_NAME} PRIVATE ${REGULAR_SRCS} ${HDRS})
endif()

convert_filenames_to_full_paths(HDRS)
set(HYPRE_HEADERS ${HYPRE_HEADERS} ${HDRS} PARENT_SCOPE)
