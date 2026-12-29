/******************************************************************************
 * Copyright 1998-2019 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

/******************************************************************************
 *
 * Header file for multiprecision utilities
 *
 * NOTE: This header is needed in both user and internal header contexts, even
 * though most of the definitions are not intended for users.  Because of this,
 * a mix of capital and lower-case hypre prefixes are used.
 *****************************************************************************/

#ifndef MULTIPRECISION_UTILITIES_HEADER
#define MULTIPRECISION_UTILITIES_HEADER

#define hypre_CONCAT2_(a, b) a ## _ ## b
#define hypre_CONCAT_(a, b) hypre_CONCAT2_(a, b)

/* multiprecision build types - RDF: These don't buy us much since they are only
 * used below.  We should consider removing them for simplicity.  That will also
 * eliminate the need for the CONCAT functions above. */
#define hypre_FLT_SUFFIX flt
#define hypre_DBL_SUFFIX dbl
#define hypre_LDBL_SUFFIX long_dbl

/*--------------------------------------------------------------------------
 * For mixed-precision build only
 *---------------------------------------------------------------------------*/

#if defined(HYPRE_MIXED_PRECISION)

/* Set build options */
#if defined(MP_BUILD_SINGLE)

#define hypre_MP_BUILD 1
#define HYPRE_MULTIPRECISION_FUNC(a) hypre_CONCAT_(a, hypre_FLT_SUFFIX)
#define HYPRE_FIXEDPRECISION_FUNC(a) hypre_CONCAT_(a, hypre_FLT_SUFFIX)
#undef  HYPRE_LONG_DOUBLE
#ifndef HYPRE_SINGLE
#define HYPRE_SINGLE 1
#endif

#elif defined(MP_BUILD_DOUBLE)

#define hypre_MP_BUILD 1
#define HYPRE_MULTIPRECISION_FUNC(a) hypre_CONCAT_(a, hypre_DBL_SUFFIX)
#define HYPRE_FIXEDPRECISION_FUNC(a) hypre_CONCAT_(a, hypre_DBL_SUFFIX)
#undef  HYPRE_SINGLE
#undef  HYPRE_LONG_DOUBLE
#define hypre_DEFINE_GLOBAL_MP 1  /* Define globals only once during this build */

#elif defined(MP_BUILD_LONGDOUBLE)

#define hypre_MP_BUILD 1
#define HYPRE_MULTIPRECISION_FUNC(a) hypre_CONCAT_(a, hypre_LDBL_SUFFIX)
#define HYPRE_FIXEDPRECISION_FUNC(a) hypre_CONCAT_(a, hypre_LDBL_SUFFIX)
#undef  HYPRE_SINGLE
#if defined (HYPRE_USING_GPU)
#undef  HYPRE_LONG_DOUBLE
#else
#ifndef HYPRE_LONG_DOUBLE
#define HYPRE_LONG_DOUBLE 1
#endif
#endif

#else

#define HYPRE_MULTIPRECISION_FUNC(a) hypre_CONCAT_(a, ignore)  /* Avoid prototype conflicts */
#define HYPRE_FIXEDPRECISION_FUNC(a) a

#endif

/* Variadic calls cannot use the generated forwarding wrappers. Each variant
 * must format and scan its own HYPRE_Real, independent of the default. All
 * functions in printf.c are renamed to avoid duplicate symbols. */
#if defined(hypre_MP_BUILD)
#define hypre_printf      HYPRE_FIXEDPRECISION_FUNC(hypre_printf)
#define hypre_fprintf     HYPRE_FIXEDPRECISION_FUNC(hypre_fprintf)
#define hypre_sprintf     HYPRE_FIXEDPRECISION_FUNC(hypre_sprintf)
#define hypre_snprintf    HYPRE_FIXEDPRECISION_FUNC(hypre_snprintf)
#define hypre_scanf       HYPRE_FIXEDPRECISION_FUNC(hypre_scanf)
#define hypre_fscanf      HYPRE_FIXEDPRECISION_FUNC(hypre_fscanf)
#define hypre_sscanf      HYPRE_FIXEDPRECISION_FUNC(hypre_sscanf)
#define hypre_ParPrintf   HYPRE_FIXEDPRECISION_FUNC(hypre_ParPrintf)
#define hypre_ndigits     HYPRE_FIXEDPRECISION_FUNC(hypre_ndigits)
#define hypre_ndigits_ull HYPRE_FIXEDPRECISION_FUNC(hypre_ndigits_ull)
#define new_format        HYPRE_FIXEDPRECISION_FUNC(new_format)
#define free_format       HYPRE_FIXEDPRECISION_FUNC(free_format)
#endif

#endif

#if 0
/* Helper macros to generate multiprecision function declarations */
#define DECLARE_MP_FUNC(rtype,func,fargs...)\
	rtype CONCAT_(func,FLT_SUFFIX) (fargs);\
	rtype CONCAT_(func,DBL_SUFFIX) (fargs);\
	rtype CONCAT_(func,LDBL_SUFFIX) (fargs);

#define DECLARE_DP_FUNC(rtype,func,fargs...)\
	rtype CONCAT_(func,DBL_SUFFIX) (fargs);

#define HYPRE_DP_FUNC(a) CONCAT_(a, DBL_SUFFIX)

#define DECLARE_SP_FUNC(rtype,func,fargs...)\
	rtype CONCAT_(func,FLT_SUFFIX) (fargs);

#define HYPRE_SP_FUNC(a) CONCAT_(a, FLT_SUFFIX)

/* code for scalar or void return type */
#define MP_METHOD_FUNC(precision,func,args...)\
	switch(precision) {\
	   case HYPRE_REAL_SINGLE: \
	      return CONCAT_(func,FLT_SUFFIX) (args);\
	   case HYPRE_REAL_DOUBLE: \
	      return CONCAT_(func,DBL_SUFFIX) (args);\
	   case HYPRE_REAL_LONGDOUBLE: \
	      return CONCAT_(func,LDBL_SUFFIX) (args);\
	   default:\
	      hypre_printf("Unknown solver precision" );\
	      exit(0);\
        }

/* code for pointer return type */
#define MP_METHOD_FUNCPTR(rval,precision,func,args...)\
	switch(precision) {\
	   case HYPRE_REAL_SINGLE: \
	      rval = CONCAT_(func,FLT_SUFFIX) (args);\
	   case HYPRE_REAL_DOUBLE: \
	      rval = CONCAT_(func,DBL_SUFFIX) (args);\
	   case HYPRE_REAL_LONGDOUBLE: \
	      rval = CONCAT_(func,LDBL_SUFFIX) (args);\
	   default:\
	      hypre_printf("Unknown solver precision" );\
	      exit(0);\
        }

/* code for pointer return type */
#define MP_METHOD_FUNCPTR_NP(rval,func,args...)\
	switch(precision) {\
	   case HYPRE_REAL_SINGLE: \
	      rval = CONCAT_(func,FLT_SUFFIX) (args);\
	   case HYPRE_REAL_DOUBLE: \
	      rval = CONCAT_(func,DBL_SUFFIX) (args);\
	   case HYPRE_REAL_LONGDOUBLE: \
	      rval = CONCAT_(func,LDBL_SUFFIX) (args);\
	   default:\
	      hypre_printf("Unknown solver precision" );\
	      exit(0);\
        }
#endif

#endif
