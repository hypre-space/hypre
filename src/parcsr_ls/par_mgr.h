/******************************************************************************
 * Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
 * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 ******************************************************************************/

#ifndef hypre_ParMGR_DATA_HEADER
#define hypre_ParMGR_DATA_HEADER

/*--------------------------------------------------------------------------
 * hypre_MGRPCDData
 *
 * Internal data for MGR's PCD (pressure convection-diffusion) coarse grid
 * correction. It is created by hypre_MGRCreate and destroyed with the parent
 * MGR solver, and stays inert until the user supplies the pressure operators
 * via HYPRE_MGRPCDSetOperators, which installs it as the coarse solver. Setting
 * another coarse solver afterwards replaces it.
 *
 * Approximates the action of the inverse of MGR's coarse grid matrix
 * (a Schur complement approximation for incompressible Navier-Stokes
 * systems reduced onto the pressure unknowns) by
 *
 *    S^{-1} ~ schur_sign * Mp^{-1} Fp Ap^{-1}     (apply_order = 0, default)
 *    S^{-1} ~ schur_sign * Ap^{-1} Fp Mp^{-1}     (apply_order = 1)
 *
 * The default sign is -1 for the negative Schur complement of [F B^T; B 0].
 *
 * where Ap, Fp, and Mp are the pressure Laplacian, convection-diffusion,
 * and mass matrices supplied by the user on the same parallel partitioning
 * as MGR's coarsest grid.
 *
 * The Ap^{-1} and Mp^{-1} actions are pluggable: users may inject arbitrary
 * (caller-owned) solver objects via HYPRE_MGRPCDSetApSolver and
 * HYPRE_MGRPCDSetMpSolver. Injected solvers are set up on the
 * corresponding operator at every MGR setup, unless their base hypre_Solver
 * setup-reuse flag is raised (hypre_SolverSetSetupReuse), as for other MGR
 * solvers. Defaults when not injected: BoomerAMG for Ap (owned) and a
 * (lumped) mass diagonal scaling for Mp.
 *--------------------------------------------------------------------------*/

typedef struct
{
   /* Base solver info (must be first member): MGR treats coarse grid solvers
    * as hypre_Solver* to query/reset setup state. */
   hypre_Solver         base;

   /* User-provided operators (not owned) */
   hypre_ParCSRMatrix  *Fp;              /* pressure convection-diffusion */
   hypre_ParCSRMatrix  *Ap;              /* pressure Laplacian */
   hypre_ParCSRMatrix  *Mp;              /* pressure mass matrix */

   /* Options */
   HYPRE_Int            apply_order;     /* see above */
   HYPRE_Int            mass_inv_type;   /* internal Mp^{-1} when no solver is
                                            injected. 0: lumped; 1: diag(Mp) */
   HYPRE_Int            schur_sign;      /* -1 (default) or +1 */

   /* Ap solver: injected (not owned) or internal default BoomerAMG (owned) */
   HYPRE_Solver         ap_solver;
   HYPRE_Int            ap_solver_owned;
   HYPRE_Int          (*ap_solve)(void*, void*, void*, void*);
   HYPRE_Int          (*ap_setup)(void*, void*, void*, void*);

   /* Mp solver: injected (not owned); when absent, the (lumped) mass
    * diagonal scaling below is used */
   HYPRE_Solver         mp_solver;
   HYPRE_Int          (*mp_solve)(void*, void*, void*, void*);
   HYPRE_Int          (*mp_setup)(void*, void*, void*, void*);

   /* Internal data (owned) */
   hypre_ParVector     *mass_diag;       /* (lumped) mass diagonal */
   hypre_ParVector     *r_work;
   hypre_ParVector     *z_work;
   hypre_ParVector     *w_work;
} hypre_MGRPCDData;

/*--------------------------------------------------------------------------
 * hypre_ParMGRData
 *--------------------------------------------------------------------------*/

typedef struct
{
   /* Base solver data structure (must be first) */
   hypre_Solver         base;

   /* block data */
   HYPRE_Int             block_size;
   HYPRE_Int            *block_num_coarse_indexes;
   HYPRE_Int            *point_marker_array;
   HYPRE_Int           **block_cf_marker;

   /* initial setup data (user provided) */
   HYPRE_Int             num_coarse_levels;
   HYPRE_Int            *num_coarse_per_level;
   HYPRE_Int           **level_coarse_indexes;

   /* general data */
   HYPRE_Int             max_num_coarse_levels;
   hypre_ParCSRMatrix  **A_array;
   hypre_ParCSRMatrix  **B_array;    /* block diagonal inverse matrices */
   hypre_ParCSRMatrix  **B_FF_array; /* block-FF diagonal inverse matrices */
   hypre_ParCSRMatrix  **A_ff_array;
#if defined(HYPRE_USING_GPU)
   hypre_ParCSRMatrix  **P_FF_array;
#endif
   hypre_ParCSRMatrix  **P_array;
   hypre_ParCSRMatrix  **R_array;
   hypre_ParCSRMatrix  **RT_array;
   hypre_ParCSRMatrix   *RAP;
   hypre_ParCSRMatrix  **user_Ac_array; /* User-provided Schur complement */
   hypre_IntArray      **CF_marker_array;
   HYPRE_Int           **coarse_indices_lvls;
   hypre_ParVector     **F_array;
   hypre_ParVector     **U_array;
   hypre_ParVector      *residual;
   HYPRE_Real           *rel_res_norms;

   hypre_ParVector     **F_fine_array;
   hypre_ParVector     **U_fine_array;
   HYPRE_Solver         *aff_solver;
   HYPRE_Int            *aff_solver_owner;
   HYPRE_Int            *aff_solver_type;
   HYPRE_Int           (*fine_grid_solver_setup)(void*, void*, void*, void*);
   HYPRE_Int           (*fine_grid_solver_solve)(void*, void*, void*, void*);

   HYPRE_Real            max_row_sum;
   HYPRE_Int             num_interp_sweeps;
   HYPRE_Int             num_restrict_sweeps;
   HYPRE_Int            *interp_type;
   HYPRE_Int            *user_interp_type;
   HYPRE_Int            *restrict_type;
   HYPRE_Int            *user_restrict_type;
   HYPRE_Real            strong_threshold;
   HYPRE_Real            trunc_factor;
   HYPRE_Real            S_commpkg_switch;
   HYPRE_Int            *P_max_elmts;
   HYPRE_Int             num_iterations;

   hypre_Vector        **l1_norms;
   HYPRE_Real            final_rel_residual_norm;
   HYPRE_Real            tol;
   HYPRE_Real            relax_weight;
   HYPRE_Int             relax_type;
   HYPRE_Int             logging;
   HYPRE_Int             print_level;
   HYPRE_Int             frelax_print_level;
   HYPRE_Int             cg_print_level;
   HYPRE_Int             max_iter;
   HYPRE_Int             relax_order;
   HYPRE_Int            *num_relax_sweeps;
   char                 *data_path;

   HYPRE_Solver          coarse_grid_solver;
   HYPRE_Int             coarse_grid_solver_owner;
   HYPRE_Int           (*coarse_grid_solver_setup)(void*, void*, void*, void*);
   HYPRE_Int           (*coarse_grid_solver_solve)(void*, void*, void*, void*);

   HYPRE_Int             use_default_cgrid_solver;
   HYPRE_Real            omega;

   /* temp vectors for solve phase */
   hypre_ParVector      *Vtemp;
   hypre_ParVector      *Ztemp;
   hypre_ParVector      *Utemp;
   hypre_ParVector      *Ftemp;

   HYPRE_Real          **level_diaginv;
   HYPRE_Real          **frelax_diaginv;
   HYPRE_Int             n_block;
   HYPRE_Int             left_size;
   HYPRE_Int            *blk_size;
   HYPRE_Int            *level_smooth_iters;
   HYPRE_Int            *level_smooth_type;
   HYPRE_Solver         *level_smoother;
   HYPRE_Int            *level_smoother_owner;
   HYPRE_Int            *level_smoother_type;
   HYPRE_Int             global_smooth_cycle;  /* 0=none, 1=pre, 2=post, 3=both (G-relax) */
   HYPRE_Int             frelax_smooth_cycle;  /* 0=none, 1=pre, 2=post, 3=both (F-relax) */
   HYPRE_Int             cycle_type;           /* 1=V-cycle (default), 2=W-cycle */

   /*
    Number of points that remain part of the coarse grid throughout the hierarchy.
    For example, number of well equations
    */
   HYPRE_Int             reserved_coarse_size;
   HYPRE_BigInt         *reserved_coarse_indexes;
   HYPRE_Int            *reserved_Cpoint_local_indexes;

   HYPRE_Int             set_non_Cpoints_to_F;
   HYPRE_BigInt         *idx_array;

   /* F-relaxation type */
   HYPRE_Int            *Frelax_method;
   HYPRE_Int            *Frelax_type;
   HYPRE_Int            *user_Frelax_type;
   HYPRE_Int            *Frelax_num_functions;

   /* Non-Galerkin coarse grid */
   HYPRE_Int            *coarse_grid_method;
   HYPRE_Int            *nonglk_max_elmts;

   /* V-cycle F relaxation method */
   hypre_ParAMGData    **FrelaxVcycleData;
   hypre_ParVector      *VcycleRelaxVtemp;
   hypre_ParVector      *VcycleRelaxZtemp;

   HYPRE_Int             max_local_lvls;

   HYPRE_Int             print_coarse_system;
   HYPRE_Real            truncate_coarse_grid_threshold;

   /* how to set C points */
   HYPRE_Int             set_c_points_method;

   /* reduce reserved C-points before coarse grid solve? */
   /* this might be necessary for some applications, e.g. phase transitions */
   HYPRE_Int             lvl_to_keep_cpoints;

   /* block size for block Jacobi interpolation and relaxation */
   HYPRE_Int             block_jacobi_bsize;

   HYPRE_Real            cg_convergence_factor;

   /* Data for Gaussian elimination F-relaxation */
   hypre_ParAMGData    **GSElimData;

   /* PCD (pressure convection-diffusion) coarse grid correction data;
    * created by hypre_MGRCreate and configured via HYPRE_MGRPCDSet*. Never NULL;
    * owned by MGR and destroyed with it. */
   hypre_MGRPCDData     *pcd_data;
} hypre_ParMGRData;

/* Whether the installed coarse solver is BoomerAMG. MGR's own setup callback is
 * checked, so that the user's solver object is never dereferenced. Both the
 * internal and the public setup routines are recognized. */
static inline HYPRE_Int
hypre_MGRCoarseGridSolverIsAMG(const hypre_ParMGRData *mgr_data)
{
   HYPRE_PtrToSolverFcn setup = (HYPRE_PtrToSolverFcn) mgr_data->coarse_grid_solver_setup;

   return mgr_data->coarse_grid_solver &&
          (setup == (HYPRE_PtrToSolverFcn) hypre_BoomerAMGSetup ||
           setup == (HYPRE_PtrToSolverFcn) HYPRE_BoomerAMGSetup);
}

/*--------------------------------------------------------------------------
 * hypre_MGRRelaxData
 *--------------------------------------------------------------------------*/

/* F-relaxation struct for future refactoring of F-relaxation in MGR */
typedef struct
{
   HYPRE_Int             relax_type;
   HYPRE_Int             relax_nsweeps;

   hypre_ParCSRMatrix   *A;
   hypre_ParVector      *b;

   /* for hypre's smoother options */
   HYPRE_Int            *CF_marker;

   /* for block Jacobi/GS option */
   HYPRE_Complex        *diaginv;

   /* for ILU option */
   HYPRE_Solver          frelax_solver;
} hypre_MGRRelaxData;

#define FMRK  -1
#define CMRK  1
#define UMRK  0
#define S_CMRK  2

#define FPT(i, bsize) (((i) % (bsize)) == FMRK)
#define CPT(i, bsize) (((i) % (bsize)) == CMRK)

/*--------------------------------------------------------------------------
 * MGR cleanup and solver ownership/type codes
 *--------------------------------------------------------------------------*/

#define HYPRE_MGR_CLEANUP_REBUILD       0
#define HYPRE_MGR_CLEANUP_DESTROY       1

#define HYPRE_MGR_SOLVER_OWNER_NONE     0
#define HYPRE_MGR_SOLVER_OWNER_USER     1
#define HYPRE_MGR_SOLVER_OWNER_INTERNAL 2

#define HYPRE_MGR_SOLVER_TYPE_NONE      0
#define HYPRE_MGR_SOLVER_TYPE_USER     -1
#define HYPRE_MGR_SOLVER_TYPE_BOOMERAMG 2
#define HYPRE_MGR_SOLVER_TYPE_EUCLID    8
#define HYPRE_MGR_SOLVER_TYPE_DIRECT    29
#define HYPRE_MGR_SOLVER_TYPE_ILU       32

/*--------------------------------------------------------------------------
 * MGR print level codes
 *--------------------------------------------------------------------------*/

#define HYPRE_MGR_PRINT_INFO_SETUP  0x01       /*   1 (1st bit) */
#define HYPRE_MGR_PRINT_INFO_SOLVE  0x02       /*   2 (2nd bit) */
#define HYPRE_MGR_PRINT_INFO_PARAMS 0x04       /*   4 (3rd bit) */
#define HYPRE_MGR_PRINT_MODE_ASCII  0x08       /*   8 (4th bit) */
#define HYPRE_MGR_PRINT_FINE_MATRIX 0x10       /*  16 (5th bit) */
#define HYPRE_MGR_PRINT_FINE_RHS    0x20       /*  32 (6th bit) */
#define HYPRE_MGR_PRINT_CRSE_MATRIX 0x40       /*  64 (7th bit) */
#define HYPRE_MGR_PRINT_LVLS_MATRIX 0x80       /* 128 (8th bit) */
/* ... */
/* Reserved codes */
#define HYPRE_MGR_PRINT_RESERVED_C  0x10000000 /*  268435456 (29th bit) */
#define HYPRE_MGR_PRINT_RESERVED_B  0x20000000 /*  536870912 (30th bit) */
#define HYPRE_MGR_PRINT_RESERVED_A  0x40000000 /* 1073741824 (31th bit) */

/*--------------------------------------------------------------------------
 * Acessor macros
 *--------------------------------------------------------------------------*/

/* TODO (VPM): add remaining acessor macros */
#define hypre_ParMGRDataBlockSize(data)             ((data) -> block_size)     /* TODO (VPM): block_dim? 3x3=9 is the block_size */
#define hypre_ParMGRDataBlockNumCoarseIndexes(data) ((data) -> block_num_coarse_indexes)
#define hypre_ParMGRDataBlockCFMarker(data)         ((data) -> block_cf_marker)
#define hypre_ParMGRDataPointMarker(data)           ((data) -> point_marker_array)

#define hypre_ParMGRDataNumCoarseLevels(data)       ((data) -> num_coarse_levels)     /* TODO (VPM): change to num_levels ? */
#define hypre_ParMGRDataMaxCoarseLevels(data)       ((data) -> max_num_coarse_levels) /* TODO (VPM): change to max_levels ? */

#define hypre_ParMGRDataAArray(data)                ((data) -> A_array)
#define hypre_ParMGRDataA(data, i)                  ((data) -> A_array[i])
#define hypre_ParMGRDataBArray(data)                ((data) -> B_array)
#define hypre_ParMGRDataB(data, i)                  ((data) -> B_array[i])
#define hypre_ParMGRDataPArray(data)                ((data) -> P_array)
#define hypre_ParMGRDataP(data, i)                  ((data) -> P_array[i])
#define hypre_ParMGRDataRArray(data)                ((data) -> R_array)
#define hypre_ParMGRDataR(data, i)                  ((data) -> R_array[i])
#define hypre_ParMGRDataRTArray(data)               ((data) -> RT_array)
#define hypre_ParMGRDataRT(data, i)                 ((data) -> RT_array[i])
#define hypre_ParMGRDataBFFArray(data)              ((data) -> B_FF_array)
#define hypre_ParMGRDataBFF(data, i)                ((data) -> B_FF_array[i])
#define hypre_ParMGRDataRAP(data)                   ((data) -> RAP)

#define hypre_ParMGRDataInterpType(data)            ((data) -> interp_type)
#define hypre_ParMGRDataInterpTypeI(data, i)        ((data) -> interp_type[i])
#define hypre_ParMGRDataUserInterpType(data)        ((data) -> user_interp_type)
#define hypre_ParMGRDataRestrictType(data)          ((data) -> restrict_type)
#define hypre_ParMGRDataRestrictTypeI(data, i)      ((data) -> restrict_type[i])
#define hypre_ParMGRDataUserRestrictType(data)      ((data) -> user_restrict_type)

#define hypre_ParMGRDataLevelSmoothType(data)       ((data) -> level_smooth_type)
#define hypre_ParMGRDataLevelSmoothTypeI(data, i)   ((data) -> level_smooth_type[i])
#define hypre_ParMGRDataLevelSmoother(data)         ((data) -> level_smoother)
#define hypre_ParMGRDataLevelSmootherI(data, i)     ((data) -> level_smoother[i])
#define hypre_ParMGRDataLevelSmootherOwner(data)    ((data) -> level_smoother_owner)
#define hypre_ParMGRDataLevelSmootherType(data)     ((data) -> level_smoother_type)

#define hypre_ParMGRDataRelaxType(data)             ((data) -> relax_type)
#define hypre_ParMGRDataFRelaxType(data)            ((data) -> Frelax_type)
#define hypre_ParMGRDataFRelaxTypeI(data, i)        ((data) -> Frelax_type[i])
#define hypre_ParMGRDataUserFRelaxType(data)        ((data) -> user_Frelax_type)
#define hypre_ParMGRDataAFFsolver(data)             ((data) -> aff_solver)
#define hypre_ParMGRDataAFFsolverI(data, i)         ((data) -> aff_solver[i])
#define hypre_ParMGRDataAFFsolverOwner(data)        ((data) -> aff_solver_owner)
#define hypre_ParMGRDataAFFsolverType(data)         ((data) -> aff_solver_type)

#define hypre_ParMGRDataCoarseGridMethod(data)      ((data) -> coarse_grid_method)
#define hypre_ParMGRDataCoarseGridMethodI(data, i)  ((data) -> coarse_grid_method[i])
#define hypre_ParMGRDataCoarseGridSolver(data)      ((data) -> coarse_grid_solver)
#define hypre_ParMGRDataCoarseGridSolverSetup(data) ((data) -> coarse_grid_solver_setup)
#define hypre_ParMGRDataCoarseGridSolverOwner(data) ((data) -> coarse_grid_solver_owner)

#endif
