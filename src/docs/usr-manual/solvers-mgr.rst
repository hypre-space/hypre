.. Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
   HYPRE Project Developers. See the top-level COPYRIGHT file for details.

   SPDX-License-Identifier: (Apache-2.0 OR MIT)


Multigrid Reduction (MGR)
==============================================================================
                                                                                   
MGR is a parallel multigrid reduction solver and preconditioner designed to take
advantage of use-provided information to solve systems of equations with
multiple vatiable types.  The algorithm is similar to two-stage preconditioner
strategies and other reduction techniques like ARMS, but in a standard multigrid
framework.

The MGR algorithm accepts information about the variables in block form from the
user and uses it to define the appropriate C/F splitting for the multigrid
scheme.  The linear system solve proceeds with an F-relaxation solve on the F
points, folowed by a coarse grid correction. The coarse grid solve is handled by
scalar AMG (BoomerAMG). MGR provides users with more control over the coarsening
process, and can potentially be a starting point for designing multigrid-based
physics-based preconditioners.

The following represents a minimal set of functions, and some optional
functions, to call to use the MGR solver. For simplicity, we ignore the function
parameters here, and refer the reader to the reference manual for more details
on the parameters and their defaults.


* ``HYPRE_MGRCreate:`` Create the MGR solver object.
* ``HYPRE_MGRSetCpointsByBlock:`` Set up block data with information about
  coarse indexes for reduction. Here, the user specifies the number of reduction
  levels, as well as the the coarse nodes for each level of the reduction. These
  coarse nodes are indexed by their index in the block of unknowns.  This is
  used internally to tag the appropriate indexes of the linear system matrix as
  coarse nodes.
* (Optional) ``HYPRE_MGRSetReservedCoarseNodes:`` Prescribe a subset of nodes to
  be kept as coarse nodes until the coarsest level. These nodes are transferred
  onto the coarsest grid of the BoomerAMG coarse grid solver.
* (Optional) ``HYPRE_MGRSetNonCpointsToFpoints:`` Set points not prescribed as C
  points to be fixed as F points for intermediate levels. Setting this to 1 uses
  the user input to define the C/F splitting.  Otherwise, a BoomerAMG coarsening
  routine is used to determine the C/F splitting for intermediate levels.
* (Optional) ``HYPRE_MGRSetCoarseSolver`` installs a caller-owned coarse
  solver. MGR uses the solver object’s own setup and solve functions and
  ignores the two callback arguments. Passing a NULL solver restores
  the internal BoomerAMG solver. Run MGR setup again after changing solvers.
* ``HYPRE_MGRSetup`` sets up the MGR solver.
* ``HYPRE_MGRSolve:`` Solve the linear system.
* ``HYPRE_MGRDestroy:`` Destroy the MGR solver object

For more details about additional solver options and parameters, please refer to
the reference manual.  NOTE: The MGR solver is currently only supported by the
IJ interface.


PCD coarse grid correction
------------------------------------------------------------------------------

``HYPRE_MGRPCDSetOperators`` installs the internally owned pressure
convection-diffusion (PCD) coarse solver, replacing any other coarse solver.
Supply the pressure convection-diffusion operator ``Fp``, Laplacian ``Ap``, and
mass matrix ``Mp`` with the same communicator, row and column partitions, and
memory location as the MGR coarse operator. The matrices remain caller-owned.
Passing three NULL operators removes an active PCD solver and restores the
default coarse solver. Calling ``HYPRE_MGRSetCoarseSolver`` replaces PCD.
Call ``HYPRE_MGRPCDSetOperators`` again to reinstall it.

For positive pressure operators and the saddle-point system ``[F B^T; B 0]``,
the Schur complement is negative. PCD therefore applies
``u = -Mp^{-1} Fp Ap^{-1} f`` by default. Set ``HYPRE_MGRPCDSetSchurSign`` to +1
for a positive Schur complement convention. ``HYPRE_MGRPCDSetApplyOrder`` selects
this order (0) or ``u = -Ap^{-1} Fp Mp^{-1} f`` (1). PCD overwrites the coarse
correction and ignores its initial value.

The default Ap inverse is one BoomerAMG V-cycle with a pivoted coarse solve.
If the factorization encounters an exactly zero pivot, setup retries with
BoomerAMG's default coarse solve, which skips zero pivots. Roundoff can leave
a small nonzero pivot even for a singular matrix. For a pure-Neumann Ap, fix
one pressure value or supply a solver suited to singular systems.

The default Mp inverse divides by lumped row sums.
``HYPRE_MGRPCDSetMassInvType`` selects row sums (0) or the diagonal (1).
Setup reports an error for zero, numerically tiny, or nonfinite divisors.
To use caller-owned solvers, call ``HYPRE_MGRPCDSetApSolver`` or
``HYPRE_MGRPCDSetMpSolver``. Setup rebuilds owned data on every call,
including after in-place matrix updates. Injected solvers control their
own setup reuse. After changing the operators, injected solvers, or mass
inverse type, run ``HYPRE_MGRSetup`` again before solving.

When Ap stays fixed across nonlinear iterations, inject a BoomerAMG Ap solver.
After its first successful setup, call ``HYPRE_BoomerAMGSetSetupType(ap_solver, 0)``
to retain its hierarchy across MGR setups. Restore setup type 1 before setting up
a changed Ap. Reuse requires unchanged operator values and partitioning. The
internal default Ap AMG is rebuilt on every MGR setup.

With a single MGR level (no coarsening), MGR applies PCD once to the
right-hand side. It ignores the initial guess, maximum iteration count,
and tolerance, and reports the relative residual of the resulting solution.

In a multilevel cycle with a non-AMG coarse solver, MGR computes the coarse
convergence factor only when solve printing, coarse solver printing, or
logging is enabled. Otherwise the factor is zero and MGR skips the extra
matrix-vector product and dot products.
