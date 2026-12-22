#!/usr/bin/env python3
# Copyright (c) 1998 Lawrence Livermore National Security, LLC and other
# HYPRE Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

# Generates chain_dense_row_np1/IJ.A.i4f4: an SPD matrix with a chain of
# n unknowns followed by a single unknown weakly coupled to all of them.
# The Galerkin products have short rows followed by a row with more than
# 1024 nonzeros, which exercises the rebinning of rows in device SpGEMM.

import numpy as np

n = 3500
N = n + 1

chain = np.arange(n - 1)
all_pts = np.arange(n)
hub = np.full(n, n)
weight = -(1.0 + ((all_pts * 37) % 1009) / 1009.0) / 64.0

row = np.concatenate([chain, chain + 1, hub, all_pts])
col = np.concatenate([chain + 1, chain, all_pts, hub])
val = np.concatenate([-np.ones(2 * (n - 1)), weight, weight])
diag = np.bincount(row, weights=-val, minlength=N) + 1.0 / 64.0

row = np.concatenate([np.arange(N), row])
col = np.concatenate([np.arange(N), col])
val = np.concatenate([diag, val])

# Sort by rows, with the diagonal entry first
order = np.lexsort((np.arange(len(row)) >= N, row))
nnz = len(row)

with open("chain_dense_row_np1/IJ.A.i4f4.00000.bin", "wb") as f:
    np.array([1, 4, 4, N, N, nnz, nnz, 0, N - 1, 0, N - 1], "<u8").tofile(f)
    row[order].astype("<i4").tofile(f)
    col[order].astype("<i4").tofile(f)
    val[order].astype("<f4").tofile(f)
