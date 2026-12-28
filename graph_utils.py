"""Lightweight factor-graph construction utilities.

This module deliberately depends only on NumPy and PyTorch so model startup
does not import the image/scipy/pyldpc dataset stack.
"""

from __future__ import annotations

import numpy as np
import torch


def H2edges(H, device=None):
    """Convert a parity-check matrix to variable-major directed edge lists.

    The ordering is identical to the legacy nested loop (variable index first,
    then check index), but np.nonzero(H.T) avoids scanning the matrix in Python.
    """
    if device is None:
        device = torch.device('cpu')
    h = np.asarray(H)
    m, n = h.shape
    variables, checks = np.nonzero(h.T)
    variables = torch.from_numpy(variables.astype(np.int64, copy=False)).to(device)
    checks = torch.from_numpy(checks.astype(np.int64, copy=False)).to(device)
    factor_nodes = checks + n
    return {
        'f2v': [factor_nodes, variables],
        'v2f': [variables, factor_nodes],
    }
