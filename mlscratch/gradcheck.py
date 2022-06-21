import numpy as np


def numerical_grad(f, theta, h=1e-6):
    """Centred finite differences.

    g_i = (f(theta + h e_i) - f(theta - h e_i)) / (2h)

    The error is O(h^2) (forward differences are only O(h), that's why my first
    forward difference check in march was only accurate to ~1e-5). Only makes
    sense where f is smooth around theta.
    """
    theta = np.asarray(theta, dtype=float)
    g = np.zeros_like(theta)
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = h
        g[i] = (f(theta + e) - f(theta - e)) / (2 * h)
    return g


def rel_error(a, b):
    """||a - b|| / (||a|| + ||b||), so it doesnt blow up when both are tiny"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) + np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return np.linalg.norm(a - b) / denom
