"""PLACEHOLDERS for tasks whose files are not in the repo yet (B, C, E, F).

These exist ONLY so main.py can run end to end. When a teammate's real file
is added (interpolation.py, line_fit.py, differentiation.py, integration.py), main.py automatically uses it instead and prints
"REAL" for that task. Nothing in this file is anyone's graded work.
Signatures here are the ones main.py's adapters expect - if a teammate's
real signature differs, edit the matching `call_*` adapter in main.py.
"""
import numpy as np


# ---- B: interpolation ---------------------------------------------------
def interpolate(x, y, x_new):
    """STUB (B). Linear interpolation. Returns dict(value, method, is_extrapolation, interval)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(np.unique(x)) != len(x):
        raise ValueError("duplicate x values")
    order = np.argsort(x); x, y = x[order], y[order]
    kind = "interpolation" if x[0] <= x_new <= x[-1] else "extrapolation"
    if kind == "interpolation":
        value = float(np.interp(x_new, x, y))
    else:
        i = (0, 1) if x_new < x[0] else (-2, -1)
        slope = (y[i[1]] - y[i[0]]) / (x[i[1]] - x[i[0]])
        value = float(y[i[0]] + slope * (x_new - x[i[0]]))
    return {"value": value, "method": kind,
            "is_extrapolation": kind == "extrapolation", "interval": None}


# ---- C: least squares ---------------------------------------------------
def line_fit(x, y):
    """STUB (C). y = a*x + b (a = slope, b = intercept, same as the real line_fit.py)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if np.ptp(x) == 0:
        raise ValueError("all x values are equal")
    a, b = np.polyfit(x, y, 1)
    res = y - (a * x + b)
    return {"a": float(a), "b": float(b),
            "residuals": res, "sse": float(np.sum(res ** 2))}


# ---- E: finite differences ----------------------------------------------
def _check_h(h):
    if not h > 0:
        raise ValueError("h must be positive")


def forward_diff(f, x, h):
    """STUB (E)."""
    _check_h(h); return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """STUB (E)."""
    _check_h(h); return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """STUB (E)."""
    _check_h(h); return (f(x + h) - f(x - h)) / (2 * h)


def second_diff(f, x, h):
    """STUB (E)."""
    _check_h(h); return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


# ---- F: numerical integration -------------------------------------------
def _check_grid(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have the same length (>= 2)")
    return x, y


def trapz(x, y):
    """STUB (F). Composite trapezoid rule."""
    x, y = _check_grid(x, y)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def simpson(x, y):
    """STUB (F). Simpson 1/3: needs an EVEN number of intervals, uniform spacing."""
    x, y = _check_grid(x, y)
    n = len(x) - 1
    if n % 2 != 0:
        raise ValueError(f"Simpson needs an even number of intervals, got {n}")
    d = np.diff(x)
    if not np.allclose(d, d[0]):
        raise ValueError("Simpson needs uniformly spaced x")
    h = d[0]
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))
