"""Pure NumPy replacements for the small SciPy subset used by Foilcraft.

The application previously imported SciPy for three things:

* shape-preserving cubic interpolation (:class:`PchipInterpolator`),
* Savitzky-Golay smoothing (``savgol_filter``),
* a smoothing spline for the roughness Process tool, and
* 8-connected image components during raster import.

Keeping these routines here removes the ~30 MB SciPy dependency from the
packaged application while preserving the numerical behaviour closely.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "PchipInterpolator",
    "savgol_filter",
    "smoothing_spline",
    "label_connected_components",
    "largest_connected_component",
]


def _sign(value: float) -> int:
    return 1 if value > 0.0 else (-1 if value < 0.0 else 0)


class PchipInterpolator:
    """Piecewise cubic Hermite interpolator with shape-preserving (PCHIP) slopes.

    Implements the same Fritsch-Carlson / SciPy PCHIP slope rules:

    * interior derivatives use a weighted harmonic mean when adjacent secant
      slopes share the same sign, otherwise zero,
    * endpoint derivatives use the standard one-sided three-point formula with
      monotonicity limiting.

    ``__call__`` evaluates the cubic Hermite polynomial on each interval.  The
    class intentionally exposes the same constructor/call signature used by the
    geometry module (``PchipInterpolator(x, y)(x_new)``).
    """

    def __init__(self, x, y) -> None:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size != y_arr.size:
            raise ValueError("x and y must be 1-D arrays of the same length")
        if x_arr.size < 2:
            raise ValueError("at least two points are required")
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("x and y must be finite")
        if np.any(np.diff(x_arr) <= 0.0):
            raise ValueError("x must be strictly increasing")
        self.x = x_arr
        self.y = y_arr
        self.h = np.diff(x_arr)
        self.delta = np.diff(y_arr) / self.h
        self.d = self._compute_slopes()

    def _compute_slopes(self) -> np.ndarray:
        x, y, h, delta = self.x, self.y, self.h, self.delta
        n = x.size
        d = np.zeros(n, dtype=float)
        if n == 2:
            d[:] = delta[0]
            return d

        # Interior points: weighted harmonic mean of neighbouring secants.
        for k in range(1, n - 1):
            d0 = delta[k - 1]
            d1 = delta[k]
            if _sign(d0) == 0 or _sign(d1) == 0 or _sign(d0) != _sign(d1):
                d[k] = 0.0
            else:
                w1 = 2.0 * h[k] + h[k - 1]
                w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / d0 + w2 / d1)

        # Endpoints: one-sided three-point formula, limited to preserve shape.
        def edge(h0: float, h1: float, m0: float, m1: float) -> float:
            val = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
            if _sign(val) != _sign(m0):
                return 0.0
            if _sign(m0) != _sign(m1) and abs(val) > 3.0 * abs(m0):
                return 3.0 * m0
            return val

        d[0] = edge(h[0], h[1], delta[0], delta[1])
        d[-1] = edge(h[-1], h[-2], delta[-1], delta[-2])
        return d

    def __call__(self, x_new):
        xq = np.asarray(x_new, dtype=float)
        scalar = xq.ndim == 0
        xq_flat = np.atleast_1d(xq).astype(float)
        x, y, h = self.x, self.y, self.h
        # Interval index, clipped so values outside [x0, xn] extrapolate using
        # the nearest end interval (matching SciPy's default extrapolation).
        idx = np.searchsorted(x, xq_flat, side="right") - 1
        idx = np.clip(idx, 0, x.size - 2)
        x0 = x[idx]
        hk = h[idx]
        t = (xq_flat - x0) / hk
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        out = (
            h00 * y[idx]
            + h10 * hk * self.d[idx]
            + h01 * y[idx + 1]
            + h11 * hk * self.d[idx + 1]
        )
        if scalar:
            return float(out[0])
        return out.reshape(xq.shape)


def _savgol_coefficients(window: int, polyorder: int) -> np.ndarray:
    """Return the center-point SG smoothing kernel for the given window/order."""
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    # Design matrix with columns [1, x, x^2, ...]; first row of the
    # pseudo-inverse gives the least-squares coefficients for the value at x=0.
    design = np.vander(x, polyorder + 1, increasing=True)
    return np.linalg.pinv(design)[0]


def savgol_filter(y, window_length: int, polyorder: int, mode: str = "interp") -> np.ndarray:
    """Savitzky-Golay filter with polynomial interpolation at the edges.

    Matches ``scipy.signal.savgol_filter(y, window_length, polyorder, mode='interp')``
    for 1-D inputs: interior points use the SG convolution kernel and the first
    and last half-windows are fitted with a polynomial of degree ``polyorder``
    that is evaluated at the edge positions.
    """
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise ValueError("savgol_filter expects a 1-D array")
    window = int(window_length)
    order = int(polyorder)
    if window % 2 == 0 or window < 1:
        raise ValueError("window_length must be an odd positive integer")
    if window > arr.size:
        raise ValueError("window_length must not exceed the input length")
    if order < 0 or order >= window:
        raise ValueError("polyorder must be >= 0 and smaller than window_length")
    if mode != "interp":
        raise ValueError("only mode='interp' is supported")
    if window == 1:
        return arr.copy()

    half = window // 2
    coeffs = _savgol_coefficients(window, order)
    out = np.empty_like(arr, dtype=float)
    # Interior: sliding window dot SG kernel.
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(arr, window)
    out[half : arr.size - half] = windows @ coeffs

    # Edges: least-squares polynomial fit on the first/last full window,
    # evaluated at the relative positions in that window's local x coordinates.
    x_local = np.arange(-half, half + 1, dtype=float)
    if half > 0:
        left_coef = np.polyfit(x_local, arr[:window], order)
        out[:half] = np.polyval(left_coef, x_local[:half])
        right_coef = np.polyfit(x_local, arr[-window:], order)
        out[-half:] = np.polyval(right_coef, x_local[half + 1 :])
    return out


def smoothing_spline(y, smoothing: float = 0.0) -> np.ndarray:
    """Discrete cubic smoothing spline (Whittaker / penalised least squares).

    Minimises ``sum((z_i - y_i)^2) + lambda * sum((D2 z)_i^2)`` with the first
    and last values pinned to the input, where ``D2`` is the second-difference
    operator.  ``smoothing`` is the residual sum-of-squares target (0 returns
    the input unchanged, i.e. interpolation at the knots).  This is the pure
    NumPy analogue of the previous ``UnivariateSpline(param, y, s=smoothing, k=3)``
    call used for roughness smoothing along the panel index.
    """
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1 or arr.size < 3:
        raise ValueError("smoothing_spline expects a 1-D array with >= 3 values")
    if not np.isfinite(smoothing) or float(smoothing) < 0.0:
        raise ValueError("spline smoothing must be >= 0")
    s = float(smoothing)
    if s <= 0.0:
        return arr.copy()

    n = arr.size
    # Second-difference matrix D2 (n-2 x n): rows [1, -2, 1] on three columns.
    from numpy.lib.stride_tricks import sliding_window_view  # noqa: F401 (documented above)

    D2 = np.zeros((n - 2, n), dtype=float)
    idx = np.arange(n - 2)
    D2[idx, idx] = 1.0
    D2[idx, idx + 1] = -2.0
    D2[idx, idx + 2] = 1.0
    # Unknowns are the interior values z[1:-1]; endpoints stay fixed.
    A = D2[:, 1:-1]
    b = D2[:, 0] * arr[0] + D2[:, -1] * arr[-1]
    AtA = A.T @ A
    Atb = A.T @ b
    y_int = arr[1:-1]
    eye = np.eye(n - 2)

    def solve_for(lam: float) -> np.ndarray:
        # (I + lam A^T A) z = y_int - lam A^T b
        return np.linalg.solve(eye + lam * AtA, y_int - lam * Atb)

    # Target RSS over all points = s; endpoints contribute zero residual.
    target = s
    best_z = y_int.copy()
    best_err = float("inf")
    # Residual monotonically increases with lambda; binary search on log(lambda).
    lo, hi = -12.0, 14.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        z = solve_for(10.0**mid)
        rss = float(np.sum((z - y_int) ** 2))
        err = abs(rss - target)
        if err < best_err:
            best_err = err
            best_z = z
        if rss < target:
            lo = mid
        else:
            hi = mid
    out = arr.copy()
    out[1:-1] = best_z
    out[0], out[-1] = arr[0], arr[-1]
    return out


# --------------------------------------------------------------------------- #
# 8-connected component labelling (raster silhouette import)
# --------------------------------------------------------------------------- #
def label_connected_components(mask) -> tuple[np.ndarray, int]:
    """Label 8-connected foreground components in a 2-D boolean mask.

    Pure NumPy/Python run-length union-find implementation (replaces
    ``scipy.ndimage.label(mask, structure=ones((3,3)))``).  Returns
    ``(labels, count)`` where labels are 1..count and background is 0.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError("label_connected_components expects a 2-D mask")
    height, width = m.shape
    labels = np.zeros((height, width), dtype=np.int32)
    if height == 0 or width == 0 or not m.any():
        return labels, 0

    parent: list[int] = []
    sizes: list[int] = []
    runs_by_row: list[list[tuple[int, int, int]]] = [[] for _ in range(height)]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Union by run count/size (use component size as weight).
        if sizes[ra] < sizes[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        sizes[ra] += sizes[rb]

    prev_runs: list[tuple[int, int, int]] = []
    for r in range(height):
        row = m[r]
        if not row.any():
            prev_runs = []
            continue
        # Find inclusive foreground run boundaries [start, end] on this row.
        padded = np.empty(width + 2, dtype=np.int8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = row
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1) - 1
        cur_runs: list[tuple[int, int, int]] = []
        for s_raw, e_raw in zip(starts, ends):
            s = int(s_raw)
            e = int(e_raw)
            lbl = len(parent)
            parent.append(lbl)
            sizes.append(e - s + 1)
            # 8-connectivity: current [s,e] touches previous row run [ps,pe]
            # when intervals overlap or touch diagonally (s <= pe+1, ps <= e+1).
            for ps, pe, pl in prev_runs:
                if pe + 1 < s:
                    continue
                if ps > e + 1:
                    break
                union(lbl, pl)
            cur_runs.append((s, e, lbl))
        runs_by_row[r] = cur_runs
        prev_runs = cur_runs

    # Aggregate sizes per root and compact root labels to 1..count in row order.
    root_sizes: dict[int, int] = {}
    for i in range(len(parent)):
        root = find(i)
        root_sizes[root] = root_sizes.get(root, 0) + sizes[i]
    ordered_roots = sorted(root_sizes, key=lambda rt: (-root_sizes[rt], rt))
    remap = {root: i + 1 for i, root in enumerate(ordered_roots)}
    for r, runs in enumerate(runs_by_row):
        for s, e, lbl in runs:
            labels[r, s : e + 1] = remap[find(lbl)]
    return labels, len(ordered_roots)


def largest_connected_component(mask) -> np.ndarray:
    """Return a boolean mask of the largest 8-connected foreground component."""
    labels, count = label_connected_components(mask)
    if count == 0:
        raise ValueError("No connected silhouette component found in the raster image.")
    areas = np.bincount(labels.ravel())[1:]
    largest = 1 + int(np.argmax(areas))
    return labels == largest
