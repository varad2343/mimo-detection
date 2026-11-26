"""MIMO spatial-multiplexing detection over flat Rayleigh fading: ZF, MMSE, SIC, K-best, sphere and ML."""
import itertools
from math import comb

import numpy as np

AXIS = {"qpsk": np.array([-1.0, 1.0]), "16qam": np.array([-3.0, -1.0, 3.0, 1.0])}
BITS = {"qpsk": np.array([[0], [1]]), "16qam": np.array([[0, 0], [0, 1], [1, 0], [1, 1]])}


def constellation(scheme):
    """Unit-energy Gray-coded points and their bit labels."""
    a, b = AXIS[scheme], BITS[scheme]
    points = np.array([i + 1j * q for i in a for q in a]) / np.sqrt(2 * np.mean(a ** 2))
    labels = np.array([np.r_[i, q] for i in b for q in b])
    return points, labels


def draw(rng, trials, nt, nr, scheme, ebn0_db):
    """Random channels, symbol indices and received vectors. Eb/N0 is per transmit antenna."""
    points, labels = constellation(scheme)
    idx = rng.integers(0, len(points), (trials, nt))
    n0 = 1 / (labels.shape[1] * 10 ** (ebn0_db / 10))

    def cn(shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

    h = cn((trials, nr, nt))
    y = np.einsum("tij,tj->ti", h, points[idx]) + np.sqrt(n0) * cn((trials, nr))
    return h, y, idx, n0


def slice_to(z, points):
    return np.argmin(np.abs(z[..., None] - points) ** 2, axis=-1)


def linear(h, y, points, regulariser):
    hh = h.conj().transpose(0, 2, 1)
    a = hh @ h + regulariser * np.eye(h.shape[2])
    z = np.linalg.solve(a, hh @ y[..., None])[..., 0]
    if regulariser:                                   # remove the MMSE amplitude bias
        bias = np.einsum("tii->ti", np.linalg.solve(a, hh @ h)).real
        z = z / bias
    return slice_to(z, points)


def zf(h, y, points, n0):
    return linear(h, y, points, 0.0)


def mmse(h, y, points, n0):
    return linear(h, y, points, n0)


def sic(h, y, points, n0):
    """Ordered MMSE successive interference cancellation (strongest stream first)."""
    trials, _, nt = h.shape
    out = np.zeros((trials, nt), int)
    for t in range(trials):
        hs, r, left = h[t].copy(), y[t].copy(), list(range(nt))
        while left:
            g = np.linalg.inv(hs.conj().T @ hs + n0 * np.eye(len(left)))
            k = int(np.argmin(np.diag(g).real))
            w = g[k] @ hs.conj().T
            bias = (w @ hs[:, k]).real
            s = slice_to((w @ r) / bias, points)
            out[t, left[k]] = s
            r = r - hs[:, k] * points[s]
            hs = np.delete(hs, k, axis=1)
            left.pop(k)
    return out


def ml(h, y, points, n0, chunk=256):
    """Exhaustive maximum likelihood: the reference."""
    nt = h.shape[2]
    candidates = np.array(list(itertools.product(range(len(points)), repeat=nt)))
    x = points[candidates]
    out = []
    for s in range(0, len(y), chunk):
        d = y[s:s + chunk, None, :] - np.einsum("tij,cj->tci", h[s:s + chunk], x)
        out.append(candidates[np.argmin(np.sum(np.abs(d) ** 2, axis=2), axis=1)])
    return np.concatenate(out)


def triangularise(h, y):
    q, r = np.linalg.qr(h)
    return r, np.einsum("tij,ti->tj", q.conj(), y)


def sphere(h, y, points, n0, count=None):
    """Depth-first sphere decoder with Schnorr-Euchner ordering. Returns the exact ML solution."""
    r, z = triangularise(h, y)
    trials, _, nt = h.shape
    out = np.zeros((trials, nt), int)
    visited = 0
    for t in range(trials):
        rt, zt = r[t], z[t]
        best, choice = np.inf, [0] * nt

        def search(level, metric):
            nonlocal best, visited
            residual = zt[level] - sum(rt[level, j] * points[choice[j]] for j in range(level + 1, nt))
            costs = np.abs(residual - rt[level, level] * points) ** 2 + metric
            for s in np.argsort(costs):
                if costs[s] >= best:
                    break                              # the rest are no better
                choice[level] = s
                visited += 1
                if level == 0:
                    best = costs[s]
                    out[t] = choice
                else:
                    search(level - 1, costs[s])

        search(nt - 1, 0.0)
    if count is not None:
        count.append(visited / trials)
    return out


def k_best(h, y, points, n0, k=8):
    """Breadth-first search that keeps the K cheapest partial vectors at each layer."""
    r, z = triangularise(h, y)
    trials, _, nt = h.shape
    paths = np.zeros((trials, 1, nt), int)
    metric = np.zeros((trials, 1))
    for level in range(nt - 1, -1, -1):
        interference = np.einsum("tj,tkj->tk", r[:, level, level + 1:], points[paths[:, :, level + 1:]])
        residual = z[:, level, None] - interference
        costs = metric[:, :, None] + np.abs(residual[:, :, None] - r[:, level, level, None, None] * points) ** 2
        flat = costs.reshape(trials, -1)
        keep = np.argsort(flat, axis=1)[:, :k]
        parent, symbol = np.divmod(keep, len(points))
        paths = np.take_along_axis(paths, parent[:, :, None], axis=1).copy()
        paths[:, :, level] = symbol
        metric = np.take_along_axis(flat, keep, axis=1)
    return paths[:, 0]


def ber(detected, sent, scheme):
    labels = constellation(scheme)[1]
    return float(np.mean(labels[detected] != labels[sent]))


def zf_theory_qpsk(ebn0_db, nt, nr):
    """Exact ZF bit error rate in Rayleigh fading: diversity order L = nr - nt + 1."""
    g = 10 ** (ebn0_db / 10)
    order = nr - nt + 1
    mu = np.sqrt(g / (1 + g))
    return ((1 - mu) / 2) ** order * sum(comb(order - 1 + i, i) * ((1 + mu) / 2) ** i for i in range(order))
