"""Find the beam center from the rings of a SAXS/WAXS standard.

Global search: needs no starting center, unlike `center_refine`.

x is the column, y the row, in 0-based pixels (center of the first pixel = 0).
Detector gaps are excluded from every sum, never interpolated.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

BAND = 48  # radial width (px) of the independent ring fits
NTH = 120  # angular sectors
MAX_SIGMA = 0.3  # px; standards give 0.03-0.07
MIN_SNR = 30  # ring signal/noise; the 88 reference standards give > 400, pure noise 4
MIN_AZIMUTH = 0.4  # share of the most complete ring that must be on live pixels


def good_pixels(img):
    # the detector writes gaps and dead pixels as values just below 2**32
    good = np.isfinite(img) & (img >= 0) & (img < 2**31)
    return ndi.binary_erosion(good, np.ones((3, 3)), border_value=1)


def _coarse(img, good, k=4, n_peaks=5):
    """Every ring edge points at the center: let the gradient lines vote."""
    h, w = (s // k * k for s in img.shape)
    block = lambda a: a[:h, :w].reshape(h // k, k, w // k, k).sum((1, 3))
    n = block(good.astype(float))
    s = block(np.where(good, img, 0).astype(float))
    m = (n >= k * k / 2).astype(float)
    v = np.sqrt(s / np.maximum(n, 1)) * m
    blur = lambda a, sg: ndi.gaussian_filter(a, sg, mode="constant")
    f = blur(v, 1.5) / np.maximum(blur(m, 1.5), 1e-3)
    gy, gx = np.gradient(f)
    g = np.hypot(gx, gy)
    ok = ndi.binary_erosion(m > 0, iterations=4, border_value=0)
    # rank against the neighbourhood so faint outer rings vote as well as bright inner ones
    rel = np.where(ok, g / (blur(g * ok, 12) / np.maximum(blur(ok * 1.0, 12), 1e-3) + 1e-6), 0)
    yy, xx = np.nonzero(rel > max(1.2, np.quantile(rel[ok], 0.7)))
    if len(yy) > 40000:
        yy, xx = yy[:: len(yy) // 20000], xx[:: len(xx) // 20000]
    ux, uy = gx[yy, xx] / g[yy, xx], gy[yy, xx] / g[yy, xx]
    H, W = v.shape
    pad = H // 4  # the center may lie off the detector
    acc = np.zeros((H + 2 * pad) * (W + 2 * pad))
    for t in range(-(H + W) // 2, (H + W) // 2, 2):
        if abs(t) < 5:
            continue
        px = np.rint(xx + t * ux).astype(int) + pad
        py = np.rint(yy + t * uy).astype(int) + pad
        i = (px >= 0) & (px < W + 2 * pad) & (py >= 0) & (py < H + 2 * pad)
        acc += np.bincount(py[i] * (W + 2 * pad) + px[i], minlength=acc.size)
    acc = blur(acc.reshape(H + 2 * pad, W + 2 * pad), 1.5)
    acc -= blur(acc, 12)
    peaks = []
    for _ in range(n_peaks):
        py, px = np.unravel_index(acc.argmax(), acc.shape)
        peaks.append(((px - pad + 0.5) * k - 0.5, (py - pad + 0.5) * k - 0.5))
        acc[max(py - 8, 0):py + 9, max(px - 8, 0):px + 9] = -np.inf
    return peaks


def _past_beamstop(p):
    i = int(np.argmax(p >= 0.5 * p.max()))
    while i + 1 < len(p) and p[i + 1] > p[i]:
        i += 1
    return i


def _bands(x, y, v, c, blur):
    """Center shift seen by each radial band around c: rows of (r, dx, dy, sigma_x, sigma_y, cov_xy)."""
    dx, dy = x - c[0], y - c[1]
    r = np.hypot(dx, dy)
    nr = int(r.max()) + 1
    cell = r.astype(int) * NTH + ((np.arctan2(dy, dx) / (2 * np.pi) + 0.5) * NTH).astype(int) % NTH
    n = np.bincount(cell, minlength=nr * NTH).reshape(nr, NTH).astype(float)
    mean = lambda q: np.bincount(cell, q, nr * NTH).reshape(nr, NTH) / np.maximum(n, 1)
    I, R = mean(v), mean(r)  # the true mean radius keeps half-covered cells at gaps unbiased
    if blur:
        d = ndi.gaussian_filter1d(n, blur, axis=0) + 1e-9
        I, R = (ndi.gaussian_filter1d(q * n, blur, axis=0) / d for q in (I, R))
    n[n < 1] = 0
    I = np.where(n > 0, I, np.nan)
    seen = (n > 0).sum(1)
    rows = np.nonzero(seen >= NTH // 6)[0]
    if len(rows) < BAND:
        return np.empty((0, 6))
    P = np.full(nr, np.nan)
    P[rows] = np.nanmedian(I[rows], axis=1)
    P = np.interp(np.arange(nr), rows, P[rows])
    Ps = ndi.gaussian_filter1d(P, 1.0)
    dP = np.gradient(Ps)
    ddP = np.gradient(dP)
    # start past the beamstop edge: it is a circle too, but not centered on the beam
    start = _past_beamstop(Ps)
    th = (np.arange(NTH) + 0.5) / NTH * 2 * np.pi - np.pi
    cs, sn = np.cos(th), np.sin(th)
    out = []
    for r0 in range(max(start, rows[0]), rows[-1] - BAND // 2, BAND // 2):
        s = slice(r0, r0 + BAND)
        use = (n[s] > 0) & (seen[s] >= NTH // 6)[:, None]
        # drop sectors shadowed by the beamstop or its holder
        with np.errstate(invalid="ignore"):
            use &= np.abs(I[s] - P[s, None]) < np.maximum(0.35 * P[s, None], 1.0)
        if use.sum() < 300:
            continue
        ri, ti = np.nonzero(use)
        rr = R[s][use]
        p = np.interp(rr, np.arange(nr) + 0.5, P)
        dp = np.interp(rr, np.arange(nr) + 0.5, dP)
        ddp = np.interp(rr, np.arange(nr) + 0.5, ddP)
        z = (rr - r0) / BAND - 0.5
        C, S = cs[ti], sn[ti]
        # shift, plus what may vary with azimuth without moving the center:
        # background and its slope, ring brightness (p) and ring width (ddp)
        base = np.stack([np.ones_like(C), C, S, C * C - S * S, 2 * C * S], 1)
        A = np.hstack([(-dp * C)[:, None], (-dp * S)[:, None], base, base * z[:, None], dp[:, None],
                       base[:, 1:] * (p - p.mean())[:, None], base[:, :3] * ddp[:, None]])
        scale = np.sqrt((A**2).mean(0)) + 1e-12
        A = A / scale
        b = I[s][use] - p
        w0 = np.sqrt(n[s][use])
        w = w0
        for _ in range(6):
            M = A * w[:, None]
            G = np.linalg.pinv(M.T @ M, rcond=1e-10)
            q = G @ (M.T @ (b * w))
            e = (b - A @ q) * w0
            sg = 1.4826 * np.median(np.abs(e)) + 1e-9
            w = w0 * np.clip(1 - (e / (4.5 * sg)) ** 2, 0, None)
        # neighbouring cells are correlated after blurring, so sigma is relative, not absolute
        cov = G * sg**2 / np.outer(scale, scale)
        q = q / scale
        out.append((r0 + BAND / 2, q[0], q[1], cov[0, 0], cov[1, 1], cov[0, 1]))
    return np.array(out).reshape(-1, 6)


def _combine(b):
    """Robust fit of band shift = d0 + k r**2 -> d0 (the beam), its sigma, band residuals.

    A detector tilted by tau displaces a ring of radius r by about tau r**2 / distance,
    so only the r -> 0 limit is the beam position.
    """
    cov = np.empty((len(b), 2, 2))
    cov[:, 0, 0], cov[:, 1, 1], cov[:, 0, 1] = b[:, 3], b[:, 4], b[:, 5]
    cov[:, 1, 0] = b[:, 5]
    W = np.linalg.inv(cov + np.eye(2) * 0.05**2)  # floor: no single band may dominate
    d = b[:, 1:3]
    r2 = (b[:, 0] / 1000) ** 2
    X = np.zeros((len(b), 2, 4))
    X[:, 0, 0] = X[:, 1, 1] = 1
    X[:, 0, 2] = X[:, 1, 3] = r2
    prior = np.diag([0, 0, 1, 1]) / 1.5**2  # px of drift at r = 1000 px; pins k when rings span little radius
    best = np.argsort(b[:, 3] + b[:, 4])[: max(3, len(b) // 3)]
    q = np.r_[np.median(d[best], axis=0), 0, 0]
    for _ in range(30):
        e = d - np.einsum("nij,j->ni", X, q)
        chi = np.sqrt(np.einsum("ni,nij,nj->n", e, W, e))
        w = 1 / (1 + (chi / 2) ** 2)
        T = np.einsum("n,nki,nkl,nlj->ij", w, X, W, X) + prior
        q = np.linalg.solve(T, np.einsum("n,nki,nkl,nl->i", w, X, W, d))
    var = np.diag(np.linalg.inv(T))[:2] * max(1, np.average(chi**2, weights=w) / 2)
    return q[:2], np.sqrt(var), chi


def _sharpness(x, y, v, c):
    """Share of the pixel variance that rings around c explain, after removing the smooth radial trend."""
    r = np.hypot(x - c[0], y - c[1])
    i = r.astype(int)
    n = np.bincount(i)
    p = np.bincount(i, v) / np.maximum(n, 1)
    hp = p - ndi.gaussian_filter1d(p, 15)
    return np.sum(n * hp**2) / np.sum(n)


def _ring_evidence(x, y, v, c):
    """Signal/noise of the clearest rings around c, and the azimuth share of the most complete clear ring."""
    dx, dy = x - c[0], y - c[1]
    r = np.hypot(dx, dy)
    i = r.astype(int)
    n = np.bincount(i)
    m = np.maximum(n, 1)
    p = np.bincount(i, v) / m
    var = np.bincount(i, v * v) / m - p**2
    snr = n * (p - ndi.gaussian_filter1d(p, 15)) ** 2 / (var + 1e-9)
    ok = n > 50
    ok[: _past_beamstop(ndi.gaussian_filter1d(np.where(ok, p, 0), 1.0)) + 15] = False
    if not ok.any():
        return 0.0, 0.0
    th = np.floor((np.arctan2(dy, dx) / (2 * np.pi) + 0.5) * NTH).astype(int) % NTH
    seen = (np.bincount(i * NTH + th, minlength=len(n) * NTH).reshape(-1, NTH) > 0).mean(1)
    return np.quantile(snr[ok], 0.95), np.max(seen, where=ok & (snr > MIN_SNR), initial=0)


def find_center(img, good=None):
    """Beam center ((x, y), (sigma_x, sigma_y), visible) in 0-based pixels.

    visible: azimuth share of the most complete clear ring; under 0.55 the center may be off by up to 1 px.

    good: optional boolean mask of usable pixels. Raises ValueError when the rings do not pin the center.
    """
    good = good_pixels(img) if good is None else good
    if good.mean() < 0.05:
        raise ValueError("no reliable center: almost no usable pixels")
    peaks = _coarse(img, good)
    h, w = (s // 4 * 4 for s in img.shape)
    g = good[:h, :w]
    B = lambda a: a.reshape(h // 4, 4, w // 4, 4).sum((1, 3))
    n = B(g.astype(float))
    yy, xx = np.nonzero(n == 16)
    vb = np.sqrt(B(np.where(g, img[:h, :w], 0).astype(float))[yy, xx] / 16)
    xb, yb = xx * 4 + 1.5, yy * 4 + 1.5
    c = np.array(max(peaks, key=lambda q: _sharpness(xb, yb, vb, q)))
    y, x = np.nonzero(good)
    v = np.sqrt(img[good].astype(float))
    # half steps at the end: full ones can flip between two positions about 0.3 px apart
    for blur, step in ((6, 1), (3, 1), (3, 1), (0, 1)) + ((0, 0.5),) * 8:
        src = (xb, yb, vb) if blur else (x, y, v)
        b = _bands(*src, c, blur)
        if len(b) < 3:
            raise ValueError("no reliable center: too few rings")
        d, sig, chi = _combine(b)
        c += step * np.clip(d, -10, 10)
        if not blur and np.hypot(*d) < 0.02:
            break
    if np.hypot(*d) > 0.3 or sig.max() > MAX_SIGMA:
        raise ValueError(f"no reliable center: last step {np.hypot(*d):.2f} px, sigma {sig.max():.2f} px")
    snr, seen = _ring_evidence(x, y, v, c)
    if snr < MIN_SNR or seen < MIN_AZIMUTH:
        raise ValueError(f"no reliable center: ring signal/noise {snr:.0f}, {seen:.0%} of the ring visible")
    return c, sig, seen
