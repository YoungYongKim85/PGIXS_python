"""Pixel-radius 1D averaging with Q-axis and coverage diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pgixs_python.averaging.qbin import QBinAverageResult, qbin_average


@dataclass
class RadiusBinMap:
    is_valid: bool
    bin_index: np.ndarray
    n_bins: int
    q_axis: np.ndarray
    r_axis: np.ndarray
    geom_counts: np.ndarray
    geom_mask: np.ndarray
    center: tuple[float, float] | None = None


@dataclass
class RadiusAverageResult:
    q_axis: np.ndarray
    r_axis: np.ndarray
    intensity: np.ndarray
    std: np.ndarray
    counts: np.ndarray
    geom_counts: np.ndarray
    coverage: np.ndarray
    # Fraction of each bin's geometry pixels reconstructed by `fill_gaps`
    # (None when it was off).
    fill_fraction: np.ndarray | None = None


def build_radius_bin_map(
    q_map: np.ndarray,
    center: tuple[float, float],
    geom_mask: np.ndarray | None = None,
) -> RadiusBinMap:
    """Precompute compact pixel-radius bins with mean Q per bin."""

    q = np.asarray(q_map, dtype=np.float32)
    if q.ndim != 2:
        raise ValueError("q_map must be a 2D array.")
    if geom_mask is None:
        geom = np.ones(q.shape, dtype=bool)
    else:
        geom = np.asarray(geom_mask, dtype=bool)
        if geom.shape != q.shape:
            raise ValueError("geom_mask must match q_map shape.")

    geom = geom & np.isfinite(q) & (q > 0)
    bin_index = np.full(q.shape, -1, dtype=np.int64)
    if not np.any(geom):
        return RadiusBinMap(False, bin_index, 0, np.array([], dtype=np.float32), np.array([], dtype=np.float32), np.array([], dtype=np.int64), geom)

    rows, cols = np.nonzero(geom)
    radius = np.hypot(cols.astype(np.float64) + 1.0 - float(center[0]), rows.astype(np.float64) + 1.0 - float(center[1]))
    raw_bins = np.floor(radius).astype(np.int64)
    raw_n_bins = int(raw_bins.max()) + 1
    geom_counts_raw = np.bincount(raw_bins, minlength=raw_n_bins).astype(np.int64)
    q_sum = np.bincount(raw_bins, weights=q[rows, cols].astype(np.float64), minlength=raw_n_bins)
    r_sum = np.bincount(raw_bins, weights=radius, minlength=raw_n_bins)

    keep = geom_counts_raw > 0
    q_axis_raw = np.full(raw_n_bins, np.nan, dtype=np.float64)
    r_axis_raw = np.full(raw_n_bins, np.nan, dtype=np.float64)
    q_axis_raw[keep] = q_sum[keep] / geom_counts_raw[keep]
    r_axis_raw[keep] = r_sum[keep] / geom_counts_raw[keep]
    keep = keep & np.isfinite(q_axis_raw) & np.isfinite(r_axis_raw)

    compact = np.full(raw_n_bins, -1, dtype=np.int64)
    compact[keep] = np.arange(int(np.count_nonzero(keep)), dtype=np.int64)
    bin_index[rows, cols] = compact[raw_bins]

    return RadiusBinMap(
        is_valid=int(np.count_nonzero(keep)) > 0,
        bin_index=bin_index,
        n_bins=int(np.count_nonzero(keep)),
        q_axis=q_axis_raw[keep].astype(np.float32),
        r_axis=r_axis_raw[keep].astype(np.float32),
        geom_counts=geom_counts_raw[keep],
        geom_mask=geom,
        center=(float(center[0]), float(center[1])),
    )


def radius_average(
    data: np.ndarray,
    radius_map: RadiusBinMap,
    use_median: bool = False,
    calc_std: bool = False,
    fill_gaps: bool = False,
) -> RadiusAverageResult:
    """Average a detector image using a precomputed radius bin map.

    `fill_gaps` compensates for detector gaps on textured patterns: see
    `_fill_gaps_along_azimuth`. It applies to the mean only; `std`, `counts`
    and `coverage` keep describing the measured pixels.
    """

    if fill_gaps and use_median:
        raise ValueError("fill_gaps is only defined for the mean, not the median.")

    image = np.asarray(data, dtype=np.float32)
    if image.shape != radius_map.bin_index.shape:
        raise ValueError("data shape must match the radius bin map.")
    if not radius_map.is_valid:
        empty_i = np.array([], dtype=np.float32)
        empty_n = np.array([], dtype=np.int64)
        return RadiusAverageResult(empty_i, empty_i, empty_i, empty_i, empty_n, empty_n, empty_i)

    qbin: QBinAverageResult = qbin_average(
        image,
        radius_map.bin_index,
        radius_map.n_bins,
        use_median=use_median,
        calc_std=calc_std,
        geom_mask=radius_map.geom_mask,
    )
    intensity = qbin.intensity
    fill_fraction = None
    if fill_gaps:
        intensity, effective_coverage = _fill_gaps_along_azimuth(image, radius_map)
        fill_fraction = np.clip(effective_coverage - np.nan_to_num(qbin.coverage), 0.0, 1.0).astype(np.float32)
    return RadiusAverageResult(
        q_axis=radius_map.q_axis,
        r_axis=radius_map.r_axis,
        intensity=intensity,
        std=qbin.std,
        counts=qbin.counts,
        geom_counts=radius_map.geom_counts,
        coverage=qbin.coverage,
        fill_fraction=fill_fraction,
    )


_FILL_CHI_BINS = 720  # 0.5 deg
_FILL_MAX_SPAN_DEG = 60.0


def _fill_gaps_along_azimuth(image: np.ndarray, radius_map: RadiusBinMap) -> tuple[np.ndarray, np.ndarray]:
    """Mean per radius bin with missing azimuth filled from the same radius.

    Dropping gap pixels biases the ring mean wherever the intensity depends
    on azimuth (GIWAXS, oriented samples), because the gap removes one
    azimuth range and that range changes with radius. A ring varies slowly
    along azimuth but sharply along radius, so each radius bin is split into
    azimuth bins, the empty ones are linearly interpolated from their
    measured neighbours on the same radius, and the bins are averaged with
    their geometric pixel counts as weights. Interpolating the 2D image
    across the gap instead would overwrite a ring inside the gap with the
    background on either side.

    A missing run wider than `_FILL_MAX_SPAN_DEG` between measured neighbours
    (beam stop arm, the half below the horizon, the end of a sector) is left
    out, as without filling. Returns `(intensity, effective_coverage)`, where
    the coverage counts measured plus filled geometry pixels. With no
    missing pixels the result equals the plain mean.
    """

    if radius_map.center is None:
        raise ValueError("fill_gaps needs a radius map built by build_radius_bin_map.")
    n_bins, n_chi = radius_map.n_bins, _FILL_CHI_BINS
    cached = getattr(radius_map, "_fill_index", None)
    if cached is None:
        rows, cols = np.nonzero(radius_map.bin_index >= 0)
        chi = np.arctan2(rows + 1.0 - radius_map.center[1], cols + 1.0 - radius_map.center[0])
        chi_bin = np.minimum(((chi + np.pi) / (2.0 * np.pi) * n_chi).astype(np.int64), n_chi - 1)
        cached = (rows, cols, radius_map.bin_index[rows, cols] * n_chi + chi_bin)
        radius_map._fill_index = cached  # the map is reused for every frame of a series
    rows, cols, flat = cached

    values = image[rows, cols].astype(np.float64)
    finite = np.isfinite(values)
    size = n_bins * n_chi
    footprint = np.bincount(flat, minlength=size).reshape(n_bins, n_chi)
    counts = np.bincount(flat[finite], minlength=size).reshape(n_bins, n_chi)
    sums = np.bincount(flat[finite], weights=values[finite], minlength=size).reshape(n_bins, n_chi)
    mean = np.full((n_bins, n_chi), np.nan)
    np.divide(sums, counts, out=mean, where=counts > 0)

    need = (footprint > 0) & (counts == 0)
    max_span = _FILL_MAX_SPAN_DEG / 360.0 * n_chi
    for i in np.flatnonzero(need.any(axis=1)):
        measured = np.flatnonzero(counts[i] > 0)
        if measured.size < 2:
            continue
        target = np.flatnonzero(need[i])
        pos = np.searchsorted(measured, target)
        span = (measured[pos % measured.size] - measured[pos - 1]) % n_chi
        target = target[span <= max_span]
        mean[i, target] = np.interp(target, measured, mean[i, measured], period=n_chi)

    weight = footprint * np.isfinite(mean)
    total = weight.sum(axis=1)
    intensity = np.full(n_bins, np.nan)
    np.divide(np.nansum(mean * weight, axis=1), total, out=intensity, where=total > 0)
    effective_coverage = total / np.maximum(footprint.sum(axis=1), 1)
    return intensity.astype(np.float32), effective_coverage.astype(np.float32)
