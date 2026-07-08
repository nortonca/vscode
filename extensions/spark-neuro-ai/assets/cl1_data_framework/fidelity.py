"""Statistical-fidelity metrics for synthetic vs real CL1 spike trains.

Synthetic data is only useful for training if its statistics resemble the real
recordings it stands in for. The framework marks provenance rigorously but has
had no way to *quantify* how close synthetic is to real. This module computes a
compact set of interpretable, distribution-level spike-train statistics from a
native-HDF5 recording (or raw arrays) and compares two of them.

The metrics are chosen to expose exactly the structure the legacy Poisson
generator lacked:

- ``mean_firing_rate_hz``          : overall population rate
- ``active_channel_count``         : channels above an activity floor
- ``log_rate_std``                 : spread of per-channel rate (heavy tail)
- ``population_fano``              : over-dispersion of population binned counts
                                     (Poisson -> ~1; bursty culture -> >>1)
- ``mean_isi_cv``                  : per-unit ISI coefficient of variation
                                     (Poisson -> ~1; bursty/regular -> !=1)
- ``refractory_violation_fraction``: fraction of ISIs below the refractory floor
- ``burst_rate_hz``                : detected network-burst rate
- ``mean_spikes_per_burst``        : population spikes per network burst
- ``burst_spike_fraction``         : fraction of all spikes inside bursts

Comparison returns a symmetric relative divergence per metric and an overall
0-1 fidelity score, so a caller can gate synthetic generation on "close enough".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _require_h5py():
    try:
        import h5py  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("cl1_data_framework.fidelity requires h5py") from exc
    return h5py


@dataclass(frozen=True)
class SpikeStatConfig:
    pop_bin_ms: float = 50.0
    refractory_ms: float = 2.0
    active_rate_floor_hz: float = 0.02
    # Network-burst detector (population-rate threshold crossing).
    burst_bin_ms: float = 10.0
    burst_smooth_bins: int = 5
    burst_threshold_sd: float = 3.0
    burst_min_gap_ms: float = 100.0


def _load_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    h5py = _require_h5py()
    with h5py.File(path, "r") as h5:
        ts = h5["spikes/timestamps"][:].astype(np.int64)
        ch = h5["spikes/channels"][:].astype(np.int64)
        fps = float(h5.attrs.get("frames_per_second", 25_000.0))
        channel_count = int(float(h5.attrs.get("channel_count", 64)))
        dur_attr = h5.attrs.get("duration_seconds")
    if dur_attr not in (None, ""):
        duration_s = float(dur_attr)
    elif ts.size:
        duration_s = float(ts.max() - ts.min() + 1) / fps
    else:
        duration_s = 0.0
    return ts, ch, fps, duration_s, channel_count


def _detect_network_bursts(
    ts_s: np.ndarray, cfg: SpikeStatConfig, duration_s: float
) -> tuple[int, np.ndarray]:
    """Threshold-crossing burst detection on the smoothed population rate.

    Returns (n_bursts, in_burst_mask_over_spikes).
    """
    if ts_s.size == 0 or duration_s <= 0:
        return 0, np.zeros(ts_s.size, dtype=bool)
    bin_s = cfg.burst_bin_ms * 1e-3
    edges = np.arange(0, duration_s + bin_s, bin_s)
    counts, _ = np.histogram(ts_s, bins=edges)
    if cfg.burst_smooth_bins > 1:
        k = np.ones(int(cfg.burst_smooth_bins)) / float(cfg.burst_smooth_bins)
        counts_sm = np.convolve(counts, k, mode="same")
    else:
        counts_sm = counts.astype(float)
    thr = counts_sm.mean() + cfg.burst_threshold_sd * counts_sm.std()
    if not np.isfinite(thr) or thr <= 0:
        return 0, np.zeros(ts_s.size, dtype=bool)
    above = counts_sm >= thr
    # Merge crossings, count contiguous runs as bursts, build time windows.
    windows: list[tuple[float, float]] = []
    i = 0
    min_gap_s = cfg.burst_min_gap_ms * 1e-3
    while i < above.size:
        if above[i]:
            j = i
            while j + 1 < above.size and above[j + 1]:
                j += 1
            start = edges[i]
            stop = edges[min(j + 1, edges.size - 1)]
            if windows and start - windows[-1][1] < min_gap_s:
                windows[-1] = (windows[-1][0], stop)
            else:
                windows.append((start, stop))
            i = j + 1
        else:
            i += 1
    in_burst = np.zeros(ts_s.size, dtype=bool)
    for start, stop in windows:
        in_burst |= (ts_s >= start) & (ts_s < stop)
    return len(windows), in_burst


def spike_train_statistics(
    timestamps_frames: np.ndarray,
    channels: np.ndarray,
    *,
    fps: float,
    duration_s: float,
    channel_count: int = 64,
    config: SpikeStatConfig | None = None,
) -> dict[str, float]:
    """Compute distribution-level statistics from a spike train."""
    cfg = config or SpikeStatConfig()
    ts = np.asarray(timestamps_frames, dtype=np.int64)
    ch = np.asarray(channels, dtype=np.int64)
    if duration_s <= 0 or ts.size == 0:
        return {
            "spike_count": float(ts.size),
            "duration_s": float(duration_s),
            "mean_firing_rate_hz": 0.0,
            "active_channel_count": 0.0,
            "log_rate_std": 0.0,
            "population_fano": 0.0,
            "mean_isi_cv": 0.0,
            "refractory_violation_fraction": 0.0,
            "burst_rate_hz": 0.0,
            "mean_spikes_per_burst": 0.0,
            "burst_spike_fraction": 0.0,
        }
    ts_s = (ts - ts.min()) / float(fps)

    # Per-channel rates.
    counts = np.bincount(ch, minlength=channel_count).astype(float)
    rates = counts / duration_s
    active = rates >= cfg.active_rate_floor_hz
    active_rates = rates[active]
    log_rate_std = float(np.std(np.log(active_rates + 1e-9))) if active_rates.size else 0.0

    # Population over-dispersion (Fano) at pop_bin_ms.
    bin_s = cfg.pop_bin_ms * 1e-3
    edges = np.arange(0, duration_s + bin_s, bin_s)
    pop, _ = np.histogram(ts_s, bins=edges)
    fano = float(pop.var() / pop.mean()) if pop.mean() > 0 else 0.0

    # Per-unit ISI CV (channels with >= 3 spikes), and refractory violations.
    refractory_frames = cfg.refractory_ms * 1e-3 * fps
    isi_cvs: list[float] = []
    viol = 0
    total_isi = 0
    order = np.lexsort((ts, ch))
    ts_o = ts[order]
    ch_o = ch[order]
    boundaries = np.nonzero(np.diff(ch_o))[0] + 1
    for seg in np.split(np.arange(ts_o.size), boundaries):
        if seg.size < 2:
            continue
        cts = np.sort(ts_o[seg])
        isi = np.diff(cts)
        total_isi += isi.size
        viol += int(np.sum(isi < refractory_frames))
        if isi.size >= 2 and isi.mean() > 0:
            isi_cvs.append(float(isi.std() / isi.mean()))
    mean_isi_cv = float(np.mean(isi_cvs)) if isi_cvs else 0.0
    refractory_violation_fraction = float(viol / total_isi) if total_isi else 0.0

    # Network bursts.
    n_bursts, in_burst = _detect_network_bursts(ts_s, cfg, duration_s)
    burst_rate_hz = float(n_bursts / duration_s)
    burst_spikes = int(in_burst.sum())
    mean_spikes_per_burst = float(burst_spikes / n_bursts) if n_bursts else 0.0
    burst_spike_fraction = float(burst_spikes / ts.size) if ts.size else 0.0

    return {
        "spike_count": float(ts.size),
        "duration_s": float(duration_s),
        "mean_firing_rate_hz": float(counts.sum() / duration_s / max(1, channel_count)),
        "active_channel_count": float(int(active.sum())),
        "log_rate_std": log_rate_std,
        "population_fano": fano,
        "mean_isi_cv": mean_isi_cv,
        "refractory_violation_fraction": refractory_violation_fraction,
        "burst_rate_hz": burst_rate_hz,
        "mean_spikes_per_burst": mean_spikes_per_burst,
        "burst_spike_fraction": burst_spike_fraction,
    }


def statistics_from_recording(
    path: str | Path, *, config: SpikeStatConfig | None = None
) -> dict[str, float]:
    """Compute :func:`spike_train_statistics` for a native-HDF5 recording."""
    ts, ch, fps, duration_s, channel_count = _load_arrays(path)
    stats = spike_train_statistics(
        ts, ch, fps=fps, duration_s=duration_s,
        channel_count=channel_count, config=config,
    )
    stats["frames_per_second"] = fps
    stats["channel_count"] = float(channel_count)
    return stats


@dataclass(frozen=True)
class LivenessPolicy:
    """Thresholds that separate a living, informative culture from a flat/dead one.

    Defaults are deliberately permissive — they reject clearly-dead recordings
    (no active channels, or a pure metronome), not merely quiet ones. The CL1
    cultures observed so far are quiet (~0.15-0.37 Hz/ch); this gate must pass
    them while catching electrode noise, empty wells, and artifactual captures.
    """

    min_active_channels: int = 4
    min_mean_firing_rate_hz: float = 0.01     # per-channel network floor
    min_isi_cv: float = 0.3                    # a metronome/electrical artifact has CV ~ 0
    max_refractory_violation_fraction: float = 0.05  # too many = not real single-unit spikes


def liveness_check(
    path: str | Path,
    *,
    policy: LivenessPolicy = LivenessPolicy(),
    config: SpikeStatConfig | None = None,
) -> dict:
    """Statistical liveness gate for a recording, independent of the quality lane.

    The existing quality score can pass a recording that is *quiet* but says
    nothing about whether the spike train is statistically plausible for a living
    culture. This checks the fidelity statistics against a living-culture floor
    and returns a per-check verdict plus an overall ``alive`` boolean.
    """
    stats = statistics_from_recording(path, config=config)
    checks = {
        "active_channels_ok": stats["active_channel_count"] >= policy.min_active_channels,
        "firing_rate_ok": stats["mean_firing_rate_hz"] >= policy.min_mean_firing_rate_hz,
        "isi_cv_ok": stats["mean_isi_cv"] >= policy.min_isi_cv,
        "refractory_ok": stats["refractory_violation_fraction"] <= policy.max_refractory_violation_fraction,
    }
    reasons = sorted(name.removesuffix("_ok") for name, ok in checks.items() if not ok)
    return {
        "alive": not reasons,
        "checks": checks,
        "reasons": reasons,
        "statistics": {
            "active_channel_count": stats["active_channel_count"],
            "mean_firing_rate_hz": round(stats["mean_firing_rate_hz"], 6),
            "population_fano": round(stats["population_fano"], 6),
            "mean_isi_cv": round(stats["mean_isi_cv"], 6),
            "refractory_violation_fraction": round(stats["refractory_violation_fraction"], 6),
            "burst_spike_fraction": round(stats["burst_spike_fraction"], 6),
        },
    }


# Metrics compared for the overall fidelity score, with the scale used to
# normalise their relative divergence. Rate/count metrics use symmetric relative
# error; Fano/CV use it too since they are positive and O(1)-O(100).
_COMPARE_KEYS = (
    "mean_firing_rate_hz",
    "log_rate_std",
    "population_fano",
    "mean_isi_cv",
    "burst_rate_hz",
    "burst_spike_fraction",
)


def _symmetric_rel_error(a: float, b: float) -> float:
    denom = abs(a) + abs(b)
    if denom <= 1e-12:
        return 0.0
    return abs(a - b) / denom  # in [0, 1]


def compare_statistics(
    real_stats: dict[str, float],
    synthetic_stats: dict[str, float],
    *,
    keys: tuple[str, ...] = _COMPARE_KEYS,
) -> dict[str, object]:
    """Compare real vs synthetic statistics.

    Returns per-metric symmetric relative error (0 = identical, 1 = maximally
    different) and an overall ``fidelity_score`` = 1 - mean(divergence), so
    higher is better and 1.0 is a perfect distributional match on these metrics.
    """
    divergences: dict[str, float] = {}
    for key in keys:
        divergences[key] = _symmetric_rel_error(
            float(real_stats.get(key, 0.0)),
            float(synthetic_stats.get(key, 0.0)),
        )
    mean_div = float(np.mean(list(divergences.values()))) if divergences else 0.0
    return {
        "per_metric_divergence": divergences,
        "mean_divergence": mean_div,
        "fidelity_score": float(max(0.0, 1.0 - mean_div)),
        "real": {k: float(real_stats.get(k, 0.0)) for k in keys},
        "synthetic": {k: float(synthetic_stats.get(k, 0.0)) for k in keys},
    }


def _aggregate_stats(paths: list[Path], config: SpikeStatConfig | None) -> dict[str, float]:
    """Mean of per-recording statistics across a set of recordings."""
    per = [statistics_from_recording(p, config=config) for p in paths]
    if not per:
        raise ValueError("no recordings to aggregate")
    keys = set().union(*[s.keys() for s in per])
    return {k: float(np.mean([s.get(k, 0.0) for s in per])) for k in keys}


def _collect_hdf5(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_dir():
        out: list[Path] = []
        for suffix in (".h5", ".hdf5", ".hdf"):
            out.extend(sorted(root.rglob(f"*{suffix}")))
        return out
    return [root]


def fidelity_report(
    real: str | Path,
    synthetic: str | Path,
    *,
    config: SpikeStatConfig | None = None,
) -> dict[str, object]:
    """Build a synthetic-vs-real fidelity report over files or directories."""
    real_paths = _collect_hdf5(real)
    syn_paths = _collect_hdf5(synthetic)
    if not real_paths:
        raise FileNotFoundError(f"no HDF5 recordings under {real}")
    if not syn_paths:
        raise FileNotFoundError(f"no HDF5 recordings under {synthetic}")
    real_stats = _aggregate_stats(real_paths, config)
    syn_stats = _aggregate_stats(syn_paths, config)
    comparison = compare_statistics(real_stats, syn_stats)
    comparison["n_real_recordings"] = len(real_paths)
    comparison["n_synthetic_recordings"] = len(syn_paths)
    comparison["report_schema"] = "cl1_synthetic_fidelity_report_v1"
    comparison["real_full_stats"] = real_stats
    comparison["synthetic_full_stats"] = syn_stats
    return comparison


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Compare synthetic vs real CL1 spike-train statistics."
    )
    parser.add_argument("--real", required=True, help="Real HDF5 file or directory.")
    parser.add_argument("--synthetic", required=True, help="Synthetic HDF5 file or directory.")
    parser.add_argument("--out", help="Optional path to write the JSON report.")
    args = parser.parse_args(argv)

    report = fidelity_report(args.real, args.synthetic)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
