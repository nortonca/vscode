"""Peri-stimulus response analysis with significance testing, per recording.

This promotes the session-scratch ``peristim.py`` / ``sigtest.py`` analysis (the
code that produced the only defensible result in the CL1-2544-144 live report:
a tonic network suppression of -9.9 %, permutation p = 0.0047) into a first-class,
tested framework module. The point is that a *data-collection pipeline* should not
depend on a human running an ad-hoc notebook to find out whether a recording
carries signal: every stim recording should self-report its evoked effect, with a
p-value, so curation can rank by scientific yield rather than by lane alone.

Two effects are tested, exactly as in the live report:

- **Tonic modulation.** Network firing in 1 s bins, baseline epoch vs during-scan
  epoch, compared with a label-permutation test. This is the robust, defensible
  measure of whether repeated stimulation shifts the network's operating rate.
- **Phasic evoked response.** Per-burst pre/post windows about each stim-burst
  onset, with the aggregate (post - pre) difference tested against a
  surrogate-onset null (random onsets within the stim epoch). This controls for
  the fact that a bursty culture produces post>pre differences by chance; in the
  live report the phasic bump did *not* survive this control (p = 0.12) and was
  correctly downgraded to "suggestive only".

Nothing here relabels data or invents an effect: a null result returns a null
result. The reader operates on the native HDF5 schema (``/spikes``, ``/stim``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


STIM_RESPONSE_SCHEMA = "cl1_stim_response_v1"


@dataclass(frozen=True)
class PeriStimConfig:
    """Analysis windows and test settings. Defaults match the live-report scripts."""

    bin_ms: float = 1000.0                # tonic bin width (1 s)
    burst_gap_ms: float = 500.0           # inter-pulse gap that starts a new burst
    pre_window_ms: tuple[float, float] = (-500.0, -100.0)   # phasic pre window
    post_window_ms: tuple[float, float] = (100.0, 500.0)    # phasic post window (100 ms clears artifact)
    baseline_epoch_s: tuple[float, float] | None = None     # None -> [0, first_stim)
    n_permutations: int = 3000
    n_surrogates: int = 3000
    seed: int = 0


def _load_spikes_stim(path: str | Path) -> dict[str, Any]:
    """Read spike timestamps/channels, stim onset timestamps, and fps from HDF5."""
    import h5py  # type: ignore

    with h5py.File(path, "r") as h5:
        fps = float(h5.attrs.get("frames_per_second", 25000.0))
        st = np.asarray(h5["spikes/timestamps"][:], dtype=np.int64) if "spikes/timestamps" in h5 else np.empty(0, np.int64)
        # stim timestamps live under /stim/timestamps (native) — tolerate absence.
        if "stim/timestamps" in h5:
            stim_ts = np.asarray(h5["stim/timestamps"][:], dtype=np.int64)
        else:
            stim_ts = np.empty(0, np.int64)
    return {"fps": fps, "spike_ts": st, "stim_ts": stim_ts}


def _burst_onsets(stim_ts: np.ndarray, fps: float, gap_ms: float) -> np.ndarray:
    """Collapse a train of stim pulse timestamps into per-burst onset timestamps.

    A new burst starts wherever the gap to the previous pulse exceeds ``gap_ms``.
    """
    if stim_ts.size == 0:
        return np.empty(0, np.int64)
    stim_ts = np.sort(stim_ts)
    gap_frames = gap_ms * 1e-3 * fps
    starts = [stim_ts[0]]
    for prev, cur in zip(stim_ts[:-1], stim_ts[1:]):
        if (cur - prev) > gap_frames:
            starts.append(cur)
    return np.asarray(starts, dtype=np.int64)


def _rate_in_window(spike_ts: np.ndarray, lo: int, hi: int, fps: float) -> float:
    """Network firing rate (Hz) over [lo, hi) frames."""
    if hi <= lo:
        return float("nan")
    n = int(np.count_nonzero((spike_ts >= lo) & (spike_ts < hi)))
    return n / ((hi - lo) / fps)


def _binned_rates(spike_ts: np.ndarray, lo: int, hi: int, fps: float, bin_ms: float) -> np.ndarray:
    """Network firing rate per fixed-width bin over [lo, hi)."""
    if hi <= lo:
        return np.empty(0, dtype=float)
    bin_frames = max(1, int(round(bin_ms * 1e-3 * fps)))
    edges = np.arange(lo, hi + bin_frames, bin_frames)
    counts, _ = np.histogram(spike_ts, bins=edges)
    return counts / (bin_frames / fps)


def _permutation_p(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_perm: int) -> float:
    """Two-sided permutation p-value on the difference of means of two rate samples."""
    if a.size == 0 or b.size == 0:
        return float("nan")
    obs = abs(float(a.mean()) - float(b.mean()))
    pooled = np.concatenate([a, b])
    na = a.size
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(float(pooled[:na].mean()) - float(pooled[na:].mean())) >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def analyze_stim_response(path: str | Path, *, config: PeriStimConfig = PeriStimConfig()) -> dict[str, Any]:
    """Peri-stimulus tonic + phasic analysis with significance tests for one recording.

    Returns a JSON-serializable record. For a non-stim recording (no stim pulses)
    the record is marked ``is_stim_assay=False`` and effect fields are null.
    """
    data = _load_spikes_stim(path)
    fps = data["fps"]
    spike_ts = data["spike_ts"]
    stim_ts = data["stim_ts"]
    rng = np.random.default_rng(config.seed)

    onsets = _burst_onsets(stim_ts, fps, config.burst_gap_ms)
    record: dict[str, Any] = {
        "schema": STIM_RESPONSE_SCHEMA,
        "source": str(path),
        "fps": fps,
        "is_stim_assay": bool(stim_ts.size > 0),
        "n_stim_pulses": int(stim_ts.size),
        "n_bursts": int(onsets.size),
    }
    if stim_ts.size == 0 or spike_ts.size == 0:
        record.update({"tonic": None, "phasic": None})
        return record

    stim_start = int(stim_ts.min())
    stim_end = int(stim_ts.max())
    rec_end = int(spike_ts.max())

    # ---- Tonic modulation: baseline epoch vs stim epoch, permutation test ----
    if config.baseline_epoch_s is not None:
        b_lo = int(config.baseline_epoch_s[0] * fps)
        b_hi = int(config.baseline_epoch_s[1] * fps)
    else:
        b_lo, b_hi = int(spike_ts.min()), stim_start
    base_bins = _binned_rates(spike_ts, b_lo, b_hi, fps, config.bin_ms)
    stim_bins = _binned_rates(spike_ts, stim_start, min(stim_end, rec_end), fps, config.bin_ms)
    base_mean = float(base_bins.mean()) if base_bins.size else float("nan")
    stim_mean = float(stim_bins.mean()) if stim_bins.size else float("nan")
    tonic_p = _permutation_p(base_bins, stim_bins, rng, config.n_permutations)
    pct = ((stim_mean - base_mean) / base_mean * 100.0) if base_mean else float("nan")
    record["tonic"] = {
        "baseline_rate_hz": round(base_mean, 4),
        "stim_epoch_rate_hz": round(stim_mean, 4),
        "pct_change": round(pct, 4),
        "direction": "suppression" if pct < 0 else "excitation",
        "permutation_p": round(tonic_p, 5),
        "n_baseline_bins": int(base_bins.size),
        "n_stim_bins": int(stim_bins.size),
        "significant_05": bool(np.isfinite(tonic_p) and tonic_p < 0.05),
    }

    # ---- Phasic evoked response: per-burst pre/post vs surrogate-onset null ----
    pre_lo, pre_hi = (np.array(config.pre_window_ms) * 1e-3 * fps).astype(int)
    post_lo, post_hi = (np.array(config.post_window_ms) * 1e-3 * fps).astype(int)

    def aggregate_diff(onset_frames: np.ndarray) -> float:
        diffs = []
        for o in onset_frames:
            pre = _rate_in_window(spike_ts, o + pre_lo, o + pre_hi, fps)
            post = _rate_in_window(spike_ts, o + post_lo, o + post_hi, fps)
            if np.isfinite(pre) and np.isfinite(post):
                diffs.append(post - pre)
        return float(np.mean(diffs)) if diffs else float("nan")

    obs_diff = aggregate_diff(onsets)
    # surrogate onsets: uniformly random within the stim epoch, same count
    epoch_lo = stim_start + post_lo  # keep windows in-bounds
    epoch_hi = max(epoch_lo + 1, stim_end - post_hi)
    surr = np.empty(config.n_surrogates, dtype=float)
    for i in range(config.n_surrogates):
        fake = rng.integers(epoch_lo, epoch_hi, size=onsets.size)
        surr[i] = aggregate_diff(fake)
    surr = surr[np.isfinite(surr)]
    if surr.size and np.isfinite(obs_diff):
        phasic_p = (np.count_nonzero(np.abs(surr) >= abs(obs_diff)) + 1) / (surr.size + 1)
    else:
        phasic_p = float("nan")
    record["phasic"] = {
        "pre_window_ms": list(config.pre_window_ms),
        "post_window_ms": list(config.post_window_ms),
        "mean_post_minus_pre_hz": round(obs_diff, 4),
        "surrogate_p": round(float(phasic_p), 5),
        "n_bursts_used": int(onsets.size),
        "significant_05": bool(np.isfinite(phasic_p) and phasic_p < 0.05),
    }

    # ---- headline scientific-yield summary ----
    record["yield"] = {
        "has_significant_tonic": record["tonic"]["significant_05"],
        "has_significant_phasic": record["phasic"]["significant_05"],
        "carries_signal": bool(record["tonic"]["significant_05"] or record["phasic"]["significant_05"]),
    }
    return record


def stim_response_report(paths: list[str | Path], *, config: PeriStimConfig = PeriStimConfig()) -> dict[str, Any]:
    """Analyze a set of recordings; aggregate how many carry significant signal."""
    records = [analyze_stim_response(p, config=config) for p in paths]
    stim = [r for r in records if r["is_stim_assay"]]
    with_signal = [r for r in stim if r.get("yield", {}).get("carries_signal")]
    return {
        "schema": STIM_RESPONSE_SCHEMA,
        "n_recordings": len(records),
        "n_stim_assays": len(stim),
        "n_carrying_signal": len(with_signal),
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Peri-stimulus response analysis with significance tests.")
    ap.add_argument("recordings", nargs="+", help="HDF5 recording paths")
    ap.add_argument("--out", default=None, help="write JSON report here")
    ap.add_argument("--bin-ms", type=float, default=PeriStimConfig.bin_ms)
    ap.add_argument("--permutations", type=int, default=PeriStimConfig.n_permutations)
    ap.add_argument("--seed", type=int, default=PeriStimConfig.seed)
    args = ap.parse_args(argv)
    cfg = PeriStimConfig(bin_ms=args.bin_ms, n_permutations=args.permutations, seed=args.seed)
    report = stim_response_report(args.recordings, config=cfg)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
