"""Biologically-grounded spike-train dynamics for synthetic CL1 recordings.

The legacy synthetic path (``synthetic._poisson_spikes``) emits homogeneous
Poisson spikes: every channel is an independent constant-rate source. Real
neuronal cultures on an MEA do not look like that. Two structural facts dominate
extracellular MEA recordings from human/iPSC or rodent cultures and are exactly
what a model of wetware must learn:

1. **Network bursts.** Spontaneous activity is organised into synchronised
   population events — most active channels fire together in a short window,
   separated by comparatively quiet inter-burst intervals. The population spike
   count is therefore strongly over-dispersed (Fano factor well above 1), not
   Poisson (Fano ~ 1). See Wagenaar et al. 2006 (*BMC Neurosci*); Chiappalone
   et al. 2006 (*Brain Res*).

2. **Single-unit refractoriness and rate heterogeneity.** Each unit has an
   absolute refractory period (~1-3 ms) that no two spikes may violate, and
   firing rates across units are heavy-tailed / approximately log-normal
   (Buzsaki & Mizuseki 2014, *Nat Rev Neurosci*).

This module produces spike trains with those properties as pure NumPy functions
(no I/O), so they are unit-testable in isolation and can be dropped into the
existing HDF5 writer. It intentionally does not model waveform shape or raw
voltage — the native CL1 event stream is (timestamp, channel), matching
``hdf5_schema.write_recording``.

All randomness flows through an explicit ``numpy.random.Generator`` for
reproducibility, mirroring the rest of ``cl1_data_framework``.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib

import numpy as np

# Hardware ground/reference channels are never signal sources (see channel
# contract in the trainer: RESERVED = {0, 4, 7, 56, 63}).
RESERVED_CHANNELS = frozenset({0, 4, 7, 56, 63})

# Absolute refractory floor enforced per unit, in milliseconds. Spikes closer
# than this on the same channel are physically impossible and are removed.
DEFAULT_REFRACTORY_MS = 2.0


@dataclass(frozen=True)
class NetworkBurstModel:
    """Parameters of a spontaneously-bursting MEA culture.

    Defaults sit in the middle of the ranges reported for active dissociated
    cultures. Every field has interpretable units so the model can be sanity
    checked against a real recording's measured statistics.
    """

    # Network burst timing (population-synchronised events).
    burst_rate_hz: float = 0.12            # ~1 burst every 8 s
    burst_rate_cv: float = 0.6             # inter-burst-interval dispersion (gamma)
    burst_duration_ms: float = 220.0       # mean burst envelope width
    burst_duration_cv: float = 0.35

    # Recruitment: what fraction of active channels join a given burst, and how
    # many spikes a recruited channel contributes to it.
    participation_mean: float = 0.55
    participation_cv: float = 0.3
    spikes_per_channel_per_burst: float = 6.0
    spikes_per_burst_cv: float = 0.7

    # Tonic (inter-burst) background firing per channel.
    tonic_hz_mean: float = 0.08
    tonic_rate_sigma: float = 0.9          # log-normal spread of per-unit rate

    # Fraction of channels that are effectively silent (dead / not plated).
    silent_channel_fraction: float = 0.25

    refractory_ms: float = DEFAULT_REFRACTORY_MS

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def model_from_profile(machine_id: str, seed: int = 0) -> NetworkBurstModel:
    """Deterministically derive a plausible burst model from a machine id.

    Gives every synthetic 'machine' its own stable dynamical fingerprint, the
    same way ``synthetic.machine_profile`` gives it a firing/noise fingerprint.
    """
    digest = hashlib.sha256(f"burst:{machine_id}:{int(seed)}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big") % (2**32))
    return NetworkBurstModel(
        burst_rate_hz=float(rng.uniform(0.05, 0.30)),
        burst_rate_cv=float(rng.uniform(0.4, 0.9)),
        burst_duration_ms=float(rng.uniform(120.0, 360.0)),
        participation_mean=float(rng.uniform(0.40, 0.75)),
        spikes_per_channel_per_burst=float(rng.uniform(3.0, 10.0)),
        tonic_hz_mean=float(rng.uniform(0.03, 0.15)),
        tonic_rate_sigma=float(rng.uniform(0.7, 1.1)),
        silent_channel_fraction=float(rng.uniform(0.10, 0.35)),
    )


def _gamma_from_mean_cv(mean: float, cv: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw positive values with a target mean and coefficient of variation."""
    mean = max(float(mean), 1e-9)
    cv = max(float(cv), 1e-3)
    shape = 1.0 / (cv * cv)
    scale = mean / shape
    return rng.gamma(shape, scale, size=size)


def _per_unit_rates(
    channel_count: int,
    model: NetworkBurstModel,
    rng: np.random.Generator,
) -> np.ndarray:
    """Log-normal tonic rate per channel; reserved & silent channels get 0."""
    mu = np.log(max(model.tonic_hz_mean, 1e-6))
    rates = rng.lognormal(mean=mu, sigma=model.tonic_rate_sigma, size=channel_count)
    # Silence a random subset of non-reserved channels.
    eligible = np.array([c for c in range(channel_count) if c not in RESERVED_CHANNELS])
    n_silent = int(round(model.silent_channel_fraction * eligible.size))
    if n_silent > 0:
        silent = rng.choice(eligible, size=n_silent, replace=False)
        rates[silent] = 0.0
    for c in RESERVED_CHANNELS:
        if c < channel_count:
            rates[c] = 0.0
    return rates


def _enforce_refractory(
    ts_frames: np.ndarray,
    ch: np.ndarray,
    refractory_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop within-channel spikes closer than the refractory period.

    Vectorised per channel: sort by time, keep a spike only if it is at least
    ``refractory_frames`` after the previously kept spike on that channel.
    """
    if ts_frames.size == 0 or refractory_frames <= 0:
        return ts_frames, ch
    order = np.lexsort((ts_frames, ch))
    ts_s = ts_frames[order]
    ch_s = ch[order]
    keep = np.ones(ts_s.size, dtype=bool)
    # Walk once; reset the "last kept" clock at each channel boundary.
    last_ch = -1
    last_t = 0
    for i in range(ts_s.size):
        c = ch_s[i]
        t = ts_s[i]
        if c != last_ch:
            last_ch = c
            last_t = t
            continue
        if t - last_t < refractory_frames:
            keep[i] = False
        else:
            last_t = t
    ts_k = ts_s[keep]
    ch_k = ch_s[keep]
    resort = np.argsort(ts_k, kind="stable")
    return ts_k[resort], ch_k[resort]


def simulate_network_bursts(
    *,
    duration_s: float,
    fps: float,
    channel_count: int,
    model: NetworkBurstModel,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate spontaneous MEA activity: network bursts + tonic background.

    Returns ``(timestamps_frames, channels)`` sorted by time, dtype int64/int16,
    ready for ``hdf5_schema.write_recording``. Refractoriness is enforced across
    the combined (burst + tonic) train.
    """
    duration_s = float(duration_s)
    fps = float(fps)
    n_frames = int(duration_s * fps)
    if n_frames <= 1:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int16)

    rates = _per_unit_rates(channel_count, model, rng)
    active_channels = np.nonzero(rates > 0)[0]

    ts_list: list[np.ndarray] = []
    ch_list: list[np.ndarray] = []

    # --- Tonic background: per-channel homogeneous Poisson at its own rate. ---
    for c in active_channels:
        n = rng.poisson(rates[c] * duration_s)
        if n > 0:
            t = rng.integers(0, n_frames, size=int(n))
            ts_list.append(t.astype(np.int64))
            ch_list.append(np.full(int(n), c, dtype=np.int16))

    # --- Network bursts: gamma-renewal onsets, synchronous recruitment. ---
    onsets: list[float] = []
    t = 0.0
    mean_ibi = 1.0 / max(model.burst_rate_hz, 1e-6)
    # Pre-draw a generous number of inter-burst intervals.
    n_draw = max(4, int(duration_s * model.burst_rate_hz * 3) + 8)
    ibis = _gamma_from_mean_cv(mean_ibi, model.burst_rate_cv, n_draw, rng)
    for gap in ibis:
        t += float(gap)
        if t >= duration_s:
            break
        onsets.append(t)

    for onset_s in onsets:
        dur_ms = float(_gamma_from_mean_cv(model.burst_duration_ms, model.burst_duration_cv, 1, rng)[0])
        dur_frames = max(1, int(dur_ms * 1e-3 * fps))
        onset_frame = int(onset_s * fps)
        # Which channels participate this burst.
        if active_channels.size == 0:
            continue
        part_frac = float(np.clip(
            _gamma_from_mean_cv(model.participation_mean, model.participation_cv, 1, rng)[0],
            0.05, 1.0,
        ))
        n_part = max(1, int(round(part_frac * active_channels.size)))
        participants = rng.choice(active_channels, size=n_part, replace=False)
        for c in participants:
            n_sp = int(_gamma_from_mean_cv(
                model.spikes_per_channel_per_burst, model.spikes_per_burst_cv, 1, rng
            )[0])
            if n_sp <= 0:
                continue
            # Within-burst timing: front-loaded (exponential decay from onset).
            offs = rng.exponential(dur_frames / 3.0, size=n_sp)
            offs = np.clip(offs, 0, dur_frames).astype(np.int64)
            t_abs = onset_frame + offs
            t_abs = t_abs[t_abs < n_frames]
            if t_abs.size:
                ts_list.append(t_abs.astype(np.int64))
                ch_list.append(np.full(t_abs.size, c, dtype=np.int16))

    if not ts_list:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int16)

    ts = np.concatenate(ts_list)
    ch = np.concatenate(ch_list)
    refractory_frames = int(round(model.refractory_ms * 1e-3 * fps))
    ts, ch = _enforce_refractory(ts, ch, refractory_frames)
    return ts, ch


def evoked_response_spikes(
    *,
    stim_frame: int,
    readout_channel: int,
    fps: float,
    effect_rate_hz: float,
    response_window_s: float,
    effect_direction: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-component evoked response on a readout channel.

    Real electrically-evoked responses in culture have an **early direct**
    component (a few ms post-stim, tightly locked) and a slower **polysynaptic**
    component (tens of ms, network-mediated). The legacy generator used a single
    uniform bump. For ``suppression`` templates the caller removes spontaneous
    spikes instead; here we only synthesise the excitatory drive that a positive
    ``effect_direction`` implies.

    Returns ``(timestamps_frames, channels)``; empty for suppression.
    """
    if effect_direction == "suppression":
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int16)

    window_frames = max(1, int(response_window_s * fps))
    expected = max(0.25, effect_rate_hz * response_window_s)
    # Split drive between an early direct volley and a polysynaptic tail.
    early_n = rng.poisson(0.4 * expected)
    late_n = rng.poisson(0.6 * expected)

    ts_parts: list[np.ndarray] = []
    if early_n > 0:
        # Direct: 2-8 ms, tight.
        early = stim_frame + rng.normal(0.005 * fps, 0.0015 * fps, size=int(early_n))
        ts_parts.append(early)
    if late_n > 0:
        # Polysynaptic: gamma-shaped, peaks ~30-60 ms, spread across the window.
        late = stim_frame + _gamma_from_mean_cv(0.05 * fps, 0.6, int(late_n), rng)
        ts_parts.append(late)

    if not ts_parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int16)
    ts = np.concatenate(ts_parts)
    ts = np.clip(ts, stim_frame + 1, stim_frame + window_frames - 1).astype(np.int64)
    ch = np.full(ts.size, int(readout_channel), dtype=np.int16)
    return ts, ch
