"""Fit a compact generative model from an assured CL1 corpus.

This turns the real recordings pulled down from COS into PARAMETERS -- per-channel
baseline rates, a network-burst rate, and a stimulation-response map -- so the
simulator can DYNAMICALLY generate activity and respond to arbitrary stimulation
patterns, grounded in the real data, instead of replaying it verbatim.

The model is honestly synthetic: it is fit from real spikes but produces
model-generated activity, never real spikes. The stim-response map is measured
from the real stim assays (post-stim minus pre-stim rate per readout channel), so
"stimulate channel X" excites/suppresses the channels the real culture actually
did -- the point of a dynamic simulation over a fixed replay.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .preprocess import load_events

MODEL_SCHEMA = "cl1_generative_model_v1"


def _fps(attrs: dict[str, Any]) -> float:
    return float(attrs.get("frames_per_second", attrs.get("sampling_frequency", 25_000)) or 25_000)


def _counts(channels: np.ndarray, channel_count: int) -> np.ndarray:
    valid = channels[(channels >= 0) & (channels < channel_count)]
    return np.bincount(valid, minlength=channel_count)[:channel_count].astype(np.float64)


def fit_model(
    sources: Iterable[str | Path],
    *,
    channel_count: int = 64,
    bin_ms: float = 20.0,
    pre_ms: float = 150.0,
    post_ms: float = 250.0,
    response_min_abs_hz: float = 0.4,
    burst_sigma: float = 2.5,
) -> dict[str, Any]:
    """Fit ``cl1_generative_model_v1`` params from native-HDF5 recordings."""
    sources = [str(s) for s in sources]
    counts = np.zeros(channel_count)
    total_dur = 0.0
    burst_events = 0
    stim_pre: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(channel_count))
    stim_post: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(channel_count))
    stim_n: dict[int, int] = defaultdict(int)

    for src in sources:
        events = load_events(src)
        fps = _fps(events["attrs"])
        ts = np.asarray(events["spikes"]["timestamps"], dtype=np.int64)
        ch = np.asarray(events["spikes"]["channels"], dtype=np.int64)
        if len(ts) == 0:
            continue
        base = int(ts.min())
        dur = (int(ts.max()) - base + 1) / fps
        total_dur += dur
        counts += _counts(ch, channel_count)

        # network bursts: population spikes per bin, count synchronous events
        binf = max(1, int(bin_ms / 1000.0 * fps))
        rel = (ts - base) // binf
        pop = np.bincount(rel.astype(np.int64))
        if pop.size:
            thr = pop.mean() + burst_sigma * (pop.std() or 1.0)
            burst_events += int(np.count_nonzero(pop > thr))

        # stimulation response: post-stim minus pre-stim counts per readout channel
        sts = np.asarray(events["stim"]["timestamps"], dtype=np.int64)
        sch = np.asarray(events["stim"]["channels"], dtype=np.int64)
        pref = max(1, int(pre_ms / 1000.0 * fps))
        postf = max(1, int(post_ms / 1000.0 * fps))
        for i in range(len(sts)):
            st = int(sts[i])
            sc = int(sch[i]) if i < len(sch) else -1
            if sc < 0:
                continue
            stim_pre[sc] += _counts(ch[(ts >= st - pref) & (ts < st)], channel_count)
            stim_post[sc] += _counts(ch[(ts > st) & (ts <= st + postf)], channel_count)
            stim_n[sc] += 1

    total_dur = max(1e-6, total_dur)
    base_rate = counts / total_dur
    post_win_s = post_ms / 1000.0
    pre_scale = post_ms / pre_ms

    response: dict[str, list[list[float]]] = {}
    for sc, n in stim_n.items():
        if n <= 0:
            continue
        evoked_hz = (stim_post[sc] - stim_pre[sc] * pre_scale) / n / post_win_s
        rows = [[int(c), round(float(evoked_hz[c]), 3)] for c in range(channel_count) if abs(evoked_hz[c]) >= response_min_abs_hz]
        rows.sort(key=lambda r: -abs(r[1]))
        if rows:
            response[str(int(sc))] = rows[:20]

    active = [c for c in range(channel_count) if base_rate[c] > 0.2]
    return {
        "schema": MODEL_SCHEMA,
        "provenance": "synthetic_model_fit_from_real_cos",
        "channel_count": int(channel_count),
        "source_count": len(sources),
        "total_duration_s": round(total_dur, 2),
        "base_rate_hz": [round(float(x), 4) for x in base_rate],
        "active_channels": active,
        "active_channel_count": len(active),
        "burst_rate_hz": round(burst_events / total_dur, 4),
        "burst_gain": 6.0,
        "stim_channels_characterized": sorted(int(k) for k in response),
        "stim_response": response,
    }


def fit_from_manifest(manifest: str | Path, **kwargs: Any) -> dict[str, Any]:
    from .data_assurance import assured_source_paths

    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    return fit_model(assured_source_paths(data), **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit a generative CL1 model from an assured corpus.")
    parser.add_argument("--manifest", help="assured corpus manifest (cl1_assured_corpus_v1).")
    parser.add_argument("sources", nargs="*", help="or explicit HDF5 files/dirs.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.manifest:
        model = fit_from_manifest(args.manifest)
    else:
        from .data_assurance import _expand_sources

        model = fit_model(_expand_sources(args.sources))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in model.items() if k not in {"base_rate_hz", "stim_response"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
