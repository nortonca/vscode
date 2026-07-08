"""Synthetic native-HDF5 CL1 data generation.

Synthetic data is useful for SDK/customer integration tests and scale-out model
development, but it is never real device evidence. The schema marks it as
``provenance=synthetic_generated`` and ``synthetic=True``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .hdf5_schema import RecordingMeta, SYNTHETIC_PROVENANCE, write_recording
from .spike_dynamics import (
    NetworkBurstModel,
    evoked_response_spikes,
    model_from_profile,
    simulate_network_bursts,
)

SIGNAL_INDEX_SCHEMA = "cl1_watsonx_high_quality_signal_index_csv_v1"
HIGH_PRIORITY_LEVELS = {"high": 3, "medium": 2, "candidate": 1}

# Spontaneous-activity model selector.
#   "network_burst" (default) : biologically-grounded bursting culture
#   "poisson"                 : legacy homogeneous Poisson (back-compat)
DEFAULT_SPONTANEOUS_MODEL = "network_burst"


def _spontaneous_spikes(
    *,
    dynamics: str,
    duration_s: float,
    fps: float,
    channel_count: int,
    baseline_hz_per_channel: float,
    machine_id: str,
    seed: int,
    rng: np.random.Generator,
    burst_model: "NetworkBurstModel | None" = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate spontaneous background spikes under the selected model.

    Returns (timestamps_frames, channels, dynamics_meta). ``dynamics_meta`` is a
    small JSON-safe dict describing the model, stored on the recording so the
    generative assumptions travel with the data.
    """
    if str(dynamics) == "poisson":
        ts, ch = _poisson_spikes(
            duration_s=duration_s,
            fps=fps,
            channel_count=channel_count,
            baseline_hz_per_channel=baseline_hz_per_channel,
            rng=rng,
        )
        return ts, ch, {"spontaneous_model": "poisson",
                        "baseline_hz_per_channel": float(baseline_hz_per_channel)}

    model = burst_model or model_from_profile(machine_id, seed)
    ts, ch = simulate_network_bursts(
        duration_s=duration_s,
        fps=fps,
        channel_count=channel_count,
        model=model,
        rng=rng,
    )
    meta = {"spontaneous_model": "network_burst"}
    meta.update({f"burst_{k}": v for k, v in model.as_dict().items()})
    return ts, ch, meta


@dataclass(frozen=True)
class SignalTemplate:
    """One driver/readout candidate from the watsonx high-quality signal index."""

    recording_s3_uri: str
    filename: str
    device_id: str
    experiment_id: str
    provenance: str
    recording_mode: str
    protocol: str
    stim_channel: int
    readout_channel: int
    effect_direction: str
    observation_count: int
    significant_count: int
    high_quality_count: int
    reliability: float
    best_q_value: float
    best_p_value: float
    mean_delta_rate_hz: float
    median_delta_rate_hz: float
    max_abs_delta_rate_hz: float
    mean_log2_fold_change: float
    training_priority: str
    synthetic_template_eligible: bool
    detector_role: str
    source_analysis_method: str
    exported_at_utc: str

    def source_manifest(self) -> dict[str, object]:
        data = asdict(self)
        data["template_source_schema"] = SIGNAL_INDEX_SCHEMA
        return data


def _float_value(value: object, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        parsed = float(value)  # type: ignore[arg-type]
        if not np.isfinite(parsed):
            return default
        return parsed
    except (TypeError, ValueError):
        return default


def _int_value(value: object, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _csv_paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        candidates = [Path(paths)]
    else:
        candidates = [Path(path) for path in paths]

    out: list[Path] = []
    for path in candidates:
        if path.is_dir():
            out.extend(sorted(path.rglob("*.csv")))
        else:
            out.append(path)
    return out


def _template_from_row(row: dict[str, str]) -> SignalTemplate:
    return SignalTemplate(
        recording_s3_uri=row.get("recording_s3_uri", ""),
        filename=row.get("filename", ""),
        device_id=row.get("device_id", ""),
        experiment_id=row.get("experiment_id", ""),
        provenance=row.get("provenance", ""),
        recording_mode=row.get("recording_mode", ""),
        protocol=row.get("protocol", ""),
        stim_channel=_int_value(row.get("stim_channel"), -1),
        readout_channel=_int_value(row.get("readout_channel"), -1),
        effect_direction=(row.get("effect_direction") or "").strip().lower(),
        observation_count=_int_value(row.get("observation_count")),
        significant_count=_int_value(row.get("significant_count")),
        high_quality_count=_int_value(row.get("high_quality_count")),
        reliability=_float_value(row.get("reliability")),
        best_q_value=_float_value(row.get("best_q_value"), 1.0),
        best_p_value=_float_value(row.get("best_p_value"), 1.0),
        mean_delta_rate_hz=_float_value(row.get("mean_delta_rate_hz")),
        median_delta_rate_hz=_float_value(row.get("median_delta_rate_hz")),
        max_abs_delta_rate_hz=_float_value(row.get("max_abs_delta_rate_hz")),
        mean_log2_fold_change=_float_value(row.get("mean_log2_fold_change")),
        training_priority=(row.get("training_priority") or "candidate").strip().lower(),
        synthetic_template_eligible=_truthy(row.get("synthetic_template_eligible")),
        detector_role=row.get("detector_role", ""),
        source_analysis_method=row.get("source_analysis_method", ""),
        exported_at_utc=row.get("exported_at_utc", ""),
    )


def load_signal_templates(
    signal_index_csv: str | Path | Iterable[str | Path],
    *,
    allowed_priorities: Iterable[str] = ("high", "medium"),
    require_eligible: bool = True,
    require_real_source: bool = True,
    max_templates: int | None = None,
) -> list[SignalTemplate]:
    """Load synthetic templates from high-quality signal-index CSV sidecars.

    The input is expected to be the watsonx `high_quality_signal_index` table or
    one or more CSV files from that table. Only source metadata is used; this
    function never reads real spike samples from the source recordings.
    """
    priorities = {str(priority).strip().lower() for priority in allowed_priorities}
    templates: list[SignalTemplate] = []
    for csv_path in _csv_paths(signal_index_csv):
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                template = _template_from_row(row)
                if template.stim_channel < 0 or template.readout_channel < 0:
                    continue
                if template.stim_channel == template.readout_channel:
                    continue
                if priorities and template.training_priority not in priorities:
                    continue
                if require_eligible and not template.synthetic_template_eligible:
                    continue
                if require_real_source and template.provenance != "real_recording":
                    continue
                templates.append(template)

    templates.sort(
        key=lambda item: (
            -HIGH_PRIORITY_LEVELS.get(item.training_priority, 0),
            -item.reliability,
            item.best_q_value,
            -item.max_abs_delta_rate_hz,
            item.stim_channel,
            item.readout_channel,
        )
    )
    if max_templates is not None:
        templates = templates[: max(0, int(max_templates))]
    if not templates:
        raise ValueError("no eligible high-quality signal templates found")
    return templates


def machine_profile(machine_id: str, seed: int = 0) -> dict[str, float]:
    digest = hashlib.sha256(f"{machine_id}:{int(seed)}".encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:8], "big") % (2**32)
    rng = np.random.default_rng(rng_seed)
    return {
        "baseline_hz_per_channel": float(rng.uniform(0.04, 0.22)),
        "detector_gain": float(rng.uniform(0.4, 1.5)),
        "drift_per_min": float(rng.uniform(-0.02, 0.02)),
        "noise_uv": float(rng.uniform(2.0, 8.0)),
    }


def _poisson_spikes(
    *,
    duration_s: float,
    fps: float,
    channel_count: int,
    baseline_hz_per_channel: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    timestamps: list[int] = []
    channels: list[int] = []
    for ch in range(int(channel_count)):
        n = rng.poisson(float(duration_s) * float(baseline_hz_per_channel))
        if n <= 0:
            continue
        ts = rng.integers(0, int(duration_s * fps), size=n)
        timestamps.extend(int(x) for x in ts)
        channels.extend([ch] * int(n))
    order = np.argsort(timestamps)
    return np.asarray(timestamps, dtype=np.int64)[order], np.asarray(channels, dtype=np.int16)[order]


def _channel_pair(template: SignalTemplate, channel_count: int) -> tuple[int, int]:
    stim_channel = int(template.stim_channel) % int(channel_count)
    readout_channel = int(template.readout_channel) % int(channel_count)
    if stim_channel == readout_channel:
        readout_channel = (readout_channel + 1) % int(channel_count)
    return stim_channel, readout_channel


def _template_effect_rate_hz(template: SignalTemplate, profile: dict[str, float]) -> float:
    raw = abs(template.mean_delta_rate_hz) or abs(template.median_delta_rate_hz) or abs(template.max_abs_delta_rate_hz)
    priority_boost = 1.0 + 0.15 * HIGH_PRIORITY_LEVELS.get(template.training_priority, 1)
    reliability = max(0.25, min(1.5, template.reliability or 0.5))
    rate = max(0.25, raw) * float(profile["detector_gain"]) * priority_boost * reliability
    return float(min(35.0, max(0.25, rate)))


def _append_spikes(
    spike_ts: np.ndarray,
    spike_ch: np.ndarray,
    extra_ts: list[int],
    extra_ch: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    if not extra_ts:
        return spike_ts, spike_ch
    spike_ts = np.concatenate([spike_ts, np.asarray(extra_ts, dtype=np.int64)])
    spike_ch = np.concatenate([spike_ch, np.asarray(extra_ch, dtype=np.int16)])
    order = np.argsort(spike_ts)
    return spike_ts[order], spike_ch[order]


def generate_synthetic_recording(
    path: str | Path,
    *,
    device_id: str = "synthetic-cl1",
    machine_id: str = "synthetic-machine-000",
    experiment_id: str = "synthetic_wgp_generalization",
    recording_mode: str = "resting",
    duration_s: float = 10.0,
    frames_per_second: float = 25_000.0,
    channel_count: int = 64,
    seed: int = 0,
    store_frames: bool = False,
    overwrite: bool = False,
    dynamics: str = DEFAULT_SPONTANEOUS_MODEL,
) -> Path:
    """Generate one synthetic native-HDF5 recording.

    ``recording_mode='wgp_scan'`` adds low-amplitude 3-pulse stim events on a
    round-robin channel schedule and detector-channel extra spikes; ``resting``
    emits only spontaneous spikes.

    ``dynamics`` selects the spontaneous-activity model: ``"network_burst"``
    (default) produces a biologically-grounded bursting culture with
    refractoriness and log-normal per-unit rates; ``"poisson"`` restores the
    legacy homogeneous-Poisson background for backward compatibility.
    """
    rng = np.random.default_rng(int(seed))
    profile = machine_profile(machine_id, seed)
    spike_ts, spike_ch, dynamics_meta = _spontaneous_spikes(
        dynamics=dynamics,
        duration_s=duration_s,
        fps=frames_per_second,
        channel_count=channel_count,
        baseline_hz_per_channel=profile["baseline_hz_per_channel"],
        machine_id=machine_id,
        seed=seed,
        rng=rng,
    )
    stim_events = {"timestamps": [], "channels": [], "amplitude_uA": [], "frequency_hz": [], "phase_us": [], "burst_n": []}
    protocol_events: list[dict] = []

    if recording_mode in {"wgp_scan", "open_loop", "closed_loop"}:
        stim_channels = [ch for ch in range(channel_count) if ch not in {0, 4, 7, 56, 63}]
        n_stims = max(1, min(len(stim_channels), int(duration_s // 0.75)))
        stim_ts = np.linspace(int(0.5 * frames_per_second), int(max(0.6, duration_s - 0.2) * frames_per_second), n_stims).astype(np.int64)
        detector = min(21, channel_count - 1)
        extra_ts: list[int] = []
        extra_ch: list[int] = []
        for i, ts in enumerate(stim_ts):
            ch = int(stim_channels[i % len(stim_channels)])
            amp = 0.25
            stim_events["timestamps"].append(int(ts))
            stim_events["channels"].append(ch)
            stim_events["amplitude_uA"].append(amp)
            stim_events["frequency_hz"].append(40.0)
            stim_events["phase_us"].append(160)
            stim_events["burst_n"].append(3)
            protocol_events.append({
                "event": "stim_probe",
                "timestamp": int(ts),
                "stim_channel": ch,
                "amplitude_uA": amp,
                "frequency_hz": 40.0,
                "wgp_method": "3-pulse low-dose probe with readout-only detector",
            })
            n_extra = rng.poisson(profile["detector_gain"])
            if n_extra:
                extra_ts.extend((ts + rng.integers(5, int(0.5 * frames_per_second), size=n_extra)).tolist())
                extra_ch.extend([detector] * int(n_extra))
        if extra_ts:
            spike_ts = np.concatenate([spike_ts, np.asarray(extra_ts, dtype=np.int64)])
            spike_ch = np.concatenate([spike_ch, np.asarray(extra_ch, dtype=np.int16)])
            order = np.argsort(spike_ts)
            spike_ts, spike_ch = spike_ts[order], spike_ch[order]

    frames = None
    if store_frames:
        n_frames = int(duration_s * frames_per_second)
        frames = rng.normal(0.0, profile["noise_uv"], size=(n_frames, channel_count)).astype(np.int16)

    meta = RecordingMeta(
        device_id=device_id,
        machine_id=machine_id,
        experiment_id=experiment_id,
        provenance=SYNTHETIC_PROVENANCE,
        recording_mode=recording_mode,
        protocol="wgp_master_v2_synthetic",
        frames_per_second=frames_per_second,
        channel_count=channel_count,
        synthetic=True,
        generator="cl1_data_framework.synthetic.generate_synthetic_recording",
    )
    rest_epochs = [{"start_frame": 0, "end_frame": int(duration_s * frames_per_second), "label": "synthetic_rest"}]
    return write_recording(
        path,
        meta=meta,
        frames=frames,
        spike_timestamps=spike_ts,
        spike_channels=spike_ch,
        stim_events=stim_events,
        rest_epochs=rest_epochs,
        protocol_events=protocol_events,
        extra_attrs={
            "machine_profile_json": profile,
            "spontaneous_model": dynamics_meta.get("spontaneous_model", "poisson"),
            "spike_dynamics_json": dynamics_meta,
        },
        overwrite=overwrite,
    )


def generate_synthetic_from_signal_index(
    path: str | Path,
    signal_index_csv: str | Path | Iterable[str | Path],
    *,
    device_id: str = "synthetic-cl1",
    machine_id: str = "synthetic-template-machine-000",
    experiment_id: str = "synthetic_signal_template",
    duration_s: float = 30.0,
    frames_per_second: float = 25_000.0,
    channel_count: int = 64,
    seed: int = 0,
    max_templates: int | None = 64,
    allowed_priorities: Iterable[str] = ("high", "medium"),
    require_eligible: bool = True,
    store_frames: bool = False,
    overwrite: bool = False,
    dynamics: str = DEFAULT_SPONTANEOUS_MODEL,
) -> Path:
    """Generate synthetic native HDF5 conditioned on real signal-index rows.

    The output contains no copied real samples. It uses only the public
    stim/readout/effect summaries from the high-quality signal index to shape
    synthetic event timing and response rates.

    ``dynamics`` selects the spontaneous background model (``"network_burst"``
    default, or ``"poisson"`` for the legacy path). Evoked responses on readout
    channels use a two-component (direct + polysynaptic) profile regardless of
    the background model.
    """
    if channel_count < 2:
        raise ValueError("channel_count must be at least 2")
    templates = load_signal_templates(
        signal_index_csv,
        allowed_priorities=allowed_priorities,
        require_eligible=require_eligible,
        require_real_source=True,
        max_templates=max_templates,
    )
    rng = np.random.default_rng(int(seed))
    profile = machine_profile(machine_id, seed)
    baseline_rate = max(float(profile["baseline_hz_per_channel"]), 0.08)

    inter_stim_s = 1.25
    stim_start_s = 0.75
    response_window_s = 0.75
    baseline_window_s = 0.5
    available_slots = max(1, int((max(float(duration_s), 2.0) - stim_start_s - response_window_s) // inter_stim_s))

    weighted_templates: list[SignalTemplate] = []
    for template in templates:
        repeats = HIGH_PRIORITY_LEVELS.get(template.training_priority, 1)
        weighted_templates.extend([template] * repeats)
    if not weighted_templates:
        weighted_templates = templates[:]
    if len(weighted_templates) < available_slots:
        cycles = int(np.ceil(available_slots / len(weighted_templates)))
        weighted_templates = (weighted_templates * cycles)[:available_slots]
    else:
        weighted_templates = weighted_templates[:available_slots]

    duration_s = max(float(duration_s), stim_start_s + inter_stim_s * len(weighted_templates) + response_window_s)
    burst_model = model_from_profile(machine_id, seed)
    if str(dynamics) != "poisson":
        # Keep the template-conditioned tonic floor honest by aligning the burst
        # model's tonic rate to the requested baseline.
        burst_model = NetworkBurstModel(
            **{**burst_model.as_dict(), "tonic_hz_mean": baseline_rate}
        )
    spike_ts, spike_ch, dynamics_meta = _spontaneous_spikes(
        dynamics=dynamics,
        duration_s=duration_s,
        fps=frames_per_second,
        channel_count=channel_count,
        baseline_hz_per_channel=baseline_rate,
        machine_id=machine_id,
        seed=seed,
        rng=rng,
        burst_model=burst_model,
    )
    stim_events = {"timestamps": [], "channels": [], "amplitude_uA": [], "frequency_hz": [], "phase_us": [], "burst_n": []}
    protocol_events: list[dict[str, object]] = []
    extra_ts: list[int] = []
    extra_ch: list[int] = []
    suppression_windows: list[tuple[int, int, int, float]] = []

    response_frames = max(1, int(round(response_window_s * frames_per_second)))
    baseline_frames = max(1, int(round(baseline_window_s * frames_per_second)))
    for index, template in enumerate(weighted_templates):
        ts = int(round((stim_start_s + index * inter_stim_s) * frames_per_second))
        stim_channel, readout_channel = _channel_pair(template, channel_count)
        effect_rate_hz = _template_effect_rate_hz(template, profile)
        expected_spikes = max(0.25, effect_rate_hz * response_window_s)

        stim_events["timestamps"].append(ts)
        stim_events["channels"].append(stim_channel)
        stim_events["amplitude_uA"].append(0.25)
        stim_events["frequency_hz"].append(40.0)
        stim_events["phase_us"].append(160)
        stim_events["burst_n"].append(3)

        protocol_events.append({
            "event": "synthetic_template_probe",
            "timestamp": ts,
            "stim_channel": stim_channel,
            "readout_channel": readout_channel,
            "effect_direction": template.effect_direction,
            "amplitude_uA": 0.25,
            "frequency_hz": 40.0,
            "phase_us": 160,
            "burst_n": 3,
            "template_training_priority": template.training_priority,
            "template_reliability": template.reliability,
            "template_best_q_value": template.best_q_value,
            "source_recording_s3_uri": template.recording_s3_uri,
            "source_device_id": template.device_id,
            "source_experiment_id": template.experiment_id,
            "source_provenance": template.provenance,
            "source_template_schema": SIGNAL_INDEX_SCHEMA,
            "synthetic_note": "generated from summary statistics only; no real spike samples copied",
        })

        if template.effect_direction == "suppression":
            pre_count = max(1, int(rng.poisson(max(0.75, expected_spikes))))
            pre_start = max(0, ts - baseline_frames)
            if ts > pre_start:
                extra_ts.extend(rng.integers(pre_start, ts, size=pre_count).tolist())
                extra_ch.extend([readout_channel] * pre_count)
            suppression_fraction = min(0.95, max(0.15, effect_rate_hz / (effect_rate_hz + baseline_rate + 1e-6)))
            suppression_windows.append((readout_channel, ts, ts + response_frames, suppression_fraction))
        else:
            ev_ts, ev_ch = evoked_response_spikes(
                stim_frame=ts,
                readout_channel=readout_channel,
                fps=frames_per_second,
                effect_rate_hz=effect_rate_hz,
                response_window_s=response_window_s,
                effect_direction=template.effect_direction,
                rng=rng,
            )
            if ev_ts.size == 0:
                # Guarantee at least one readout spike so the response is
                # detectable even when both Poisson components draw zero.
                ev_ts = np.array([ts + 1 + int(rng.integers(1, response_frames))], dtype=np.int64)
                ev_ch = np.array([readout_channel], dtype=np.int16)
            extra_ts.extend(int(x) for x in ev_ts.tolist())
            extra_ch.extend(int(c) for c in ev_ch.tolist())

    spike_ts, spike_ch = _append_spikes(spike_ts, spike_ch, extra_ts, extra_ch)
    for readout_channel, start, stop, fraction in suppression_windows:
        if spike_ts.size == 0:
            continue
        in_window = (spike_ch == int(readout_channel)) & (spike_ts >= int(start)) & (spike_ts < int(stop))
        random_keep = rng.random(spike_ts.shape[0]) >= float(fraction)
        keep = (~in_window) | random_keep
        spike_ts, spike_ch = spike_ts[keep], spike_ch[keep]

    frames = None
    if store_frames:
        n_frames = int(duration_s * frames_per_second)
        frames = rng.normal(0.0, profile["noise_uv"], size=(n_frames, channel_count)).astype(np.int16)

    template_manifest = [template.source_manifest() for template in templates]
    meta = RecordingMeta(
        device_id=device_id,
        machine_id=machine_id,
        experiment_id=experiment_id,
        provenance=SYNTHETIC_PROVENANCE,
        recording_mode="synthetic_wgp_signal_template",
        protocol="wgp_master_v2_signal_template_synthetic",
        frames_per_second=frames_per_second,
        channel_count=channel_count,
        synthetic=True,
        generator="cl1_data_framework.synthetic.generate_synthetic_from_signal_index",
    )
    rest_epochs = [{"start_frame": 0, "end_frame": int(duration_s * frames_per_second), "label": "synthetic_rest"}]
    return write_recording(
        path,
        meta=meta,
        frames=frames,
        spike_timestamps=spike_ts,
        spike_channels=spike_ch,
        stim_events=stim_events,
        rest_epochs=rest_epochs,
        protocol_events=protocol_events,
        extra_attrs={
            "duration_seconds": float(duration_s),
            "machine_profile_json": profile,
            "synthetic_template_source": "high_quality_signal_index",
            "synthetic_template_source_schema": SIGNAL_INDEX_SCHEMA,
            "synthetic_template_count": len(templates),
            "synthetic_event_count": len(weighted_templates),
            "synthetic_template_manifest_json": template_manifest,
            "template_provenance": "derived_from_real_signal_index_summary_without_real_samples",
            "guideline_version": "wgp_wetware_guidelines_v2.2",
            "health_gate": "not_applicable_synthetic",
            "wgp_pre_stim_s": baseline_window_s,
            "wgp_post_stim_s": response_window_s,
            "spontaneous_model": dynamics_meta.get("spontaneous_model", "poisson"),
            "spike_dynamics_json": dynamics_meta,
            "evoked_response_model": "two_component_direct_polysynaptic",
        },
        overwrite=overwrite,
    )


def generate_fleet(
    out_dir: str | Path,
    *,
    n_machines: int = 3,
    recordings_per_machine: int = 2,
    seed: int = 0,
) -> list[Path]:
    out_dir = Path(out_dir)
    paths: list[Path] = []
    for m in range(int(n_machines)):
        machine_id = f"synthetic-machine-{m:03d}"
        for r in range(int(recordings_per_machine)):
            mode = "wgp_scan" if r % 2 else "resting"
            path = out_dir / machine_id / f"{mode}_{r:03d}.h5"
            paths.append(generate_synthetic_recording(
                path,
                machine_id=machine_id,
                recording_mode=mode,
                seed=seed + 1000 * m + r,
                overwrite=True,
            ))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate explicit-provenance synthetic CL1 native HDF5.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fleet = subparsers.add_parser("fleet", help="Generate a simple multi-machine synthetic fleet.")
    fleet.add_argument("out_dir")
    fleet.add_argument("--machines", type=int, default=3)
    fleet.add_argument("--recordings-per-machine", type=int, default=2)
    fleet.add_argument("--seed", type=int, default=0)

    templated = subparsers.add_parser("from-signal-index", help="Generate synthetic HDF5 from signal-index CSV templates.")
    templated.add_argument("signal_index_csv", nargs="+")
    templated.add_argument("--out", required=True)
    templated.add_argument("--machine-id", default="synthetic-template-machine-000")
    templated.add_argument("--experiment-id", default="synthetic_signal_template")
    templated.add_argument("--duration-s", type=float, default=30.0)
    templated.add_argument("--fps", type=float, default=25_000.0)
    templated.add_argument("--channels", type=int, default=64)
    templated.add_argument("--seed", type=int, default=0)
    templated.add_argument("--max-templates", type=int, default=64)
    templated.add_argument("--include-candidate", action="store_true")
    templated.add_argument("--allow-ineligible", action="store_true")
    templated.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "fleet":
        paths = generate_fleet(
            args.out_dir,
            n_machines=args.machines,
            recordings_per_machine=args.recordings_per_machine,
            seed=args.seed,
        )
        print(json.dumps({"generated": [str(path) for path in paths]}, indent=2))
        return 0

    priorities = ("high", "medium", "candidate") if args.include_candidate else ("high", "medium")
    path = generate_synthetic_from_signal_index(
        args.out,
        args.signal_index_csv,
        machine_id=args.machine_id,
        experiment_id=args.experiment_id,
        duration_s=args.duration_s,
        frames_per_second=args.fps,
        channel_count=args.channels,
        seed=args.seed,
        max_templates=args.max_templates,
        allowed_priorities=priorities,
        require_eligible=not args.allow_ineligible,
        overwrite=args.overwrite,
    )
    print(json.dumps({"generated": str(path)}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
