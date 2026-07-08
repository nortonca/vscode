"""Explicit WGP/BioLLM-compliant native-HDF5 assay recorder."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from cl1_data_framework.assay_policy import (
    AssayPolicy,
    DEFAULT_POLICY_PATH,
    assay_allowed,
    effective_assay_cadence,
    load_policy_state,
    policy_from_state,
    record_adaptive_wgp_result,
    record_assay,
    record_rest_health,
    save_policy_state,
    select_adaptive_wgp_channels,
)

DEFAULT_DEVICE_ID = "cl1-2544-149"
DEFAULT_OUT_DIR = "/data/recordings"
RESERVED_CHANNELS = {0, 4, 7, 56, 63}
DEFAULT_TICK_RATE_HZ = 200.0
DEFAULT_PRE_STIM_S = 0.5
DEFAULT_BASELINE_S = 1200.0
DEFAULT_RECOVERY_S = 120.0
GUIDELINE_VERSION = "wgp_wetware_guidelines_v2.2"
ULTIMATE_CHANNEL_SCAN_PROTOCOL = "ultimate_assay_channel_scan_v011_health_gated"
HARD_MAX_CURRENT_UA = 1.5
HARD_FORBIDDEN_FREQ_HZ = 100.0
ABS_MAX_FREQ_HZ = 200.0
MAX_CHARGE_NC_PER_PHASE = 0.24
PASSIVE_FATIGUE_RATIO = 0.5
PASSIVE_HYPEREXCITABLE_RATIO = 3.0
SUSTAINED_ACTIVE_CHANNEL_HALT_RATIO = 0.8


def _parse_channels(value: str, channel_count: int) -> list[int]:
    if value.strip().lower() in {"all", "all_nonreserved", "nonreserved"}:
        channels = [c for c in range(channel_count) if c not in RESERVED_CHANNELS]
    elif value.strip():
        channels = [int(x) for x in value.replace(",", " ").split()]
    else:
        channels = [c for c in range(channel_count) if c not in RESERVED_CHANNELS]
    bad = [c for c in channels if c in RESERVED_CHANNELS or c < 0 or c >= channel_count]
    if bad:
        raise ValueError(f"channels include reserved/out-of-range entries: {bad}")
    return channels


def _interleave_channels(channels: list[int], stride: int) -> list[int]:
    """Spatially spread probe order using the UltimateAssay stride method."""
    ordered_channels = list(channels)
    if not ordered_channels:
        return []
    stride = int(stride)
    if stride <= 0:
        raise ValueError(f"scan stride must be positive, got {stride}")
    count = len(ordered_channels)
    visited: list[int] = []
    seen: set[int] = set()
    index = 0
    for _ in range(count):
        channel = ordered_channels[index]
        if channel in seen:
            raise ValueError(f"scan stride {stride} does not visit all {count} channels exactly once")
        visited.append(channel)
        seen.add(channel)
        index = (index + stride) % count
    return visited


def _charge_nC_per_phase(amplitude_uA: float, phase_us: int) -> float:
    return float(amplitude_uA) * float(phase_us) / 1000.0


def _validate_wgp_safety(
    *,
    amplitude_uA: float,
    frequency_hz: float,
    phase_us: int,
    burst_n: int,
    post_stim_s: float,
    inter_stim_s: float,
) -> dict[str, Any]:
    if amplitude_uA <= 0:
        raise ValueError(f"stim current must be positive, got {amplitude_uA} uA")
    if frequency_hz <= 0:
        raise ValueError(f"stim frequency must be positive, got {frequency_hz} Hz")
    if phase_us <= 0:
        raise ValueError(f"stim phase duration must be positive, got {phase_us} us")
    if post_stim_s < 0 or inter_stim_s < 0:
        raise ValueError("post/inter-stim windows must be non-negative")
    if amplitude_uA > HARD_MAX_CURRENT_UA:
        raise ValueError(f"stim current {amplitude_uA} uA exceeds WGP hard ceiling {HARD_MAX_CURRENT_UA} uA")
    if frequency_hz >= HARD_FORBIDDEN_FREQ_HZ:
        raise ValueError(f"stim frequency {frequency_hz} Hz is at/above WGP forbidden line {HARD_FORBIDDEN_FREQ_HZ} Hz")
    if frequency_hz > ABS_MAX_FREQ_HZ:
        raise ValueError(f"stim frequency {frequency_hz} Hz exceeds absolute hardware governor {ABS_MAX_FREQ_HZ} Hz")
    if burst_n < 1:
        raise ValueError(f"burst_n must be >= 1, got {burst_n}")
    if frequency_hz > 0 and (1000.0 / float(frequency_hz)) < 5.0:
        raise ValueError(f"stim interval {1000.0 / float(frequency_hz):.3f} ms violates WGP 5 ms lock")
    charge = _charge_nC_per_phase(amplitude_uA, phase_us)
    if charge > MAX_CHARGE_NC_PER_PHASE:
        raise ValueError(f"charge {charge:.4f} nC/phase exceeds WGP ceiling {MAX_CHARGE_NC_PER_PHASE} nC/phase")
    if frequency_hz > 40.0 and (float(post_stim_s) + float(inter_stim_s)) < 0.4:
        raise ValueError("WGP high-frequency burst duty cycle requires at least 400 ms silence after stimulation")
    return {
        "guideline_version": GUIDELINE_VERSION,
        "amplitude_uA": float(amplitude_uA),
        "frequency_hz": float(frequency_hz),
        "phase_us": int(phase_us),
        "burst_n": int(burst_n),
        "charge_nC_per_phase": charge,
        "min_effective_dose_preferred_uA": 0.25,
        "forbidden_frequency_hz": HARD_FORBIDDEN_FREQ_HZ,
        "absolute_max_frequency_hz": ABS_MAX_FREQ_HZ,
        "clean_window_health_gate": True,
        "baseline_subtracted_analysis_required": True,
        "measured_recovery_gate": True,
        "default_passive_recovery_s": DEFAULT_RECOVERY_S,
        "passive_fatigue_sfr_ratio": PASSIVE_FATIGUE_RATIO,
        "passive_hyperexcitable_sfr_ratio": PASSIVE_HYPEREXCITABLE_RATIO,
        "sustained_active_channel_halt_ratio": SUSTAINED_ACTIVE_CHANNEL_HALT_RATIO,
        "reserved_channels_excluded": sorted(RESERVED_CHANNELS),
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _stim_to_dict(stim: Any, *, tick_iteration: int | None = None) -> dict[str, Any]:
    out = {
        "timestamp": int(getattr(stim, "timestamp", -1)),
        "channel": int(getattr(stim, "channel", -1)),
    }
    if tick_iteration is not None:
        out["tick_iteration"] = int(tick_iteration)
    return out


def _count_hdf5_stims(path: Path) -> tuple[int, dict[int, int]]:
    import h5py  # type: ignore

    with h5py.File(path, "r") as h5:
        if "stims" not in h5:
            return 0, {}
        stims = h5["stims"]
        total = int(stims.shape[0])
        names = stims.dtype.names or ()
        if "channel" not in names or total == 0:
            return total, {}
        counts: dict[int, int] = {}
        for channel in stims["channel"][:]:
            ch = int(channel)
            counts[ch] = counts.get(ch, 0) + 1
        return total, counts


def _adaptive_density_scale(state: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    health = state.get("health", {})
    ratio_raw = health.get("resting_sfr_ratio")
    active_raw = health.get("active_channel_ratio")
    ratio = float(ratio_raw) if ratio_raw is not None else None
    active_ratio = float(active_raw) if active_raw is not None else None
    scale = 1.0
    reasons: list[str] = []
    if ratio is not None:
        if ratio < 0.7 or ratio > 2.0:
            scale = min(scale, 0.5)
            reasons.append("passive_sfr_ratio_marginal")
        elif ratio < 0.85 or ratio > 1.5:
            scale = min(scale, 0.75)
            reasons.append("passive_sfr_ratio_watch")
    if active_ratio is not None:
        if active_ratio < 0.9:
            scale = min(scale, 0.5)
            reasons.append("active_channel_ratio_watch")
        elif active_ratio < 0.95:
            scale = min(scale, 0.75)
            reasons.append("active_channel_ratio_soft_watch")
    return scale, {
        "scale": scale,
        "resting_sfr_ratio": ratio,
        "active_channel_ratio": active_ratio,
        "reasons": reasons or ["clean_full_density"],
        "rule": "reduce_load_when_passive_health_is_marginal_inside_hard_gate",
    }


def _stamp_metadata(path: Path, attrs: dict, protocol_events: list[dict], stim_audit: dict[str, Any]) -> None:
    import h5py  # type: ignore

    with h5py.File(path, "r+") as h5:
        for key, value in attrs.items():
            h5.attrs[key] = value
        h5.attrs["schema"] = "cortical_labs_native_hdf5"
        h5.attrs["protocol_events_json"] = json.dumps(protocol_events, sort_keys=True, separators=(",", ":"))
        h5.attrs["stim_delivery_audit_json"] = json.dumps(stim_audit, sort_keys=True, separators=(",", ":"))


def _collect_passive_baseline(neurons: Any, *, duration_s: float, tick_rate_hz: float) -> dict[str, Any]:
    spike_count = 0
    stim_count = 0
    for tick in neurons.loop(
        ticks_per_second=float(tick_rate_hz),
        stop_after_seconds=float(duration_s),
        jitter_tolerance_frames=20,
    ):
        analysis = getattr(tick, "analysis", None)
        spike_count += len(getattr(analysis, "spikes", []) or [])
        stim_count += len(getattr(analysis, "stims", []) or [])
    return {
        "duration_s": float(duration_s),
        "spike_count": int(spike_count),
        "unexpected_stim_count": int(stim_count),
    }


def passive_recovery_summary(
    baseline: dict[str, Any],
    recovery: dict[str, Any],
    *,
    channel_count: int,
) -> dict[str, Any]:
    """Summarize a passive-only recovery gate after stimulation.

    The wetware guideline treats immediate post-stim suppression as a response,
    not fatigue. This function is for a later clean passive window after the
    probe block, so its ratio can safely update future assay gating.
    """
    channels = max(1, int(channel_count))
    baseline_duration = float(baseline.get("duration_s") or 0.0)
    recovery_duration = float(recovery.get("duration_s") or 0.0)
    baseline_sfr = (
        float(baseline.get("spike_count") or 0.0) / baseline_duration / channels
        if baseline_duration > 0
        else 0.0
    )
    recovery_sfr = (
        float(recovery.get("spike_count") or 0.0) / recovery_duration / channels
        if recovery_duration > 0
        else 0.0
    )
    if baseline_sfr <= 0:
        ratio = None
        status = "unscored_no_baseline_spikes"
    else:
        ratio = recovery_sfr / baseline_sfr
        if ratio >= PASSIVE_HYPEREXCITABLE_RATIO:
            status = "hyperexcitable_halt_future_stim"
        elif ratio < PASSIVE_FATIGUE_RATIO:
            status = "fatigued_extend_rest"
        else:
            status = "recovered_clean_window"
    return {
        "baseline_sfr_hz_per_channel": baseline_sfr,
        "recovery_sfr_hz_per_channel": recovery_sfr,
        "recovery_sfr_ratio": ratio,
        "recovery_status": status,
        "health_gate": "passive_recovery_clean_window",
        "guideline_version": GUIDELINE_VERSION,
    }


def _run_probe_loop(
    *,
    cl: Any,
    neurons: Any,
    channel: int,
    cycle: int,
    amplitude_uA: float,
    frequency_hz: float,
    phase_us: int,
    burst_n: int,
    tick_rate_hz: float,
    pre_stim_s: float,
    post_stim_s: float,
    event_name: str = "wgp_probe",
) -> dict[str, Any]:
    pre_ticks = max(1, int(round(float(pre_stim_s) * float(tick_rate_hz))))
    post_ticks = max(1, int(round(float(post_stim_s) * float(tick_rate_hz))))
    total_ticks = pre_ticks + post_ticks + 2
    stim_design = cl.StimDesign(int(phase_us), -float(amplitude_uA), int(phase_us), float(amplitude_uA))
    burst_design = cl.BurstDesign(int(burst_n), float(frequency_hz))
    channel_set = cl.ChannelSet(int(channel))
    live_stims: list[dict[str, Any]] = []
    pre_spikes = 0
    post_spikes = 0
    pre_counts: dict[int, int] = {}
    post_counts: dict[int, int] = {}
    requested = False
    request_timestamp = None

    for tick in neurons.loop(
        ticks_per_second=float(tick_rate_hz),
        stop_after_ticks=total_ticks,
        jitter_tolerance_frames=20,
    ):
        iteration = int(getattr(tick, "iteration", 0))
        analysis = getattr(tick, "analysis", None)

        if iteration == pre_ticks and not requested:
            request_timestamp = int(neurons.timestamp()) if hasattr(neurons, "timestamp") else None
            neurons.stim(channel_set, stim_design, burst_design)
            requested = True

        spikes = getattr(analysis, "spikes", []) or []
        if iteration < pre_ticks:
            pre_spikes += len(spikes)
            for spike in spikes:
                ch = int(getattr(spike, "channel", -1))
                if ch >= 0:
                    pre_counts[ch] = pre_counts.get(ch, 0) + 1
        else:
            post_spikes += len(spikes)
            for spike in spikes:
                ch = int(getattr(spike, "channel", -1))
                if ch >= 0:
                    post_counts[ch] = post_counts.get(ch, 0) + 1

        for stim in getattr(analysis, "stims", []) or []:
            stim_record = _stim_to_dict(stim, tick_iteration=iteration)
            if stim_record["channel"] == int(channel):
                live_stims.append(stim_record)

    if not requested:
        raise RuntimeError(f"probe loop never reached stim tick for channel {channel}")

    return {
        "event": str(event_name),
        "cycle": int(cycle),
        "timestamp_wall_utc": datetime.now(timezone.utc).isoformat(),
        "stim_channel": int(channel),
        "amplitude_uA": float(amplitude_uA),
        "frequency_hz": float(frequency_hz),
        "phase_us": int(phase_us),
        "burst_n": int(burst_n),
        "tick_rate_hz": float(tick_rate_hz),
        "pre_stim_s": float(pre_stim_s),
        "post_stim_s": float(post_stim_s),
        "stim_request_device_timestamp": request_timestamp,
        "live_observed_stim_count": int(len(live_stims)),
        "live_observed_stims": live_stims,
        "pre_spike_count": int(pre_spikes),
        "post_spike_count": int(post_spikes),
        "pre_spike_count_by_channel": {str(k): int(v) for k, v in sorted(pre_counts.items())},
        "post_spike_count_by_channel": {str(k): int(v) for k, v in sorted(post_counts.items())},
        "responding_channel_count": int(sum(1 for ch, count in post_counts.items() if ch != int(channel) and count > 0)),
        "responding_by_channel": {
            str(ch): int(count)
            for ch, count in sorted(
                ((ch, count) for ch, count in post_counts.items() if ch != int(channel) and count > 0),
                key=lambda item: (-item[1], item[0]),
            )
        },
    }


def run_wgp_lite_assay(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    device_id: str = DEFAULT_DEVICE_ID,
    experiment_id: str = "wgp_health_gated",
    assay_policy_state: str | Path = DEFAULT_POLICY_PATH,
    channels: list[int] | None = None,
    channel_count: int = 64,
    recording_mode: str = "wgp_health_gated",
    protocol: str = "biollm_wgp_health_gated_v1",
    baseline_s: float = DEFAULT_BASELINE_S,
    post_stim_s: float = 1.0,
    inter_stim_s: float = 1.0,
    recovery_s: float = DEFAULT_RECOVERY_S,
    amplitude_uA: float = 0.25,
    frequency_hz: float = 40.0,
    phase_us: int = 160,
    burst_n: int = 3,
    cycles: int = 1,
    tick_rate_hz: float = DEFAULT_TICK_RATE_HZ,
    pre_stim_s: float = DEFAULT_PRE_STIM_S,
    scan_stride: int | None = None,
    mid_cycle_rest_s: float = 0.0,
    probes_per_rest: int = 0,
    cycle_recovery_s: float = 0.0,
    ultimate_assay_compatible: bool = False,
    include_raw_samples: bool = False,
    enforce_gate: bool = True,
    assay_policy: AssayPolicy | None = None,
    adaptive_channel_selection: bool = False,
    adaptive_max_channels: int = 24,
    adaptive_exploration_fraction: float = 0.25,
    adaptive_rng_seed: int | None = None,
    require_live_stim_feedback: bool = False,
    channel_evidence_ledger: str | Path | None = None,
    mark_done: bool = True,
) -> Path:
    """Run an explicit low-dose WGP-lite assay under native CL recording.

    This is intentionally separate from passive collection. It uses the WGP/BioLLM
    minimum-dose pattern: biphasic 160 us phases, 0.25 uA, 40 Hz, 3 pulses,
    never stimulating hardware-reserved electrodes. Detector/readout inference is
    left to downstream analysis over the captured native spike/stim streams.
    """
    import cl  # type: ignore

    started = datetime.now(timezone.utc)
    safety = _validate_wgp_safety(
        amplitude_uA=float(amplitude_uA),
        frequency_hz=float(frequency_hz),
        phase_us=int(phase_us),
        burst_n=int(burst_n),
        post_stim_s=float(post_stim_s),
        inter_stim_s=float(inter_stim_s),
    )
    state = load_policy_state(assay_policy_state)
    active_policy = assay_policy or policy_from_state(state)
    state["policy"] = asdict(active_policy)
    save_policy_state(state, assay_policy_state)
    if enforce_gate:
        ok, reason = assay_allowed(state=state, policy=active_policy, at=started)
        if not ok:
            raise RuntimeError(f"WGP/BioLLM assay blocked by health/cadence gate: {reason}")
    cadence = effective_assay_cadence(state, active_policy)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cycles = max(1, int(cycles))
    density_scale: dict[str, Any] = {
        "scale": 1.0,
        "reasons": ["fixed_density"],
        "rule": "adaptive_channel_selection_disabled",
    }
    if adaptive_channel_selection:
        scale, density_scale = _adaptive_density_scale(state)
        adaptive_max_channels = max(1, int(float(adaptive_max_channels) * scale))
        cycles = max(1, int(float(cycles) * scale))
    candidate_channels = channels or [c for c in range(channel_count) if c not in RESERVED_CHANNELS]
    candidate_channels = _parse_channels(" ".join(str(c) for c in candidate_channels), channel_count)
    adaptive_decision: dict[str, Any] | None = None
    if adaptive_channel_selection:
        channels, adaptive_decision = select_adaptive_wgp_channels(
            state,
            candidates=candidate_channels,
            max_channels=int(adaptive_max_channels),
            exploration_fraction=float(adaptive_exploration_fraction),
            at=started,
            rng_seed=adaptive_rng_seed,
        )
        if not channels:
            raise RuntimeError("WGP/BioLLM assay blocked by adaptive channel gate: no eligible stimulation channels")
        save_policy_state(state, assay_policy_state)
    else:
        channels = candidate_channels
    if scan_stride is not None:
        channels = _interleave_channels(list(channels), int(scan_stride))
    protocol_events: list[dict] = []
    expected_stims = cycles * len(channels) * int(burst_n)
    attrs = {
        "provenance": "real_recording",
        "device_id": device_id,
        "machine_id": device_id,
        "experiment_id": experiment_id,
        "recording_mode": str(recording_mode),
        "protocol": str(protocol),
        "capture_timestamp": started.isoformat(),
        "collector": "cl1_data_framework.device.native_assay",
        "wgp_amplitude_uA": float(amplitude_uA),
        "wgp_frequency_hz": float(frequency_hz),
        "wgp_phase_us": int(phase_us),
        "wgp_burst_n": int(burst_n),
        "wgp_cycles": int(cycles),
        "wgp_channels": json.dumps(channels),
        "wgp_candidate_channels": json.dumps(candidate_channels),
        "wgp_scan_stride": int(scan_stride) if scan_stride is not None else "",
        "wgp_mid_cycle_rest_s": float(mid_cycle_rest_s),
        "wgp_probes_per_rest": int(probes_per_rest),
        "wgp_cycle_recovery_s": float(cycle_recovery_s),
        "ultimate_assay_compatible": bool(ultimate_assay_compatible),
        "ultimate_assay_source": "wgp-share-master/UltimateAssay/01_channel_scan.py" if ultimate_assay_compatible else "",
        "wgp_adaptive_channel_selection": bool(adaptive_channel_selection),
        "wgp_adaptive_selected_channels": json.dumps(channels) if adaptive_channel_selection else "",
        "wgp_adaptive_candidate_count": int(len(candidate_channels)) if adaptive_channel_selection else "",
        "wgp_adaptive_max_channels": int(adaptive_max_channels) if adaptive_channel_selection else "",
        "wgp_adaptive_exploration_fraction": float(adaptive_exploration_fraction) if adaptive_channel_selection else "",
        "wgp_adaptive_density_scale": float(density_scale.get("scale", 1.0)) if adaptive_channel_selection else "",
        "wgp_adaptive_density_json": json.dumps(density_scale, sort_keys=True, default=_json_default) if adaptive_channel_selection else "",
        "wgp_effective_cadence_json": json.dumps(cadence, sort_keys=True, default=_json_default),
        "wgp_tick_rate_hz": float(tick_rate_hz),
        "wgp_baseline_s": float(baseline_s),
        "wgp_pre_stim_s": float(pre_stim_s),
        "wgp_post_stim_s": float(post_stim_s),
        "wgp_inter_stim_s": float(inter_stim_s),
        "wgp_recovery_s": float(recovery_s),
        "wgp_expected_stim_events": int(expected_stims),
        "guideline_version": GUIDELINE_VERSION,
        "wgp_safety_envelope_json": json.dumps(safety, sort_keys=True, default=_json_default),
        "wgp_adaptive_policy_json": json.dumps(adaptive_decision or {}, sort_keys=True, default=_json_default),
        "health_gate": "clean_window_passive_only",
        "baseline_subtracted_analysis_required": True,
        "safety_note": "explicit low-dose WGP/BioLLM health-gated assay; reserved electrodes excluded",
    }
    if ultimate_assay_compatible:
        attrs["safety_note"] = (
            "UltimateAssay-compatible channel scan wrapped in WGP clean-window health gates; "
            "reserved electrodes excluded"
        )
    suffix = f"{experiment_id}_{started.strftime('%Y%m%dT%H%M%SZ')}"

    with cl.open() as neurons:
        system_attrs = cl.get_system_attributes() if hasattr(cl, "get_system_attributes") else {}
        attrs["cl_system_attributes_json"] = json.dumps(system_attrs, sort_keys=True, default=_json_default)
        attrs["cl_system_id"] = system_attrs.get("system_id", "")
        attrs["cl_chip_id"] = system_attrs.get("chip_id", "")
        attrs["cl_cell_batch_id"] = system_attrs.get("cell_batch_id", "")
        attrs["cl_project_id"] = system_attrs.get("project_id", "")
        attrs["cl_hostname"] = system_attrs.get("hostname", "")
        attrs["real_device_binding"] = "cl-api-hardware" if system_attrs.get("system_id") else "unknown"
        _sys_id = str(system_attrs.get("system_id") or "").strip()
        if _sys_id:  # authoritative device identity from the SDK -> never mislabel across devices
            attrs["device_id"] = _sys_id
            attrs["machine_id"] = _sys_id
        if hasattr(cl, "is_simulator"):
            attrs["cl_is_simulator"] = bool(cl.is_simulator())
            if cl.is_simulator():
                raise RuntimeError("refusing to run WGP assay because cl.is_simulator() is True")

        recording = neurons.record(
            file_suffix=suffix,
            file_location=str(out_dir),
            attributes=attrs,
            include_spikes=True,
            include_stims=True,
            include_raw_samples=bool(include_raw_samples),
            include_data_streams=True,
        )
        baseline = _collect_passive_baseline(neurons, duration_s=float(baseline_s), tick_rate_hz=float(tick_rate_hz))
        for cycle in range(cycles):
            for index, channel in enumerate(channels):
                event = _run_probe_loop(
                    cl=cl,
                    neurons=neurons,
                    channel=int(channel),
                    cycle=int(cycle),
                    amplitude_uA=float(amplitude_uA),
                    frequency_hz=float(frequency_hz),
                    phase_us=int(phase_us),
                    burst_n=int(burst_n),
                    tick_rate_hz=float(tick_rate_hz),
                    pre_stim_s=float(pre_stim_s),
                    post_stim_s=float(post_stim_s),
                    event_name="ultimate_channel_probe" if ultimate_assay_compatible else "wgp_probe",
                )
                event["probe_index"] = int(index)
                event["probe_count"] = int(len(channels))
                protocol_events.append(event)
                if inter_stim_s > 0:
                    rest = _collect_passive_baseline(neurons, duration_s=float(inter_stim_s), tick_rate_hz=float(tick_rate_hz))
                    protocol_events.append({
                        "event": "inter_probe_passive_rest",
                        "cycle": int(cycle),
                        "after_probe_index": int(index),
                        "duration_s": float(inter_stim_s),
                        "spike_count": int(rest.get("spike_count", 0)),
                        "unexpected_stim_count": int(rest.get("unexpected_stim_count", 0)),
                    })
                if (
                    float(mid_cycle_rest_s) > 0
                    and int(probes_per_rest) > 0
                    and (index + 1) % int(probes_per_rest) == 0
                    and (index + 1) < len(channels)
                ):
                    rest = _collect_passive_baseline(
                        neurons,
                        duration_s=float(mid_cycle_rest_s),
                        tick_rate_hz=float(tick_rate_hz),
                    )
                    protocol_events.append({
                        "event": "mid_cycle_passive_rest",
                        "cycle": int(cycle),
                        "after_probe_index": int(index),
                        "duration_s": float(mid_cycle_rest_s),
                        "spike_count": int(rest.get("spike_count", 0)),
                        "unexpected_stim_count": int(rest.get("unexpected_stim_count", 0)),
                    })
            if float(cycle_recovery_s) > 0 and cycle < cycles - 1:
                rest = _collect_passive_baseline(neurons, duration_s=float(cycle_recovery_s), tick_rate_hz=float(tick_rate_hz))
                protocol_events.append({
                    "event": "cycle_passive_rest",
                    "cycle": int(cycle),
                    "duration_s": float(cycle_recovery_s),
                    "spike_count": int(rest.get("spike_count", 0)),
                    "unexpected_stim_count": int(rest.get("unexpected_stim_count", 0)),
                })
        recovery = (
            _collect_passive_baseline(neurons, duration_s=float(recovery_s), tick_rate_hz=float(tick_rate_hz))
            if float(recovery_s) > 0
            else {"duration_s": 0.0, "spike_count": 0, "unexpected_stim_count": 0}
        )
        recording.stop()
        recording.wait_until_stopped()
        path = Path(recording.file["path"])

    recovery_health = passive_recovery_summary(baseline, recovery, channel_count=channel_count)
    hdf5_stim_count, hdf5_stim_by_channel = _count_hdf5_stims(path)
    live_stim_count = sum(int(event.get("live_observed_stim_count", 0)) for event in protocol_events)
    stim_audit = {
        "expected_stim_count": int(expected_stims),
        "live_observed_stim_count": int(live_stim_count),
        "hdf5_stim_count": int(hdf5_stim_count),
        "hdf5_stim_count_by_channel": {str(k): int(v) for k, v in sorted(hdf5_stim_by_channel.items())},
        "baseline": baseline,
        "post_assay_passive_recovery": recovery,
        "passive_recovery_health": recovery_health,
        "audit_passed": int(hdf5_stim_count) >= int(expected_stims),
    }
    attrs["wgp_hdf5_stim_events"] = int(hdf5_stim_count)
    attrs["wgp_live_observed_stim_events"] = int(live_stim_count)
    attrs["wgp_baseline_spike_count"] = int(baseline.get("spike_count", 0))
    attrs["wgp_baseline_unexpected_stim_count"] = int(baseline.get("unexpected_stim_count", 0))
    attrs["wgp_recovery_spike_count"] = int(recovery.get("spike_count", 0))
    attrs["wgp_recovery_unexpected_stim_count"] = int(recovery.get("unexpected_stim_count", 0))
    attrs["wgp_recovery_sfr_ratio"] = (
        float(recovery_health["recovery_sfr_ratio"])
        if recovery_health.get("recovery_sfr_ratio") is not None
        else ""
    )
    attrs["wgp_recovery_status"] = str(recovery_health["recovery_status"])
    completed = datetime.now(timezone.utc)
    attrs["duration_seconds"] = float((completed - started).total_seconds())
    attrs["data_quality_tier"] = "real_cl_native_stim_assay"
    if hdf5_stim_count < expected_stims:
        _stamp_metadata(path, attrs, protocol_events, stim_audit)
        raise RuntimeError(f"stim delivery audit failed for {path}: expected {expected_stims}, HDF5 recorded {hdf5_stim_count}")
    if require_live_stim_feedback and live_stim_count <= 0:
        _stamp_metadata(path, attrs, protocol_events, stim_audit)
        raise RuntimeError(f"live stim feedback audit failed for {path}: no tick.analysis.stims observed")
    adaptive_update = None
    if adaptive_channel_selection:
        state = load_policy_state(assay_policy_state)
        adaptive_update = record_adaptive_wgp_result(
            state,
            protocol_events=protocol_events,
            recovery_health=recovery_health,
            path=path,
            completed_at=completed,
        )
        state["policy"] = asdict(active_policy)
        save_policy_state(state, assay_policy_state)
        attrs["wgp_adaptive_update_json"] = json.dumps(adaptive_update, sort_keys=True, default=_json_default)
    # Fold the full stim x readout per-channel matrix from this scan into the
    # durable cross-session evidence ledger (FDR-gated responder calls live in
    # cl1_data_framework.channel_evidence). This is what turns the 59-channel
    # ultimate scan from "captured but not analysed per channel online" into
    # accumulating cross-session evidence. Opt-in via channel_evidence_ledger;
    # a ledger failure must never abort a completed, safe recording.
    if channel_evidence_ledger is not None:
        try:
            from ..channel_evidence import update_ledger_file

            session_id = str(attrs.get("capture_timestamp") or path.name)
            update_ledger_file(
                channel_evidence_ledger,
                session_id=session_id,
                protocol_events=protocol_events,
            )
            attrs["wgp_channel_evidence_ledger"] = str(channel_evidence_ledger)
        except Exception as exc:  # pragma: no cover - defensive; ledger is non-critical
            attrs["wgp_channel_evidence_error"] = str(exc)
    _stamp_metadata(path, attrs, protocol_events, stim_audit)
    if mark_done:
        path.with_suffix(path.suffix + ".done").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    if recovery_health.get("recovery_sfr_ratio") is not None and float(recovery.get("duration_s") or 0.0) > 0:
        record_rest_health(
            resting_sfr_hz=float(recovery_health["recovery_sfr_hz_per_channel"]),
            baseline_sfr_hz=float(recovery_health["baseline_sfr_hz_per_channel"]),
            channel_count=int(channel_count),
            duration_s=float(recovery.get("duration_s") or 0.0),
            spike_count=int(recovery.get("spike_count") or 0),
            path=assay_policy_state,
            timestamp=completed,
        )
    record_assay(
        mode=str(recording_mode),
        path=path,
        state_path=assay_policy_state,
        started_at=started,
        completed_at=completed,
        policy=active_policy,
    )
    print(f"wrote explicit WGP/BioLLM native CL HDF5 {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run explicit WGP/BioLLM native HDF5 assay")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--device-id", default=DEFAULT_DEVICE_ID)
    parser.add_argument("--experiment-id", default="wgp_health_gated")
    parser.add_argument("--assay-policy-state", default=DEFAULT_POLICY_PATH)
    parser.add_argument("--channels", default="")
    parser.add_argument("--recording-mode", default="wgp_health_gated")
    parser.add_argument("--protocol", default="biollm_wgp_health_gated_v1")
    parser.add_argument("--baseline-s", type=float, default=DEFAULT_BASELINE_S)
    parser.add_argument("--post-stim-s", type=float, default=1.0)
    parser.add_argument("--inter-stim-s", type=float, default=1.0)
    parser.add_argument("--recovery-s", type=float, default=DEFAULT_RECOVERY_S)
    parser.add_argument("--amplitude-uA", type=float, default=0.25)
    parser.add_argument("--frequency-hz", type=float, default=40.0)
    parser.add_argument("--phase-us", type=int, default=160)
    parser.add_argument("--burst-n", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--tick-rate-hz", type=float, default=DEFAULT_TICK_RATE_HZ)
    parser.add_argument("--pre-stim-s", type=float, default=DEFAULT_PRE_STIM_S)
    parser.add_argument("--scan-stride", type=int, default=None)
    parser.add_argument("--mid-cycle-rest-s", type=float, default=0.0)
    parser.add_argument("--probes-per-rest", type=int, default=0)
    parser.add_argument("--cycle-recovery-s", type=float, default=0.0)
    parser.add_argument("--ultimate-assay-compatible", action="store_true")
    parser.add_argument("--include-raw-samples", action="store_true")
    parser.add_argument("--allow-ungated", action="store_true")
    parser.add_argument("--require-live-stim-feedback", action="store_true")
    parser.add_argument("--adaptive-channel-selection", action="store_true")
    parser.add_argument("--adaptive-max-channels", type=int, default=24)
    parser.add_argument("--adaptive-exploration-fraction", type=float, default=0.25)
    parser.add_argument("--adaptive-rng-seed", type=int, default=None)
    parser.add_argument("--policy-min-hours-between-assays", type=float, default=None)
    parser.add_argument("--policy-max-assays-per-24h", type=int, default=None)
    parser.add_argument("--policy-min-resting-sfr-ratio", type=float, default=None)
    parser.add_argument("--policy-max-resting-sfr-ratio", type=float, default=None)
    parser.add_argument("--policy-min-active-channel-ratio", type=float, default=None)
    parser.add_argument("--policy-active-channel-drop-consecutive-reads", type=int, default=None)
    parser.add_argument("--policy-max-health-age-hours", type=float, default=None)
    parser.add_argument("--policy-adaptive-cadence", action="store_true")
    parser.add_argument("--policy-adaptive-min-hours-between-assays", type=float, default=None)
    parser.add_argument("--policy-adaptive-max-assays-per-24h", type=int, default=None)
    parser.add_argument("--policy-adaptive-clean-min-resting-sfr-ratio", type=float, default=None)
    parser.add_argument("--policy-adaptive-clean-max-resting-sfr-ratio", type=float, default=None)
    parser.add_argument("--policy-adaptive-clean-min-active-channel-ratio", type=float, default=None)
    parser.add_argument("--policy-adaptive-watch-min-resting-sfr-ratio", type=float, default=None)
    parser.add_argument("--policy-adaptive-watch-max-resting-sfr-ratio", type=float, default=None)
    parser.add_argument("--policy-adaptive-watch-min-active-channel-ratio", type=float, default=None)
    args = parser.parse_args()
    state = load_policy_state(args.assay_policy_state)
    policy = policy_from_state(state)
    overrides = {}
    if args.policy_min_hours_between_assays is not None:
        overrides["min_hours_between_assays"] = args.policy_min_hours_between_assays
    if args.policy_max_assays_per_24h is not None:
        overrides["max_assays_per_24h"] = args.policy_max_assays_per_24h
    if args.policy_min_resting_sfr_ratio is not None:
        overrides["min_resting_sfr_ratio"] = args.policy_min_resting_sfr_ratio
    if args.policy_max_resting_sfr_ratio is not None:
        overrides["max_resting_sfr_ratio"] = args.policy_max_resting_sfr_ratio
    if args.policy_min_active_channel_ratio is not None:
        overrides["min_active_channel_ratio"] = args.policy_min_active_channel_ratio
    if args.policy_active_channel_drop_consecutive_reads is not None:
        overrides["active_channel_drop_consecutive_reads"] = args.policy_active_channel_drop_consecutive_reads
    if args.policy_max_health_age_hours is not None:
        overrides["max_health_age_hours"] = args.policy_max_health_age_hours
    if args.policy_adaptive_cadence:
        overrides["adaptive_cadence"] = True
    if args.policy_adaptive_min_hours_between_assays is not None:
        overrides["adaptive_min_hours_between_assays"] = args.policy_adaptive_min_hours_between_assays
    if args.policy_adaptive_max_assays_per_24h is not None:
        overrides["adaptive_max_assays_per_24h"] = args.policy_adaptive_max_assays_per_24h
    if args.policy_adaptive_clean_min_resting_sfr_ratio is not None:
        overrides["adaptive_clean_min_resting_sfr_ratio"] = args.policy_adaptive_clean_min_resting_sfr_ratio
    if args.policy_adaptive_clean_max_resting_sfr_ratio is not None:
        overrides["adaptive_clean_max_resting_sfr_ratio"] = args.policy_adaptive_clean_max_resting_sfr_ratio
    if args.policy_adaptive_clean_min_active_channel_ratio is not None:
        overrides["adaptive_clean_min_active_channel_ratio"] = args.policy_adaptive_clean_min_active_channel_ratio
    if args.policy_adaptive_watch_min_resting_sfr_ratio is not None:
        overrides["adaptive_watch_min_resting_sfr_ratio"] = args.policy_adaptive_watch_min_resting_sfr_ratio
    if args.policy_adaptive_watch_max_resting_sfr_ratio is not None:
        overrides["adaptive_watch_max_resting_sfr_ratio"] = args.policy_adaptive_watch_max_resting_sfr_ratio
    if args.policy_adaptive_watch_min_active_channel_ratio is not None:
        overrides["adaptive_watch_min_active_channel_ratio"] = args.policy_adaptive_watch_min_active_channel_ratio
    if overrides:
        policy = replace(policy, **overrides)
    channels_arg = args.channels.strip()
    adaptive_channel_selection = bool(args.adaptive_channel_selection)
    if channels_arg.lower() in {"adaptive", "thompson", "thompson_sampler"}:
        adaptive_channel_selection = True
        parsed_channels = None
    else:
        parsed_channels = _parse_channels(channels_arg, 64) if channels_arg else None
    try:
        run_wgp_lite_assay(
            out_dir=args.out_dir,
            device_id=args.device_id,
            experiment_id=args.experiment_id,
            assay_policy_state=args.assay_policy_state,
            channels=parsed_channels,
            recording_mode=args.recording_mode,
            protocol=args.protocol,
            baseline_s=args.baseline_s,
            post_stim_s=args.post_stim_s,
            inter_stim_s=args.inter_stim_s,
            recovery_s=args.recovery_s,
            amplitude_uA=args.amplitude_uA,
            frequency_hz=args.frequency_hz,
            phase_us=args.phase_us,
            burst_n=args.burst_n,
            cycles=args.cycles,
            tick_rate_hz=args.tick_rate_hz,
            pre_stim_s=args.pre_stim_s,
            scan_stride=args.scan_stride,
            mid_cycle_rest_s=args.mid_cycle_rest_s,
            probes_per_rest=args.probes_per_rest,
            cycle_recovery_s=args.cycle_recovery_s,
            ultimate_assay_compatible=args.ultimate_assay_compatible,
            include_raw_samples=args.include_raw_samples,
            enforce_gate=not args.allow_ungated,
            assay_policy=policy,
            adaptive_channel_selection=adaptive_channel_selection,
            adaptive_max_channels=args.adaptive_max_channels,
            adaptive_exploration_fraction=args.adaptive_exploration_fraction,
            adaptive_rng_seed=args.adaptive_rng_seed,
            require_live_stim_feedback=args.require_live_stim_feedback,
        )
    except RuntimeError as exc:
        if str(exc).startswith((
            "WGP/BioLLM assay blocked by health/cadence gate:",
            "WGP/BioLLM assay blocked by adaptive channel gate:",
        )):
            print(str(exc))
            return 0
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
