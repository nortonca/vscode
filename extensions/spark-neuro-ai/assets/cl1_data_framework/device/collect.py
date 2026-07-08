"""Device-side CL1 native-HDF5 collector.

Default mode collects resting data only. WGP-lite probing is available but must
be explicitly requested because it stimulates the culture.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from cl1_data_framework.assay_policy import (
    DEFAULT_POLICY_PATH,
    assay_allowed,
    load_policy_state,
    record_assay,
    record_rest_health,
)
from cl1_data_framework.hdf5_schema import RecordingMeta, write_recording

DEFAULT_DEVICE_ID = "cl1-2544-149"
DEFAULT_OUT_DIR = "/data/recordings"
RESERVED_CHANNELS = {0, 4, 7, 56, 63}


def _import_cl():
    if "bool" not in np.__dict__:
        np.bool = np.bool_
    import cl  # type: ignore
    return cl


def _read_analysis(neurons, frame_count: int):
    try:
        return neurons.read(int(frame_count), analysis=True)
    except TypeError:
        return neurons.read(int(frame_count), 0, analysis=True)


def _event_timestamp(event, fallback: int) -> int:
    return int(getattr(event, "timestamp", getattr(event, "ts", fallback)))


def _resting_sfr_hz_per_channel(spike_count: int, *, duration_s: float, channel_count: int) -> float:
    if duration_s <= 0 or channel_count <= 0:
        return 0.0
    return float(spike_count) / float(duration_s) / float(channel_count)


def collect_window(neurons, *, duration_s: float, fps: float) -> tuple[list[int], list[int], list[dict]]:
    spike_ts: list[int] = []
    spike_ch: list[int] = []
    stim_records: list[dict] = []
    chunk_frames = int(min(max(1, fps), 5 * fps))
    total_frames = int(float(duration_s) * fps)
    read = 0
    while read < total_frames:
        frames = min(chunk_frames, total_frames - read)
        analysis = _read_analysis(neurons, frames)
        for spike in getattr(analysis, "spikes", []):
            spike_ts.append(_event_timestamp(spike, read))
            spike_ch.append(int(getattr(spike, "channel")))
        for stim in getattr(analysis, "stims", []):
            stim_records.append({
                "timestamp": _event_timestamp(stim, read),
                "channel": int(getattr(stim, "channel")),
                "amplitude_uA": max([abs(float(x)) for x in getattr(stim, "phase_currents_uA", [])] or [0.0]),
                "frequency_hz": 0.0,
                "phase_us": int(sum(getattr(stim, "phase_durations_us", []) or [0])),
                "burst_n": 1,
            })
        read += frames
    return spike_ts, spike_ch, stim_records


def _stimulate_wgp_lite(cl, neurons, channel: int, *, amplitude_uA: float, frequency_hz: float, phase_us: int, burst_n: int) -> dict:
    neurons.stim(
        cl.ChannelSet(int(channel)),
        cl.StimDesign(int(phase_us), -float(amplitude_uA), int(phase_us), float(amplitude_uA)),
        cl.BurstDesign(int(burst_n), float(frequency_hz)),
    )
    return {
        "timestamp": int(neurons.timestamp()) if hasattr(neurons, "timestamp") else 0,
        "channel": int(channel),
        "amplitude_uA": float(amplitude_uA),
        "frequency_hz": float(frequency_hz),
        "phase_us": int(phase_us),
        "burst_n": int(burst_n),
    }


def collect_recording(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    mode: str = "resting",
    duration_s: float = 600.0,
    device_id: str = DEFAULT_DEVICE_ID,
    experiment_id: str = "continuous_resting",
    machine_id: str = DEFAULT_DEVICE_ID,
    fps: float = 25_000.0,
    channel_count: int = 64,
    wgp_channels: list[int] | None = None,
    mark_done: bool = True,
    assay_policy_state: str | Path = DEFAULT_POLICY_PATH,
    baseline_sfr_hz: float | None = None,
    enforce_assay_gate: bool = True,
) -> Path:
    started_at = datetime.now(timezone.utc)
    if mode == "wgp_lite" and enforce_assay_gate:
        ok, reason = assay_allowed(state=load_policy_state(assay_policy_state), at=started_at)
        if not ok:
            raise RuntimeError(f"WGP-lite assay blocked by substrate health/cadence gate: {reason}")

    cl = _import_cl()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{device_id}_{mode}_{stamp}.h5"

    spike_ts: list[int] = []
    spike_ch: list[int] = []
    stim_records: list[dict] = []
    protocol_events: list[dict] = []
    rest_epochs: list[dict] = []

    with cl.open() as neurons:
        if mode == "resting":
            ts, ch, stims = collect_window(neurons, duration_s=duration_s, fps=fps)
            spike_ts.extend(ts)
            spike_ch.extend(ch)
            stim_records.extend(stims)
            rest_epochs.append({"start_frame": 0, "end_frame": int(duration_s * fps), "label": "continuous_resting"})
        elif mode == "wgp_lite":
            baseline_s = min(60.0, max(5.0, duration_s * 0.25))
            ts, ch, stims = collect_window(neurons, duration_s=baseline_s, fps=fps)
            spike_ts.extend(ts)
            spike_ch.extend(ch)
            stim_records.extend(stims)
            rest_epochs.append({"start_frame": 0, "end_frame": int(baseline_s * fps), "label": "wgp_lite_baseline"})
            channels = wgp_channels or [c for c in range(channel_count) if c not in RESERVED_CHANNELS][:8]
            for channel in channels:
                event = _stimulate_wgp_lite(
                    cl,
                    neurons,
                    channel,
                    amplitude_uA=0.25,
                    frequency_hz=40.0,
                    phase_us=160,
                    burst_n=3,
                )
                stim_records.append(event)
                protocol_events.append({"event": "wgp_lite_probe", **event})
                ts, ch, stims = collect_window(neurons, duration_s=1.0, fps=fps)
                spike_ts.extend(ts)
                spike_ch.extend(ch)
                stim_records.extend(stims)
                time.sleep(1.0)
        else:
            raise ValueError("mode must be resting or wgp_lite")

    stim_events = {
        "timestamps": [s["timestamp"] for s in stim_records],
        "channels": [s["channel"] for s in stim_records],
        "amplitude_uA": [s["amplitude_uA"] for s in stim_records],
        "frequency_hz": [s["frequency_hz"] for s in stim_records],
        "phase_us": [s["phase_us"] for s in stim_records],
        "burst_n": [s["burst_n"] for s in stim_records],
    }
    meta = RecordingMeta(
        device_id=device_id,
        experiment_id=experiment_id,
        machine_id=machine_id,
        recording_mode=mode,
        protocol="wgp_master_v2" if mode == "wgp_lite" else "continuous_resting",
        frames_per_second=fps,
        channel_count=channel_count,
        synthetic=False,
    )
    write_recording(
        path,
        meta=meta,
        spike_timestamps=np.asarray(spike_ts, dtype=np.int64),
        spike_channels=np.asarray(spike_ch, dtype=np.int16),
        stim_events=stim_events,
        rest_epochs=rest_epochs,
        protocol_events=protocol_events,
        overwrite=False,
    )
    if mark_done:
        path.with_suffix(path.suffix + ".done").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    if mode == "resting":
        resting_sfr_hz = _resting_sfr_hz_per_channel(len(spike_ts), duration_s=duration_s, channel_count=channel_count)
        state = load_policy_state(assay_policy_state)
        existing_baseline = state.get("health", {}).get("baseline_sfr_hz")
        baseline = baseline_sfr_hz if baseline_sfr_hz is not None else existing_baseline
        if baseline is None:
            baseline = resting_sfr_hz
        record_rest_health(
            resting_sfr_hz=resting_sfr_hz,
            baseline_sfr_hz=float(baseline),
            path=assay_policy_state,
            timestamp=datetime.now(timezone.utc),
        )
    elif mode == "wgp_lite":
        record_assay(
            mode=mode,
            path=path,
            state_path=assay_policy_state,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
        )
    print(f"wrote {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect native CL1 HDF5 recordings")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--mode", choices=["resting", "wgp_lite"], default="resting")
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--device-id", default=DEFAULT_DEVICE_ID)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--machine-id", default=DEFAULT_DEVICE_ID)
    parser.add_argument("--channels", default="", help="Comma/space separated channels for wgp_lite.")
    parser.add_argument("--assay-policy-state", default=DEFAULT_POLICY_PATH)
    parser.add_argument("--baseline-sfr-hz", type=float, default=None)
    parser.add_argument(
        "--allow-ungated-wgp-lite",
        action="store_true",
        help="Permit explicit WGP-lite collection without the health/cadence gate.",
    )
    args = parser.parse_args()
    channels = [int(x) for x in args.channels.replace(",", " ").split()] if args.channels else None
    collect_recording(
        out_dir=args.out_dir,
        mode=args.mode,
        duration_s=args.duration_s,
        device_id=args.device_id,
        experiment_id=args.experiment_id or ("continuous_resting" if args.mode == "resting" else "wgp_lite"),
        machine_id=args.machine_id,
        wgp_channels=channels,
        assay_policy_state=args.assay_policy_state,
        baseline_sfr_hz=args.baseline_sfr_hz,
        enforce_assay_gate=not args.allow_ungated_wgp_lite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
