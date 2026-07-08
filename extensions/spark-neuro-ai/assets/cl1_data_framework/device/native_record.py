"""Rootless CL SDK native-HDF5 resting recorder."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from cl1_data_framework.assay_policy import DEFAULT_POLICY_PATH, load_policy_state, record_rest_health


DEFAULT_DEVICE_ID = "cl1-2544-149"
DEFAULT_OUT_DIR = "/data/recordings"


def _bool_env(value: str | bool | int | None) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def collect_native_resting(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    duration_s: float = 600.0,
    device_id: str = DEFAULT_DEVICE_ID,
    experiment_id: str = "continuous_resting",
    include_raw_samples: bool = False,
    mark_done: bool = True,
    assay_policy_state: str | Path = DEFAULT_POLICY_PATH,
    baseline_sfr_hz: float | None = None,
) -> Path:
    """Record a genuine CL SDK native HDF5 file without requiring root.

    By default raw samples are disabled because 10 minute, 64 channel, 25 kHz
    captures are multi-GB. The file remains CL native HDF5 with root attrs plus
    native `spikes` and `stims` datasets; set include_raw_samples for raw-frame
    capture windows when the data lake should absorb the larger files.
    """
    import cl  # type: ignore

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    attrs = {
        "provenance": "real_recording",
        "device_id": device_id,
        "machine_id": device_id,
        "experiment_id": experiment_id,
        "recording_mode": "resting",
        "capture_timestamp": started.isoformat(),
        "collector": "cl1_data_framework.device.native_record",
    }
    suffix = f"{experiment_id}_{started.strftime('%Y%m%dT%H%M%SZ')}"
    with cl.open() as neurons:
        # Authoritative device identity comes from the SDK, not the configured
        # device_id, so data is never mislabelled across devices (144 vs 149).
        system_attrs = cl.get_system_attributes() if hasattr(cl, "get_system_attributes") else {}
        if hasattr(cl, "is_simulator") and cl.is_simulator():
            raise RuntimeError("refusing to record real data because cl.is_simulator() is True")
        sys_id = str(system_attrs.get("system_id") or "").strip()
        if sys_id:
            device_id = sys_id
        attrs.update({
            "device_id": device_id,
            "machine_id": device_id,
            "cl_system_id": str(system_attrs.get("system_id", "")),
            "cl_chip_id": str(system_attrs.get("chip_id", "")),
            "cl_cell_batch_id": str(system_attrs.get("cell_batch_id", "")),
            "cl_project_id": str(system_attrs.get("project_id", "")),
            "cl_hostname": str(system_attrs.get("hostname", "")),
            "cl_system_attributes_json": json.dumps(system_attrs, sort_keys=True, default=str),
            "real_device_binding": "cl-api-hardware" if sys_id else "unknown",
        })
        recording = neurons.record(
            file_suffix=suffix,
            file_location=str(out_dir),
            stop_after_seconds=float(duration_s),
            attributes=attrs,
            include_spikes=True,
            include_stims=True,
            include_raw_samples=bool(include_raw_samples),
            include_data_streams=True,
        )
        recording.wait_until_stopped()
        path = Path(recording.file["path"])
    try:
        import h5py  # type: ignore

        with h5py.File(path, "r+") as h5:
            for key, value in attrs.items():
                h5.attrs[key] = value
            h5.attrs["schema"] = "cortical_labs_native_hdf5"
            h5.attrs["guideline_version"] = "wgp_wetware_guidelines_v2.2"
            h5.attrs["health_gate"] = "clean_window_passive_only"
            channel_count = int(h5.attrs.get("channel_count", 64))
            duration = float(h5.attrs.get("duration_seconds", duration_s))
            h5.attrs["duration_seconds"] = float(duration)
            spike_count = int(h5["spikes"].shape[0]) if "spikes" in h5 else 0
            h5.attrs["spike_event_count"] = int(spike_count)
            h5.attrs["data_quality_tier"] = "real_cl_native_resting"
            active_channel_count = 0
            if "spikes" in h5 and getattr(h5["spikes"].dtype, "names", None) and "channel" in (h5["spikes"].dtype.names or ()):
                counts: dict[int, int] = {}
                for channel in h5["spikes"]["channel"][:]:
                    ch = int(channel)
                    counts[ch] = counts.get(ch, 0) + 1
                min_active_spikes = max(1, int(0.05 * duration))
                active_channel_count = sum(1 for count in counts.values() if count >= min_active_spikes)
            h5.attrs["active_channel_count"] = int(active_channel_count)
            h5.attrs["active_channel_threshold_hz"] = 0.05
            h5.attrs["mean_sfr_hz_per_channel"] = (
                float(spike_count) / duration / float(channel_count)
                if duration > 0 and channel_count > 0
                else 0.0
            )
        if duration > 0 and channel_count > 0:
            state = load_policy_state(assay_policy_state)
            existing_baseline = state.get("health", {}).get("baseline_sfr_hz")
            baseline = baseline_sfr_hz if baseline_sfr_hz is not None else existing_baseline
            resting_sfr_hz = float(spike_count) / duration / float(channel_count)
            if baseline is None:
                baseline = resting_sfr_hz
            baseline_active = state.get("health", {}).get("baseline_active_channel_count")
            if baseline_active is None and active_channel_count:
                baseline_active = active_channel_count
            record_rest_health(
                resting_sfr_hz=resting_sfr_hz,
                baseline_sfr_hz=float(baseline),
                active_channel_count=active_channel_count,
                baseline_active_channel_count=baseline_active,
                channel_count=channel_count,
                duration_s=duration,
                spike_count=spike_count,
                path=assay_policy_state,
                timestamp=datetime.now(timezone.utc),
            )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"recording completed but explicit metadata stamping failed for {path}: {exc}") from exc
    if mark_done:
        path.with_suffix(path.suffix + ".done").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    print(f"wrote native CL HDF5 {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect passive CL SDK native HDF5 resting data")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--device-id", default=DEFAULT_DEVICE_ID)
    parser.add_argument("--experiment-id", default="continuous_resting")
    parser.add_argument("--include-raw-samples", action="store_true")
    parser.add_argument("--no-done-marker", action="store_true")
    parser.add_argument("--assay-policy-state", default=DEFAULT_POLICY_PATH)
    parser.add_argument("--baseline-sfr-hz", type=float, default=None)
    args = parser.parse_args()
    started = time.monotonic()
    path = collect_native_resting(
        out_dir=args.out_dir,
        duration_s=args.duration_s,
        device_id=args.device_id,
        experiment_id=args.experiment_id,
        include_raw_samples=args.include_raw_samples,
        mark_done=not args.no_done_marker,
        assay_policy_state=args.assay_policy_state,
        baseline_sfr_hz=args.baseline_sfr_hz,
    )
    elapsed = time.monotonic() - started
    print(f"completed path={path} elapsed_s={elapsed:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
