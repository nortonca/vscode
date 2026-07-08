"""Native HDF5 schema for real and synthetic CL1 data products."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "cl1_native_recording_hdf5_v1"
CL_NATIVE_SCHEMA = "cortical_labs_native_hdf5"
REAL_PROVENANCE = "real_recording"
SYNTHETIC_PROVENANCE = "synthetic_generated"
HDF5_SUFFIXES = {".h5", ".hdf5", ".hdf"}


@dataclass(frozen=True)
class RecordingMeta:
    device_id: str
    experiment_id: str = "unknown"
    machine_id: str = "unknown"
    provenance: str = REAL_PROVENANCE
    recording_mode: str = "resting"
    protocol: str = "wgp_master_v2"
    capture_timestamp: str = ""
    frames_per_second: float = 25_000.0
    channel_count: int = 64
    uv_per_sample_unit: float = 0.195
    synthetic: bool = False
    generator: str = ""
    source_uri: str = ""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_h5py():
    try:
        import h5py  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("cl1_data_framework requires h5py for native HDF5 files") from exc
    return h5py


def is_hdf5_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in HDF5_SUFFIXES


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return _string(value.item())
    return str(value)


def _first_attr(attrs: dict[str, Any], *names: str, default: str = "") -> str:
    for name in names:
        value = attrs.get(name)
        if value not in (None, ""):
            return _string(value)
    return default


def _float_text(value: str) -> float | None:
    if value in ("", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _schema_from_attrs(attrs: dict[str, Any]) -> str:
    schema = _first_attr(attrs, "schema")
    if schema:
        return schema
    if _first_attr(attrs, "system_id", "hostname") and _first_attr(attrs, "frames_per_second", "sampling_frequency"):
        return CL_NATIVE_SCHEMA
    return ""


def _write_dataset(group: Any, name: str, data: Any, *, dtype: Any | None = None) -> Any:
    if data is None:
        return None
    if name in group:
        del group[name]
    kwargs = {"compression": "gzip"} if np.asarray(data).ndim > 0 else {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return group.create_dataset(name, data=data, **kwargs)


def _write_json_dataset(group: Any, name: str, data: Any) -> Any:
    h5py = _require_h5py()
    dtype = h5py.string_dtype(encoding="utf-8")
    if name in group:
        del group[name]
    return group.create_dataset(name, data=_json_text(data), dtype=dtype)


def write_recording(
    path: str | Path,
    *,
    meta: RecordingMeta,
    frames: np.ndarray | None = None,
    spike_timestamps: np.ndarray | list[int] | None = None,
    spike_channels: np.ndarray | list[int] | None = None,
    stim_events: dict[str, Any] | None = None,
    rest_epochs: list[dict[str, Any]] | None = None,
    protocol_events: list[dict[str, Any]] | None = None,
    extra_attrs: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write one native CL1 recording HDF5 file.

    Frames are optional because many CL API exports expose spike/stim events as
    the durable data stream; the file remains native HDF5 either way. When raw
    frames are present they are stored under `/frames`.
    """
    h5py = _require_h5py()
    path = Path(path)
    if not is_hdf5_path(path):
        raise ValueError(f"native CL1 recordings must use .h5/.hdf5/.hdf, got {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not meta.capture_timestamp:
        meta = RecordingMeta(**{**asdict(meta), "capture_timestamp": now_utc()})
    if meta.synthetic and meta.provenance != SYNTHETIC_PROVENANCE:
        raise ValueError("synthetic recordings must use provenance=synthetic_generated")
    if not meta.synthetic and meta.provenance != REAL_PROVENANCE:
        raise ValueError("real recordings must use provenance=real_recording")

    spike_timestamps = np.asarray(spike_timestamps if spike_timestamps is not None else [], dtype=np.int64)
    spike_channels = np.asarray(spike_channels if spike_channels is not None else [], dtype=np.int16)
    if spike_timestamps.shape != spike_channels.shape:
        raise ValueError("spike_timestamps and spike_channels must have the same shape")

    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = SCHEMA_VERSION
        h5.attrs["created_at_utc"] = now_utc()
        for key, value in asdict(meta).items():
            h5.attrs[key] = value
        if extra_attrs:
            for key, value in extra_attrs.items():
                if isinstance(value, (dict, list, tuple)):
                    h5.attrs[key] = _json_text(value)
                else:
                    h5.attrs[key] = value

        if frames is not None:
            frames_arr = np.asarray(frames)
            if frames_arr.ndim != 2:
                raise ValueError("frames must be shaped (n_frames, n_channels)")
            if frames_arr.shape[1] != int(meta.channel_count):
                raise ValueError("frames channel dimension does not match channel_count")
            _write_dataset(h5, "frames", frames_arr.astype(np.int16, copy=False))

        spikes = h5.create_group("spikes")
        _write_dataset(spikes, "timestamps", spike_timestamps)
        _write_dataset(spikes, "channels", spike_channels)

        stim = h5.create_group("stim")
        stim_events = stim_events or {}
        _write_dataset(stim, "timestamps", np.asarray(stim_events.get("timestamps", []), dtype=np.int64))
        _write_dataset(stim, "channels", np.asarray(stim_events.get("channels", []), dtype=np.int16))
        _write_dataset(stim, "amplitude_uA", np.asarray(stim_events.get("amplitude_uA", []), dtype=np.float32))
        _write_dataset(stim, "frequency_hz", np.asarray(stim_events.get("frequency_hz", []), dtype=np.float32))
        _write_dataset(stim, "phase_us", np.asarray(stim_events.get("phase_us", []), dtype=np.int32))
        _write_dataset(stim, "burst_n", np.asarray(stim_events.get("burst_n", []), dtype=np.int32))

        _write_json_dataset(h5, "rest_epochs_json", rest_epochs or [])
        _write_json_dataset(h5, "protocol_events_json", protocol_events or [])
    return path


def read_attrs(path: str | Path) -> dict[str, Any]:
    h5py = _require_h5py()
    with h5py.File(path, "r") as h5:
        return {str(k): _string(v) for k, v in h5.attrs.items()}


def cos_metadata(path: str | Path) -> dict[str, str]:
    """S3 user metadata for IBM COS upload. Values must be strings."""
    attrs = read_attrs(path)
    schema = _schema_from_attrs(attrs)
    experiment_id = _first_attr(attrs, "experiment_id", "project_id", "cell_batch_id", default="unknown")
    capture_timestamp = _first_attr(attrs, "capture_timestamp", "created_utc", "created_localtime", "created_at_utc")
    device_id = _first_attr(attrs, "device_id", "system_id", "hostname", default="unknown")
    return {
        "provenance": _first_attr(attrs, "provenance", default=REAL_PROVENANCE),
        "device_id": device_id,
        "capture_timestamp": capture_timestamp,
        "experiment_id": experiment_id,
        "machine_id": _first_attr(attrs, "machine_id", "system_id", "hostname", default=device_id),
        "cl_system_id": _first_attr(attrs, "cl_system_id", "system_id"),
        "cl_chip_id": _first_attr(attrs, "cl_chip_id", "chip_id"),
        "cl_cell_batch_id": _first_attr(attrs, "cl_cell_batch_id", "cell_batch_id"),
        "cl_project_id": _first_attr(attrs, "cl_project_id", "project_id"),
        "cl_hostname": _first_attr(attrs, "cl_hostname", "hostname"),
        "real_device_binding": _first_attr(attrs, "real_device_binding"),
        "recording_mode": _first_attr(attrs, "recording_mode", default="unknown"),
        "protocol": _first_attr(attrs, "protocol", default=""),
        "uv_per_sample_unit": _first_attr(attrs, "uv_per_sample_unit", "uV_per_sample_unit"),
        "channel_count": _first_attr(attrs, "channel_count"),
        "frames_per_second": _first_attr(attrs, "frames_per_second", "sampling_frequency"),
        "schema": schema,
        "synthetic": _first_attr(attrs, "synthetic", default="False"),
        "wgp_baseline_s": _first_attr(attrs, "wgp_baseline_s"),
        "wgp_recovery_s": _first_attr(attrs, "wgp_recovery_s"),
        "wgp_recovery_sfr_ratio": _first_attr(attrs, "wgp_recovery_sfr_ratio"),
        "wgp_recovery_status": _first_attr(attrs, "wgp_recovery_status"),
        "wgp_expected_stim_events": _first_attr(attrs, "wgp_expected_stim_events"),
        "wgp_hdf5_stim_events": _first_attr(attrs, "wgp_hdf5_stim_events"),
        "wgp_live_observed_stim_events": _first_attr(attrs, "wgp_live_observed_stim_events"),
        "wgp_scan_stride": _first_attr(attrs, "wgp_scan_stride"),
        "wgp_mid_cycle_rest_s": _first_attr(attrs, "wgp_mid_cycle_rest_s"),
        "wgp_probes_per_rest": _first_attr(attrs, "wgp_probes_per_rest"),
        "wgp_cycle_recovery_s": _first_attr(attrs, "wgp_cycle_recovery_s"),
        "ultimate_assay_compatible": _first_attr(attrs, "ultimate_assay_compatible"),
        "ultimate_assay_source": _first_attr(attrs, "ultimate_assay_source"),
        "wgp_adaptive_channel_selection": _first_attr(attrs, "wgp_adaptive_channel_selection"),
        "wgp_adaptive_selected_channels": _first_attr(attrs, "wgp_adaptive_selected_channels"),
        "wgp_adaptive_candidate_count": _first_attr(attrs, "wgp_adaptive_candidate_count"),
        "wgp_adaptive_max_channels": _first_attr(attrs, "wgp_adaptive_max_channels"),
        "wgp_adaptive_exploration_fraction": _first_attr(attrs, "wgp_adaptive_exploration_fraction"),
        "wgp_adaptive_density_scale": _first_attr(attrs, "wgp_adaptive_density_scale"),
        "wgp_effective_cadence_json": _first_attr(attrs, "wgp_effective_cadence_json"),
        "generator": _first_attr(attrs, "generator"),
        "synthetic_template_source": _first_attr(attrs, "synthetic_template_source"),
        "synthetic_template_source_schema": _first_attr(attrs, "synthetic_template_source_schema"),
        "synthetic_template_count": _first_attr(attrs, "synthetic_template_count"),
        "synthetic_event_count": _first_attr(attrs, "synthetic_event_count"),
        "template_provenance": _first_attr(attrs, "template_provenance"),
    }


def recording_summary(path: str | Path) -> dict[str, str]:
    """Small table-friendly summary of HDF5 event contents."""
    h5py = _require_h5py()
    out = {
        "spike_event_count": "0",
        "stim_event_count": "0",
        "stim_channel_count": "0",
        "sample_frame_count": "0",
        "has_raw_samples": "False",
        "duration_seconds": "",
        "mean_sfr_hz_per_channel": "",
        "active_channel_count": "",
        "active_channel_threshold_hz": "",
        "data_quality_tier": "",
        "guideline_version": "",
        "health_gate": "",
    }
    with h5py.File(path, "r") as h5:
        attrs = {str(k): h5.attrs[k] for k in h5.attrs}
        schema = _schema_from_attrs(attrs)
        provenance = _first_attr(attrs, "provenance", default=REAL_PROVENANCE if schema == CL_NATIVE_SCHEMA else "")
        channel_count = int(float(_first_attr(attrs, "channel_count", default="0") or 0))
        fps = _float_text(_first_attr(attrs, "frames_per_second", "sampling_frequency"))
        duration = _float_text(_first_attr(attrs, "duration_seconds", "duration_s", "recording_duration_s"))
        active_threshold = _float_text(_first_attr(attrs, "active_channel_threshold_hz")) or 0.05
        spike_timestamps = None
        spike_channels = None

        out["guideline_version"] = _first_attr(attrs, "guideline_version")
        out["health_gate"] = _first_attr(attrs, "health_gate")
        out["active_channel_threshold_hz"] = _first_attr(attrs, "active_channel_threshold_hz", default=str(active_threshold))
        if "spikes/timestamps" in h5:
            out["spike_event_count"] = str(int(h5["spikes/timestamps"].shape[0]))
            spike_timestamps = h5["spikes/timestamps"][:]
            if "spikes/channels" in h5:
                spike_channels = h5["spikes/channels"][:]
        elif "spikes" in h5:
            spikes = h5["spikes"]
            out["spike_event_count"] = str(int(spikes.shape[0]))
            names = spikes.dtype.names or ()
            if spikes.shape[0] and "timestamp" in names:
                spike_timestamps = spikes["timestamp"][:]
            if spikes.shape[0] and "channel" in names:
                spike_channels = spikes["channel"][:]
        if "stim/timestamps" in h5:
            out["stim_event_count"] = str(int(h5["stim/timestamps"].shape[0]))
            if "stim/channels" in h5 and h5["stim/channels"].shape[0]:
                out["stim_channel_count"] = str(len(set(int(x) for x in h5["stim/channels"][:])))
        elif "stims" in h5:
            stims = h5["stims"]
            out["stim_event_count"] = str(int(stims.shape[0]))
            names = stims.dtype.names or ()
            if stims.shape[0] and "channel" in names:
                out["stim_channel_count"] = str(len(set(int(x) for x in stims["channel"][:])))
        if "frames" in h5:
            out["has_raw_samples"] = "True"
            out["sample_frame_count"] = str(int(h5["frames"].shape[0]))
        elif "samples" in h5:
            out["has_raw_samples"] = "True"
            out["sample_frame_count"] = str(int(h5["samples"].shape[0]))
        if duration is None and out["has_raw_samples"] == "True" and fps and fps > 0:
            duration = float(out["sample_frame_count"]) / fps
        if duration is None and spike_timestamps is not None and len(spike_timestamps) and fps and fps > 0:
            start = int(min(spike_timestamps))
            stop = int(max(spike_timestamps))
            duration = float(max(1, stop - start + 1)) / fps
        if duration is not None and duration > 0:
            out["duration_seconds"] = f"{duration:.6f}".rstrip("0").rstrip(".")
        else:
            duration = None

        mean_sfr_attr = _first_attr(attrs, "mean_sfr_hz_per_channel")
        if mean_sfr_attr:
            out["mean_sfr_hz_per_channel"] = mean_sfr_attr
        elif duration and channel_count > 0:
            out["mean_sfr_hz_per_channel"] = f"{int(out['spike_event_count']) / duration / channel_count:.9g}"

        active_attr = _first_attr(attrs, "active_channel_count")
        if active_attr:
            out["active_channel_count"] = active_attr
        elif duration and spike_channels is not None and len(spike_channels):
            counts: dict[int, int] = {}
            for channel in spike_channels:
                ch = int(channel)
                counts[ch] = counts.get(ch, 0) + 1
            min_active_spikes = max(1, int(math.ceil(active_threshold * duration)))
            out["active_channel_count"] = str(sum(1 for count in counts.values() if count >= min_active_spikes))

        mode = _first_attr(attrs, "recording_mode")
        stim_count = int(out["stim_event_count"])
        if provenance == SYNTHETIC_PROVENANCE:
            out["data_quality_tier"] = "synthetic_native_hdf5"
        elif schema == CL_NATIVE_SCHEMA and stim_count > 0:
            out["data_quality_tier"] = "real_cl_native_stim_assay"
        elif schema == CL_NATIVE_SCHEMA:
            out["data_quality_tier"] = "real_cl_native_resting"
        elif provenance == REAL_PROVENANCE and mode:
            out["data_quality_tier"] = f"real_{mode}_normalized_hdf5"
        else:
            out["data_quality_tier"] = "needs_review"
    return out


def validate_recording(path: str | Path) -> tuple[bool, str]:
    h5py = _require_h5py()
    path = Path(path)
    if not path.exists():
        return False, f"missing {path}"
    if not is_hdf5_path(path):
        return False, "not an HDF5 suffix"
    try:
        with h5py.File(path, "r") as h5:
            attrs = {str(k): h5.attrs[k] for k in h5.attrs}
            schema = _schema_from_attrs(attrs)
            if schema == SCHEMA_VERSION:
                for attr in ("provenance", "device_id", "experiment_id", "frames_per_second", "channel_count"):
                    if attr not in h5.attrs:
                        return False, f"missing attr {attr}"
                provenance = _string(h5.attrs["provenance"])
                synthetic = bool(h5.attrs.get("synthetic", False))
                if synthetic and provenance != SYNTHETIC_PROVENANCE:
                    return False, "synthetic flag/provenance mismatch"
                if (not synthetic) and provenance != REAL_PROVENANCE:
                    return False, "real recording provenance mismatch"
                if "spikes/timestamps" not in h5 or "spikes/channels" not in h5:
                    return False, "missing spike datasets"
                if h5["spikes/timestamps"].shape != h5["spikes/channels"].shape:
                    return False, "spike datasets have different shapes"
                if "frames" in h5 and h5["frames"].shape[1] != int(h5.attrs["channel_count"]):
                    return False, "frame channel dimension mismatch"
                return True, f"{path.name}: schema={schema} provenance={provenance} synthetic={synthetic}"

            if schema == CL_NATIVE_SCHEMA:
                if not _first_attr(attrs, "channel_count"):
                    return False, "missing native attr channel_count"
                if not _first_attr(attrs, "frames_per_second", "sampling_frequency"):
                    return False, "missing native attr frames_per_second/sampling_frequency"
                if not _first_attr(attrs, "uV_per_sample_unit", "uv_per_sample_unit"):
                    return False, "missing native attr uV_per_sample_unit"
                if "spikes" not in h5:
                    return False, "missing native spikes dataset"
                if "stims" not in h5:
                    return False, "missing native stims dataset"
                spikes = h5["spikes"]
                stims = h5["stims"]
                if getattr(spikes.dtype, "names", None) and not {"timestamp", "channel"}.issubset(set(spikes.dtype.names or ())):
                    return False, "native spikes dataset missing timestamp/channel fields"
                if getattr(stims.dtype, "names", None) and not {"timestamp", "channel"}.issubset(set(stims.dtype.names or ())):
                    return False, "native stims dataset missing timestamp/channel fields"
                return True, f"{path.name}: schema={schema} provenance={REAL_PROVENANCE} synthetic=False"

            return False, f"wrong schema {schema or h5.attrs.get('schema')!r}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    return True, f"{path.name}: provenance={provenance} synthetic={synthetic}"
