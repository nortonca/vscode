"""Data-assurance curation over CL1 recordings -> an assured training corpus.

The Assay -> IBM pipeline accumulates real recordings over time. This layer turns
that volume into a curated, annotated, quality-assured corpus: it applies explicit
gates (provenance, training eligibility, quality score, stim-delivery audit,
recovery health), deduplicates by checksum, ranks by quality, annotates each
recording (stim channels, counts, health), and aggregates volume statistics.

It reuses the annotation/quality logic already in ``preprocess`` and ``hdf5_schema``
rather than reinventing it, and never relabels provenance. The output is an
``cl1_assured_corpus_v1`` manifest that the SDK replay source and the trainer read.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .hdf5_schema import is_hdf5_path, read_attrs, recording_summary, sha256_file, validate_recording
from .preprocess import preprocess_to_hdf5, source_training_record

ASSURED_CORPUS_SCHEMA = "cl1_assured_corpus_v1"
HYPEREXCITABLE_STATUS = "hyperexcitable_halt_future_stim"
CLEAN_RECOVERY_STATUS = "recovered_clean_window"


@dataclass(frozen=True)
class AssurancePolicy:
    """Gates that decide whether a recording is training-grade. Strict by default."""

    allowed_provenance: tuple[str, ...] = ("real_recording",)
    require_training_eligible: bool = True
    min_training_quality_score: float = 0.8
    require_stim_audit_passed: bool = True
    forbid_hyperexcitable: bool = True
    require_recovery_clean: bool = False
    min_duration_s: float = 0.0
    min_spike_events: int = 0
    dedup_by_sha256: bool = True
    # Optional statistical-liveness gate (off by default for back-compat). When on,
    # a recording must also look like a living culture by its spike statistics —
    # not merely pass the quality lane. Catches flat/dead/artifactual captures.
    require_liveness: bool = False


def _to_int(value: Any) -> int | None:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:
    try:
        parsed = float(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _stim_channel_list(path: str | Path) -> list[int]:
    """Unique stim channels probed in a recording (both schema variants)."""
    import h5py  # type: ignore

    with h5py.File(path, "r") as h5:
        if "stim/channels" in h5:
            arr = h5["stim/channels"][:]
        elif "stims" in h5:
            stims = h5["stims"]
            names = getattr(stims.dtype, "names", None) or ()
            if "channel" not in names or stims.shape[0] == 0:
                return []
            arr = stims["channel"][:]
        else:
            return []
    return sorted({int(x) for x in arr})


def _stim_audit(attrs: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """Reconcile stim-delivery audit from attrs / audit json / recorded counts."""
    expected = _to_int(attrs.get("wgp_expected_stim_events")) or 0
    actual = _to_int(attrs.get("wgp_hdf5_stim_events"))
    if actual is None:
        actual = _to_int(summary.get("stim_event_count")) or 0
    passed: bool | None = None
    raw = attrs.get("stim_delivery_audit_json")
    if raw:
        try:
            audit = json.loads(raw)
            expected = int(audit.get("expected_stim_count", expected) or expected)
            actual = int(audit.get("hdf5_stim_count", actual) or actual)
            if "audit_passed" in audit:
                passed = bool(audit["audit_passed"])
        except (ValueError, TypeError):
            pass
    is_stim_assay = expected > 0 or actual > 0
    if passed is None:
        passed = (actual >= expected) if expected > 0 else (actual > 0)
    return {
        "is_stim_assay": bool(is_stim_assay),
        "expected_stim_events": int(expected),
        "hdf5_stim_events": int(actual),
        "stim_audit_passed": bool(passed) if is_stim_assay else None,
    }


def assess_recording(path: str | Path, *, policy: AssurancePolicy = AssurancePolicy()) -> dict[str, Any]:
    """Assess one recording against the policy; annotate it; decide assured/not.

    A corrupt or invalid file becomes a rejected record with a reason rather than
    raising, so a batch survives a bad file.
    """
    path = Path(path)
    ok, detail = validate_recording(path)
    if not ok:
        return {
            "source": str(path),
            "sha256": sha256_file(path) if path.exists() else "",
            "assured": False,
            "reasons": [f"invalid_recording:{detail}"],
        }

    attrs = read_attrs(path)
    record = source_training_record(path, attrs)
    summary = recording_summary(path)
    audit = _stim_audit(attrs, summary)
    stim_channels = _stim_channel_list(path)
    duration = _to_float(summary.get("duration_seconds")) or 0.0
    spike_events = _to_int(summary.get("spike_event_count")) or 0
    recovery_status = record.get("wgp_recovery_status") or ""
    quality = float(record.get("training_quality_score") or 0.0)

    gates = {
        "provenance_ok": record.get("provenance") in policy.allowed_provenance,
        "eligible_ok": bool(record.get("training_eligible")) or not policy.require_training_eligible,
        "quality_ok": quality >= policy.min_training_quality_score,
        "duration_ok": duration >= policy.min_duration_s,
        "spikes_ok": spike_events >= policy.min_spike_events,
        "audit_ok": True,
        "recovery_ok": True,
    }
    if policy.require_stim_audit_passed and audit["is_stim_assay"]:
        gates["audit_ok"] = bool(audit["stim_audit_passed"])
    if policy.forbid_hyperexcitable and recovery_status == HYPEREXCITABLE_STATUS:
        gates["recovery_ok"] = False
    if policy.require_recovery_clean and audit["is_stim_assay"]:
        gates["recovery_ok"] = gates["recovery_ok"] and (recovery_status == CLEAN_RECOVERY_STATUS)

    liveness: dict[str, Any] | None = None
    if policy.require_liveness:
        from .fidelity import liveness_check

        try:
            liveness = liveness_check(path)
            gates["liveness_ok"] = bool(liveness["alive"])
        except Exception as exc:  # a stats failure should reject, not crash the batch
            liveness = {"alive": False, "reasons": [f"liveness_error:{exc}"]}
            gates["liveness_ok"] = False

    reasons = sorted(name.removesuffix("_ok") for name, passed in gates.items() if not passed)
    return {
        "source": str(path),
        "sha256": record.get("sha256") or sha256_file(path),
        "provenance": record.get("provenance"),
        "experiment_id": record.get("experiment_id"),
        "recording_mode": record.get("recording_mode"),
        "protocol": record.get("protocol"),
        "schema": record.get("schema"),
        "data_quality_tier": record.get("data_quality_tier"),
        "training_lane": record.get("training_lane"),
        "training_quality_score": quality,
        "training_eligible": bool(record.get("training_eligible")),
        "duration_s": duration,
        "spike_events": spike_events,
        "recovery_status": recovery_status,
        "recovery_sfr_ratio": record.get("wgp_recovery_sfr_ratio"),
        "annotations": {
            "stim_channels": stim_channels,
            "stim_channel_count": len(stim_channels),
            "active_channel_count": _to_int(summary.get("active_channel_count")),
            "mean_sfr_hz_per_channel": _to_float(summary.get("mean_sfr_hz_per_channel")),
            "liveness": liveness,
            **audit,
        },
        "gates": gates,
        "assured": not reasons,
        "reasons": reasons,
    }


def _rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    return (
        -float(item.get("training_quality_score") or 0.0),
        -float(item.get("duration_s") or 0.0),
        -int(item.get("spike_events") or 0),
    )


def _aggregate_volume(assured: list[dict[str, Any]]) -> dict[str, Any]:
    stim_channels: set[int] = set()
    for item in assured:
        stim_channels.update(int(c) for c in item.get("annotations", {}).get("stim_channels", []))
    scores = [float(i.get("training_quality_score") or 0.0) for i in assured]
    return {
        "recording_count": len(assured),
        "total_duration_s": round(sum(float(i.get("duration_s") or 0.0) for i in assured), 6),
        "total_spike_events": sum(int(i.get("spike_events") or 0) for i in assured),
        "total_stim_events": sum(int(i.get("annotations", {}).get("hdf5_stim_events") or 0) for i in assured),
        "unique_stim_channels": sorted(stim_channels),
        "unique_stim_channel_count": len(stim_channels),
        "experiment_counts": dict(sorted(Counter(i.get("experiment_id") for i in assured).items())),
        "lane_counts": dict(sorted(Counter(i.get("training_lane") for i in assured).items())),
        "provenance_counts": dict(sorted(Counter(i.get("provenance") for i in assured).items())),
        "recovery_status_counts": dict(sorted(Counter(i.get("recovery_status") for i in assured).items())),
        "min_training_quality_score": min(scores) if scores else None,
        "mean_training_quality_score": round(sum(scores) / len(scores), 6) if scores else None,
        "max_training_quality_score": max(scores) if scores else None,
    }


def curate_corpus(
    sources: Iterable[str | Path],
    *,
    policy: AssurancePolicy = AssurancePolicy(),
    out_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Assess, gate, dedup, rank, and aggregate recordings into a corpus manifest."""
    assessments = [assess_recording(source, policy=policy) for source in sources]

    seen: dict[str, dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    deduped: list[dict[str, Any]] = []
    for item in assessments:
        digest = item.get("sha256") or ""
        if policy.dedup_by_sha256 and digest and digest in seen:
            kept = seen[digest]
            loser = item if _rank_key(kept) <= _rank_key(item) else kept
            winner = kept if loser is item else item
            if winner is item:
                deduped[deduped.index(kept)] = item
                seen[digest] = item
            duplicates.append({
                "source": loser["source"],
                "sha256": digest,
                "duplicate_of": winner["source"],
            })
            continue
        if digest:
            seen[digest] = item
        deduped.append(item)

    assured = sorted((i for i in deduped if i.get("assured")), key=_rank_key)
    rejected = [
        {
            "source": i["source"],
            "sha256": i.get("sha256", ""),
            "reasons": i.get("reasons", []),
            "training_quality_score": i.get("training_quality_score"),
        }
        for i in deduped
        if not i.get("assured")
    ]

    manifest = {
        "schema": ASSURED_CORPUS_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": asdict(policy),
        "assessed_count": len(assessments),
        "assured_count": len(assured),
        "rejected_count": len(rejected),
        "duplicate_count": len(duplicates),
        "volume": _aggregate_volume(assured),
        "assured": assured,
        "rejected": rejected,
        "duplicates": duplicates,
    }
    if out_manifest is not None:
        out_manifest = Path(out_manifest)
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def assured_source_paths(manifest: dict[str, Any]) -> list[str]:
    """Ranked local paths of the assured recordings in a corpus manifest."""
    return [str(item["source"]) for item in manifest.get("assured", [])]


def write_assured_windows(
    manifest: dict[str, Any],
    out_path: str | Path,
    *,
    bin_ms: float = 20.0,
    window_s: float = 1.0,
) -> Path:
    """Preprocess only the assured recordings into an ML-ready window tensor HDF5."""
    paths = assured_source_paths(manifest)
    if not paths:
        raise ValueError("assured corpus is empty; nothing to preprocess")
    return preprocess_to_hdf5(paths, out_path, bin_ms=bin_ms, window_s=window_s)


def _policy_from_args(args: argparse.Namespace) -> AssurancePolicy:
    return AssurancePolicy(
        allowed_provenance=tuple(args.allowed_provenance),
        require_training_eligible=not args.allow_ineligible,
        min_training_quality_score=args.min_quality,
        require_stim_audit_passed=not args.allow_failed_audit,
        forbid_hyperexcitable=not args.allow_hyperexcitable,
        require_recovery_clean=args.require_recovery_clean,
        min_duration_s=args.min_duration_s,
        min_spike_events=args.min_spike_events,
        dedup_by_sha256=not args.no_dedup,
    )


def _expand_sources(values: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            out.extend(sorted(p for p in path.rglob("*") if p.is_file() and is_hdf5_path(p)))
        elif is_hdf5_path(path):
            out.append(path)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Curate CL1 recordings into an assured training corpus.")
    parser.add_argument("sources", nargs="+", help="HDF5 files or directories.")
    parser.add_argument("--out-manifest", required=True)
    parser.add_argument("--windows-out", default=None, help="Also write an assured window tensor HDF5 here.")
    parser.add_argument("--bin-ms", type=float, default=20.0)
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--allowed-provenance", nargs="+", default=["real_recording"])
    parser.add_argument("--min-quality", type=float, default=0.8)
    parser.add_argument("--allow-ineligible", action="store_true")
    parser.add_argument("--allow-failed-audit", action="store_true")
    parser.add_argument("--allow-hyperexcitable", action="store_true")
    parser.add_argument("--require-recovery-clean", action="store_true")
    parser.add_argument("--min-duration-s", type=float, default=0.0)
    parser.add_argument("--min-spike-events", type=int, default=0)
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args(argv)

    sources = _expand_sources(args.sources)
    if not sources:
        raise SystemExit("no HDF5 sources found")
    manifest = curate_corpus(sources, policy=_policy_from_args(args), out_manifest=args.out_manifest)
    if args.windows_out and manifest["assured_count"]:
        write_assured_windows(manifest, args.windows_out, bin_ms=args.bin_ms, window_s=args.window_s)
    print(json.dumps({k: v for k, v in manifest.items() if k not in {"assured", "rejected", "duplicates"}}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
