"""Refresh BioLLM trainer-facing CL1 window artifacts from upload state."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from .preprocess import preprocess_to_hdf5

ARTIFACT_MANIFEST_SCHEMA = "cl1_training_artifact_manifest_v1"


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _state_sources(state_path: str | Path | None) -> tuple[list[Path], list[str]]:
    if state_path is None:
        return [], []
    state = _read_json(state_path)
    sources: list[Path] = []
    missing: list[str] = []
    for raw_path in state.get("uploaded", {}):
        path = Path(raw_path)
        if path.exists() and path.is_file():
            sources.append(path)
        else:
            missing.append(str(path))
    return sources, missing


def _state_fingerprint(
    *,
    real_state_path: str | Path | None,
    synthetic_state_path: str | Path | None,
    bin_ms: float,
    window_s: float,
    include_combined: bool,
) -> str:
    payload: dict[str, Any] = {
        "bin_ms": float(bin_ms),
        "window_s": float(window_s),
        "include_combined": bool(include_combined),
        "states": {},
    }
    for label, state_path in (("real", real_state_path), ("synthetic", synthetic_state_path)):
        if state_path is None:
            payload["states"][label] = None
            continue
        state_path = Path(state_path)
        payload["states"][label] = {
            "path": str(state_path),
            "json": _read_json(state_path),
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _manifest_is_current(manifest: dict[str, Any], *, fingerprint: str) -> bool:
    if manifest.get("state_fingerprint") != fingerprint:
        return False
    for artifact in manifest.get("artifacts", {}).values():
        path = artifact.get("path") if isinstance(artifact, dict) else None
        if not path or not Path(path).exists():
            return False
    return True


def _signal_yield_summary(sources: list[Path]) -> dict[str, Any]:
    """Per-recording significance-tested yield for a set of source recordings.

    Runs :func:`cl1_data_framework.stim_response.analyze_stim_response` on each
    source so the manifest records which recordings actually carry statistically
    significant stimulus-response signal — making ``carries_signal`` a first-class
    field the trainer can filter on, rather than trusting the training lane alone.
    Non-stim recordings are counted separately; a per-file failure is tolerated.
    """
    from .stim_response import analyze_stim_response

    per_recording: list[dict[str, Any]] = []
    n_stim = 0
    n_signal = 0
    for src in sources:
        try:
            r = analyze_stim_response(src)
        except Exception as exc:
            per_recording.append({"source": str(src), "error": str(exc)})
            continue
        is_stim = bool(r.get("is_stim_assay"))
        carries = bool(r.get("yield", {}).get("carries_signal")) if is_stim else False
        n_stim += int(is_stim)
        n_signal += int(carries)
        per_recording.append({
            "source": str(src),
            "is_stim_assay": is_stim,
            "carries_signal": carries,
            "tonic_significant": bool(r.get("tonic", {}).get("significant_05")) if r.get("tonic") else False,
            "phasic_significant": bool(r.get("phasic", {}).get("significant_05")) if r.get("phasic") else False,
            "tonic_pct_change": (r.get("tonic") or {}).get("pct_change"),
            "tonic_permutation_p": (r.get("tonic") or {}).get("permutation_p"),
            "phasic_surrogate_p": (r.get("phasic") or {}).get("surrogate_p"),
        })
    return {
        "n_recordings": len(sources),
        "n_stim_assays": n_stim,
        "n_carrying_signal": n_signal,
        "signal_carrying_sources": [
            p["source"] for p in per_recording if p.get("carries_signal")
        ],
        "per_recording": per_recording,
    }


def _hdf5_quality_summary(path: str | Path) -> dict[str, Any]:
    import h5py  # type: ignore

    with h5py.File(path, "r") as h5:
        summary = json.loads(h5["quality_summary_json"][()].decode("utf-8"))
        return {
            "path": str(path),
            "size_bytes": Path(path).stat().st_size,
            "schema": str(h5.attrs.get("schema", "")),
            "quality_schema": str(h5.attrs.get("quality_schema", "")),
            "source_count": int(h5.attrs.get("source_count", 0)),
            "window_count": int(h5.attrs.get("window_count", 0)),
            "eligible_window_count": int(h5.attrs.get("eligible_window_count", 0)),
            "quality_summary": summary,
        }


def _write_artifact(
    name: str,
    sources: list[Path],
    *,
    out_dir: Path,
    bin_ms: float,
    window_s: float,
) -> dict[str, Any] | None:
    if not sources:
        return None
    path = out_dir / f"{name}.h5"
    preprocess_to_hdf5(sources, path, bin_ms=bin_ms, window_s=window_s)
    return _hdf5_quality_summary(path)


def refresh_training_artifacts(
    *,
    real_state_path: str | Path | None,
    synthetic_state_path: str | Path | None,
    out_dir: str | Path,
    bin_ms: float = 20.0,
    window_s: float = 1.0,
    include_combined: bool = True,
    skip_if_current: bool = False,
    analyze_signal_yield: bool = False,
) -> dict[str, Any]:
    """Rebuild trainer-ready window artifacts from uploader state files.

    When ``analyze_signal_yield`` is set, each real source is additionally run
    through the peri-stimulus significance analysis and the manifest records a
    ``signal_yield`` block (per-recording ``carries_signal`` plus aggregate
    counts), so the trainer can filter to recordings that actually carry signal.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "training_artifacts_manifest.json"
    fingerprint = _state_fingerprint(
        real_state_path=real_state_path,
        synthetic_state_path=synthetic_state_path,
        bin_ms=bin_ms,
        window_s=window_s,
        include_combined=include_combined,
    )
    if skip_if_current and manifest_path.exists():
        existing = _read_json(manifest_path)
        if _manifest_is_current(existing, fingerprint=fingerprint):
            existing["manifest_path"] = str(manifest_path)
            existing["skipped"] = True
            existing["skip_reason"] = "state_fingerprint_current"
            return existing

    real_sources, missing_real = _state_sources(real_state_path)
    synthetic_sources, missing_synthetic = _state_sources(synthetic_state_path)

    artifacts: dict[str, Any] = {}
    real_artifact = _write_artifact("real_state_tracked_windows", real_sources, out_dir=out_dir, bin_ms=bin_ms, window_s=window_s)
    if real_artifact:
        artifacts["real"] = real_artifact
    synthetic_artifact = _write_artifact(
        "synthetic_state_tracked_windows",
        synthetic_sources,
        out_dir=out_dir,
        bin_ms=bin_ms,
        window_s=window_s,
    )
    if synthetic_artifact:
        artifacts["synthetic"] = synthetic_artifact
    if include_combined:
        combined = real_sources + synthetic_sources
        combined_artifact = _write_artifact("combined_state_tracked_windows", combined, out_dir=out_dir, bin_ms=bin_ms, window_s=window_s)
        if combined_artifact:
            artifacts["combined"] = combined_artifact

    signal_yield = _signal_yield_summary(real_sources) if analyze_signal_yield else None

    manifest = {
        "schema": ARTIFACT_MANIFEST_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bin_ms": float(bin_ms),
        "window_s": float(window_s),
        "real_state_path": str(real_state_path) if real_state_path is not None else "",
        "synthetic_state_path": str(synthetic_state_path) if synthetic_state_path is not None else "",
        "state_fingerprint": fingerprint,
        "skipped": False,
        "real_source_count": len(real_sources),
        "synthetic_source_count": len(synthetic_sources),
        "missing_real_sources": missing_real,
        "missing_synthetic_sources": missing_synthetic,
        "signal_yield": signal_yield,
        "artifacts": artifacts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh CL1 BioLLM trainer artifacts from uploader state files.")
    parser.add_argument("--real-state", default="/home/labuser/.local/state/cl-export/uploaded.json")
    parser.add_argument("--synthetic-state", default="/home/labuser/.local/state/cl-export/synthetic_uploaded.json")
    parser.add_argument("--out-dir", default="/home/labuser/cl-export/artifacts/cl1_windows")
    parser.add_argument("--bin-ms", type=float, default=20.0)
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--no-combined", action="store_true")
    parser.add_argument("--skip-if-current", action="store_true")
    parser.add_argument("--analyze-signal-yield", action="store_true",
                        help="run peri-stimulus significance analysis on each real "
                             "source and record carries_signal in the manifest")
    args = parser.parse_args(argv)
    manifest = refresh_training_artifacts(
        real_state_path=args.real_state,
        synthetic_state_path=args.synthetic_state,
        out_dir=args.out_dir,
        bin_ms=args.bin_ms,
        window_s=args.window_s,
        include_combined=not args.no_combined,
        skip_if_current=args.skip_if_current,
        analyze_signal_yield=args.analyze_signal_yield,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
