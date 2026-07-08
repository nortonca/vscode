"""Cross-session per-channel response accumulator with FDR control.

The live CL1-2544-144 report is explicit that its per-channel map is ``n = 2,
single session`` and warns: *"reproduce the per-channel map across >= 3 sessions
(n >= 6/channel) with surrogate controls before naming any channel a responder"*
and *"no multiple-comparison correction is applied"*. A data-collection pipeline
that probes 59 channels every run needs a durable place to accumulate that
evidence and a principled gate for calling a channel a responder.

This module does three things the current pipeline does not:

1. **Accumulates** per-(stim_channel, readout_channel) response deltas across
   sessions into a persistent JSON ledger, so evidence compounds run over run
   instead of being recomputed from the latest session alone.
2. **Tests** each channel pair once it has enough observations: a two-sided
   t-test of its per-trial deltas against zero (the effect is "this channel's
   firing changes when that channel is stimulated").
3. **Corrects** for the fact that 59 channels are tested at once, via
   Benjamini-Hochberg FDR. A channel is only called a *responder* when it clears
   both a minimum-observation floor (default n >= 6, i.e. >= 3 sessions at
   2 trials) and FDR-adjusted q < 0.05.

Nothing here fabricates evidence: a channel with sub-threshold n is reported as
``insufficient_evidence``, not as a null responder, and the ledger records the
session ids that contributed so provenance is auditable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


CHANNEL_EVIDENCE_SCHEMA = "cl1_channel_evidence_ledger_v1"


@dataclass(frozen=True)
class ResponderPolicy:
    """Gate for calling a channel pair a reproducible responder."""

    min_observations: int = 6          # >= 3 sessions at 2 trials/session
    min_sessions: int = 3
    fdr_q: float = 0.05
    min_abs_effect_hz: float = 0.0     # optional effect-size floor


def _pair_key(stim_ch: int, readout_ch: int) -> str:
    return f"{int(stim_ch)}->{int(readout_ch)}"


def new_ledger() -> dict[str, Any]:
    return {"schema": CHANNEL_EVIDENCE_SCHEMA, "pairs": {}, "sessions": []}


def load_ledger(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return new_ledger()
    data = json.loads(path.read_text())
    data.setdefault("schema", CHANNEL_EVIDENCE_SCHEMA)
    data.setdefault("pairs", {})
    data.setdefault("sessions", [])
    return data


def save_ledger(ledger: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(ledger, indent=2, sort_keys=True))


def add_session_observations(
    ledger: dict[str, Any],
    *,
    session_id: str,
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fold one session's per-channel observations into the ledger.

    Each observation is ``{stim_channel, readout_channel, delta_rate_hz}`` — one
    row per probe trial. Re-adding the same ``session_id`` is idempotent (its old
    rows are dropped first) so a re-run does not double-count.
    """
    pairs = ledger["pairs"]
    # idempotency: strip any prior rows tagged with this session
    for pk, rec in pairs.items():
        keep = [(d, s) for d, s in zip(rec["deltas"], rec["session_ids"]) if s != session_id]
        rec["deltas"] = [d for d, _ in keep]
        rec["session_ids"] = [s for _, s in keep]
    for obs in observations:
        sc = int(obs["stim_channel"])
        rc = int(obs["readout_channel"])
        delta = float(obs["delta_rate_hz"])
        if not math.isfinite(delta):
            continue
        pk = _pair_key(sc, rc)
        rec = pairs.setdefault(pk, {"stim_channel": sc, "readout_channel": rc,
                                    "deltas": [], "session_ids": []})
        rec["deltas"].append(delta)
        rec["session_ids"].append(session_id)
    if session_id not in ledger["sessions"]:
        ledger["sessions"].append(session_id)
    return ledger


def observations_from_protocol_events(
    protocol_events: list[dict[str, Any]],
    *,
    own_channel_only: bool = False,
    min_readout_rate_floor_hz: float = 0.0,
) -> list[dict[str, Any]]:
    """Turn a completed scan's protocol events into per-(stim->readout) observations.

    Each protocol event (one per stimulated channel) carries per-readout-channel
    spike counts in ``pre_spike_count_by_channel`` / ``post_spike_count_by_channel``
    plus the pre/post window lengths. This expands the full stim x readout matrix
    of firing-rate deltas that the device captures every scan but did not, until
    now, fold into cross-session evidence.

    - ``own_channel_only``: keep only readout==stim (the "own-channel check"); by
      default the full matrix is emitted.
    - Readout channels with no spikes in either window are skipped (nothing to say).
    """
    obs: list[dict[str, Any]] = []
    for event in protocol_events:
        stim_ch = int(event.get("stim_channel", -1))
        if stim_ch < 0:
            continue
        pre_s = float(event.get("pre_stim_s") or 0.0)
        post_s = float(event.get("post_stim_s") or 0.0)
        if pre_s <= 0 or post_s <= 0:
            continue
        pre_by = event.get("pre_spike_count_by_channel") or {}
        post_by = event.get("post_spike_count_by_channel") or {}
        readouts = {int(k) for k in pre_by} | {int(k) for k in post_by}
        for ro in sorted(readouts):
            if own_channel_only and ro != stim_ch:
                continue
            pre_rate = float(pre_by.get(str(ro), 0)) / pre_s
            post_rate = float(post_by.get(str(ro), 0)) / post_s
            if pre_rate < min_readout_rate_floor_hz and post_rate < min_readout_rate_floor_hz:
                continue
            obs.append({
                "stim_channel": stim_ch,
                "readout_channel": ro,
                "delta_rate_hz": post_rate - pre_rate,
            })
    return obs


def fold_scan_into_ledger(
    ledger: dict[str, Any],
    *,
    session_id: str,
    protocol_events: list[dict[str, Any]],
    own_channel_only: bool = False,
    min_readout_rate_floor_hz: float = 0.0,
) -> dict[str, Any]:
    """Fold one completed scan's per-channel deltas into the evidence ledger.

    Thin, idempotent wrapper over :func:`observations_from_protocol_events` +
    :func:`add_session_observations`. Call this from the online loop right after a
    scan's protocol events are available (alongside the Thompson-sampling
    posterior update), so the full 59-channel scan accumulates cross-session
    evidence instead of being discarded after the latest run.
    """
    obs = observations_from_protocol_events(
        protocol_events,
        own_channel_only=own_channel_only,
        min_readout_rate_floor_hz=min_readout_rate_floor_hz,
    )
    return add_session_observations(ledger, session_id=session_id, observations=obs)


def update_ledger_file(
    path: str | Path,
    *,
    session_id: str,
    protocol_events: list[dict[str, Any]],
    own_channel_only: bool = False,
    min_readout_rate_floor_hz: float = 0.0,
) -> dict[str, Any]:
    """Load-fold-save the persistent ledger for one scan, returning the ledger.

    Convenience for the online loop: it reads the ledger at ``path`` (or creates
    one), folds this scan's protocol events under ``session_id`` (idempotent), and
    writes it back atomically-enough for a single-writer collection loop.
    """
    ledger = load_ledger(path)
    fold_scan_into_ledger(
        ledger, session_id=session_id, protocol_events=protocol_events,
        own_channel_only=own_channel_only, min_readout_rate_floor_hz=min_readout_rate_floor_hz,
    )
    save_ledger(ledger, path)
    return ledger


def _welch_t_vs_zero(x: np.ndarray) -> tuple[float, float]:
    """One-sample t-test of x against 0. Returns (t, two-sided p)."""
    n = x.size
    if n < 2:
        return float("nan"), float("nan")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    if sd == 0:
        # all identical: infinitely significant if nonzero, undefined if zero
        return (float("inf") if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
    t = mean / (sd / math.sqrt(n))
    # two-sided p via survival function of t-distribution (normal approx for n large,
    # exact via scipy when available)
    try:
        from scipy import stats  # type: ignore
        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    except Exception:
        # normal approximation fallback
        p = float(2.0 * 0.5 * math.erfc(abs(t) / math.sqrt(2.0)))
    return t, p


def _benjamini_hochberg(pvals: list[float]) -> list[float]:
    """BH-adjusted q-values, same order as input. NaNs pass through as NaN."""
    idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    m = len(idx)
    q = [float("nan")] * len(pvals)
    if m == 0:
        return q
    order = sorted(idx, key=lambda i: pvals[i])
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        k = m - rank + 1
        val = pvals[i] * m / k
        prev = min(prev, val)
        q[i] = min(prev, 1.0)
    return q


def evaluate_responders(
    ledger: dict[str, Any],
    *,
    policy: ResponderPolicy = ResponderPolicy(),
) -> dict[str, Any]:
    """Test every channel pair, apply FDR, and classify each as responder / null /
    insufficient_evidence.
    """
    rows = []
    testable = []
    for pk, rec in ledger["pairs"].items():
        deltas = np.asarray(rec["deltas"], dtype=float)
        n_obs = deltas.size
        n_sessions = len(set(rec["session_ids"]))
        row = {
            "pair": pk,
            "stim_channel": rec["stim_channel"],
            "readout_channel": rec["readout_channel"],
            "n_observations": int(n_obs),
            "n_sessions": int(n_sessions),
            "mean_delta_rate_hz": round(float(deltas.mean()), 4) if n_obs else None,
            "sd_delta_rate_hz": round(float(deltas.std(ddof=1)), 4) if n_obs > 1 else None,
        }
        enough = (n_obs >= policy.min_observations and n_sessions >= policy.min_sessions)
        if enough:
            t, p = _welch_t_vs_zero(deltas)
            row["t_stat"] = round(t, 4) if math.isfinite(t) else None
            row["p_value"] = round(p, 6) if math.isfinite(p) else None
            testable.append(row)
        else:
            row["classification"] = "insufficient_evidence"
        rows.append(row)

    # FDR across the testable pairs
    qvals = _benjamini_hochberg([r["p_value"] for r in testable])
    for r, q in zip(testable, qvals):
        r["q_value"] = round(q, 6) if math.isfinite(q) else None
        is_resp = (
            math.isfinite(q) and q < policy.fdr_q
            and abs(r["mean_delta_rate_hz"]) >= policy.min_abs_effect_hz
        )
        if is_resp:
            r["classification"] = "responder"
            r["direction"] = "excitation" if r["mean_delta_rate_hz"] > 0 else "suppression"
        else:
            r["classification"] = "null"

    responders = [r for r in rows if r.get("classification") == "responder"]
    responders.sort(key=lambda r: -abs(r["mean_delta_rate_hz"]))
    return {
        "schema": CHANNEL_EVIDENCE_SCHEMA,
        "policy": {
            "min_observations": policy.min_observations,
            "min_sessions": policy.min_sessions,
            "fdr_q": policy.fdr_q,
            "min_abs_effect_hz": policy.min_abs_effect_hz,
        },
        "n_pairs": len(rows),
        "n_testable": len(testable),
        "n_responders": len(responders),
        "n_insufficient": sum(1 for r in rows if r.get("classification") == "insufficient_evidence"),
        "n_sessions_total": len(ledger["sessions"]),
        "responders": responders,
        "pairs": sorted(rows, key=lambda r: (r["stim_channel"], r["readout_channel"])),
    }
