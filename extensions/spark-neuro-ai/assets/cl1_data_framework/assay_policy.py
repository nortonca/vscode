"""Health and cadence gate for explicit WGP-style assays."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
from typing import Any


DEFAULT_POLICY_PATH = "/var/lib/cl-export/assay_policy.json"
ADAPTIVE_WGP_SCHEMA = "cl1_adaptive_wgp_constrained_thompson_v1"


@dataclass(frozen=True)
class AssayPolicy:
    min_hours_between_assays: float = 6.0
    max_assays_per_24h: int = 2
    min_resting_sfr_ratio: float = 0.5
    max_resting_sfr_ratio: float = 3.0
    min_active_channel_ratio: float = 0.8
    active_channel_drop_consecutive_reads: int = 2
    require_health_state: bool = True
    max_health_age_hours: float = 12.0
    adaptive_cadence: bool = False
    adaptive_min_hours_between_assays: float = 0.5
    adaptive_max_assays_per_24h: int = 12
    adaptive_clean_min_resting_sfr_ratio: float = 0.85
    adaptive_clean_max_resting_sfr_ratio: float = 1.5
    adaptive_clean_min_active_channel_ratio: float = 0.9
    adaptive_watch_min_resting_sfr_ratio: float = 0.7
    adaptive_watch_max_resting_sfr_ratio: float = 2.0
    adaptive_watch_min_active_channel_ratio: float = 0.8


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def load_policy_state(path: str | Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"assays": [], "health": {}, "policy": asdict(AssayPolicy())}
    return json.loads(path.read_text(encoding="utf-8"))


def save_policy_state(state: dict[str, Any], path: str | Path = DEFAULT_POLICY_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def policy_from_state(state: dict[str, Any] | None = None) -> AssayPolicy:
    state = state or {}
    valid_fields = set(AssayPolicy.__dataclass_fields__)
    policy_data = {k: v for k, v in state.get("policy", {}).items() if k in valid_fields}
    return AssayPolicy(**policy_data)


def _recovery_is_clean(state: dict[str, Any], policy: AssayPolicy) -> tuple[bool, str]:
    history = state.get("adaptive_wgp", {}).get("health_history", [])
    if not history:
        return True, "no_prior_wgp_recovery"
    last = history[-1]
    status = str(last.get("recovery_status") or "")
    ratio_raw = last.get("recovery_sfr_ratio")
    if status not in {"recovered_clean_window", "unscored_no_baseline_spikes"}:
        return False, f"last_recovery_status={status or 'unknown'}"
    if ratio_raw is None:
        return True, "last_recovery_unscored"
    ratio = float(ratio_raw)
    if ratio < float(policy.min_resting_sfr_ratio) or ratio > float(policy.max_resting_sfr_ratio):
        return False, f"last_recovery_ratio={ratio:.3f}"
    return True, f"last_recovery_ratio={ratio:.3f}"


def effective_assay_cadence(state: dict[str, Any], policy: AssayPolicy) -> dict[str, Any]:
    """Return the active WGP cadence after passive-health adaptation.

    This only changes cooldown/count limits. The absolute passive SFR,
    active-channel, and recovery gates remain separate hard stops.
    """
    base = {
        "adaptive_cadence": bool(policy.adaptive_cadence),
        "health_class": "fixed",
        "min_hours_between_assays": float(policy.min_hours_between_assays),
        "max_assays_per_24h": int(policy.max_assays_per_24h),
        "reasons": ["adaptive_cadence_disabled"],
    }
    if not bool(policy.adaptive_cadence):
        return base

    health = state.get("health", {})
    ratio_raw = health.get("resting_sfr_ratio")
    active_raw = health.get("active_channel_ratio")
    if ratio_raw is None:
        return {
            **base,
            "health_class": "unscored",
            "reasons": ["missing_passive_sfr_ratio"],
        }

    ratio = float(ratio_raw)
    active_ratio = float(active_raw) if active_raw is not None else None
    recovery_clean, recovery_reason = _recovery_is_clean(state, policy)
    clean = (
        recovery_clean
        and float(policy.adaptive_clean_min_resting_sfr_ratio)
        <= ratio
        <= float(policy.adaptive_clean_max_resting_sfr_ratio)
        and (active_ratio is None or active_ratio >= float(policy.adaptive_clean_min_active_channel_ratio))
    )
    watch = (
        recovery_clean
        and float(policy.adaptive_watch_min_resting_sfr_ratio)
        <= ratio
        <= float(policy.adaptive_watch_max_resting_sfr_ratio)
        and (active_ratio is None or active_ratio >= float(policy.adaptive_watch_min_active_channel_ratio))
    )

    if clean:
        return {
            **base,
            "health_class": "clean_accelerated",
            "min_hours_between_assays": float(policy.adaptive_min_hours_between_assays),
            "max_assays_per_24h": int(policy.adaptive_max_assays_per_24h),
            "reasons": [
                f"passive_sfr_ratio={ratio:.3f}",
                f"active_channel_ratio={active_ratio:.3f}" if active_ratio is not None else "active_channel_ratio=unscored",
                recovery_reason,
            ],
        }
    if watch:
        return {
            **base,
            "health_class": "watch_conservative",
            "min_hours_between_assays": max(
                float(policy.min_hours_between_assays),
                float(policy.adaptive_min_hours_between_assays) * 2.0,
            ),
            "max_assays_per_24h": max(int(policy.max_assays_per_24h), int(policy.adaptive_max_assays_per_24h) // 2),
            "reasons": [
                f"passive_sfr_ratio={ratio:.3f}",
                f"active_channel_ratio={active_ratio:.3f}" if active_ratio is not None else "active_channel_ratio=unscored",
                recovery_reason,
            ],
        }

    return {
        **base,
        "health_class": "marginal_slowed",
        "min_hours_between_assays": max(
            float(policy.min_hours_between_assays),
            float(policy.adaptive_min_hours_between_assays) * 4.0,
        ),
        "max_assays_per_24h": max(1, int(policy.max_assays_per_24h)),
        "reasons": [
            f"passive_sfr_ratio={ratio:.3f}",
            f"active_channel_ratio={active_ratio:.3f}" if active_ratio is not None else "active_channel_ratio=unscored",
            recovery_reason,
        ],
    }


def update_policy_state(
    *,
    path: str | Path = DEFAULT_POLICY_PATH,
    policy: AssayPolicy,
) -> dict[str, Any]:
    state = load_policy_state(path)
    state["policy"] = asdict(policy)
    save_policy_state(state, path)
    return state


def _adaptive_state(state: dict[str, Any]) -> dict[str, Any]:
    adaptive = state.setdefault("adaptive_wgp", {})
    adaptive.setdefault("schema", ADAPTIVE_WGP_SCHEMA)
    adaptive.setdefault("strategy", "constrained_thompson_sampling")
    adaptive.setdefault("channel_posteriors", {})
    adaptive.setdefault("selection_history", [])
    adaptive.setdefault("health_history", [])
    return adaptive


def _posterior_for(adaptive: dict[str, Any], channel: int) -> dict[str, Any]:
    posteriors = adaptive.setdefault("channel_posteriors", {})
    key = str(int(channel))
    posterior = posteriors.setdefault(
        key,
        {
            "channel": int(channel),
            "response_alpha": 1.0,
            "response_beta": 1.0,
            "safety_alpha": 4.0,
            "safety_beta": 1.0,
            "trials": 0,
            "response_successes": 0,
            "safety_failures": 0,
            "mean_abs_delta_rate_hz": 0.0,
            "last_effect_direction": "",
            "last_selected_at": "",
            "blocked_until": "",
        },
    )
    posterior["channel"] = int(channel)
    return posterior


def select_adaptive_wgp_channels(
    state: dict[str, Any],
    *,
    candidates: list[int],
    max_channels: int,
    exploration_fraction: float = 0.25,
    at: datetime | None = None,
    rng_seed: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Choose WGP stimulation channels with constrained Thompson sampling.

    This is an optimizer only within the safety envelope. It never changes the
    hard assay health gate, current/frequency limits, or measured recovery gate.
    """
    at = at or now_utc()
    adaptive = _adaptive_state(state)
    rng = random.Random(rng_seed)
    clean_candidates = sorted({int(ch) for ch in candidates})
    max_channels = max(1, min(int(max_channels), len(clean_candidates)))
    exploration_fraction = min(1.0, max(0.0, float(exploration_fraction)))

    scored: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for channel in clean_candidates:
        posterior = _posterior_for(adaptive, channel)
        blocked_until = _parse_time(posterior.get("blocked_until"))
        if blocked_until is not None and blocked_until > at:
            blocked.append({"channel": channel, "blocked_until": blocked_until.isoformat()})
            continue
        response_sample = rng.betavariate(float(posterior["response_alpha"]), float(posterior["response_beta"]))
        safety_sample = rng.betavariate(float(posterior["safety_alpha"]), float(posterior["safety_beta"]))
        trials = int(posterior.get("trials") or 0)
        novelty = 1.0 / float(trials + 1)
        score = (0.72 * response_sample * safety_sample) + (0.28 * novelty)
        scored.append({
            "channel": channel,
            "score": score,
            "response_sample": response_sample,
            "safety_sample": safety_sample,
            "trials": trials,
        })

    if not scored:
        decision = {
            "schema": ADAPTIVE_WGP_SCHEMA,
            "strategy": "constrained_thompson_sampling",
            "selected_channels": [],
            "blocked_channels": blocked,
            "reason": "all_candidate_channels_temporarily_blocked",
            "selected_at": at.isoformat(),
        }
        adaptive["last_selection"] = decision
        return [], decision

    untried = [item for item in scored if int(item["trials"]) == 0]
    rng.shuffle(untried)
    explore_count = min(len(untried), int(round(float(max_channels) * exploration_fraction)))
    if untried and explore_count < 1:
        explore_count = 1
    selected_items = untried[:explore_count]
    selected_channels = {int(item["channel"]) for item in selected_items}
    exploit_items = sorted(
        (item for item in scored if int(item["channel"]) not in selected_channels),
        key=lambda item: float(item["score"]),
        reverse=True,
    )
    for item in exploit_items:
        if len(selected_items) >= max_channels:
            break
        selected_items.append(item)
        selected_channels.add(int(item["channel"]))

    selected_items = sorted(selected_items, key=lambda item: int(item["channel"]))
    selected = [int(item["channel"]) for item in selected_items]
    for channel in selected:
        _posterior_for(adaptive, channel)["last_selected_at"] = at.isoformat()
    decision = {
        "schema": ADAPTIVE_WGP_SCHEMA,
        "strategy": "constrained_thompson_sampling",
        "selected_at": at.isoformat(),
        "selected_channels": selected,
        "candidate_count": len(clean_candidates),
        "max_channels": max_channels,
        "exploration_fraction": exploration_fraction,
        "blocked_channels": blocked,
        "sampled_scores": [
            {
                "channel": int(item["channel"]),
                "score": round(float(item["score"]), 6),
                "response_sample": round(float(item["response_sample"]), 6),
                "safety_sample": round(float(item["safety_sample"]), 6),
                "trials": int(item["trials"]),
            }
            for item in selected_items
        ],
        "health_gate": "separate_clean_window_passive_only",
    }
    adaptive["last_selection"] = decision
    adaptive.setdefault("selection_history", []).append(decision)
    adaptive["selection_history"] = adaptive["selection_history"][-128:]
    return selected, decision


def record_adaptive_wgp_result(
    state: dict[str, Any],
    *,
    protocol_events: list[dict[str, Any]],
    recovery_health: dict[str, Any],
    path: str | Path,
    completed_at: datetime | None = None,
) -> dict[str, Any]:
    completed_at = completed_at or now_utc()
    adaptive = _adaptive_state(state)
    ratio = recovery_health.get("recovery_sfr_ratio")
    status = str(recovery_health.get("recovery_status") or "")
    recovery_ok = status in {"recovered_clean_window", "unscored_no_baseline_spikes"}
    if ratio is not None:
        ratio_f = float(ratio)
        recovery_ok = recovery_ok and 0.5 <= ratio_f <= 3.0
    updates: list[dict[str, Any]] = []
    for event in protocol_events:
        channel = int(event.get("stim_channel", -1))
        if channel < 0:
            continue
        posterior = _posterior_for(adaptive, channel)
        pre_s = max(1e-9, float(event.get("pre_stim_s") or 0.0))
        post_s = max(1e-9, float(event.get("post_stim_s") or 0.0))
        pre_rate = float(event.get("pre_spike_count") or 0.0) / pre_s
        post_rate = float(event.get("post_spike_count") or 0.0) / post_s
        delta = post_rate - pre_rate
        abs_delta = abs(delta)
        min_effect = max(0.05, abs(pre_rate) * 0.2)
        response_success = abs_delta >= min_effect
        trials = int(posterior.get("trials") or 0) + 1
        successes = int(posterior.get("response_successes") or 0) + (1 if response_success else 0)
        old_mean = float(posterior.get("mean_abs_delta_rate_hz") or 0.0)
        posterior["trials"] = trials
        posterior["response_successes"] = successes
        posterior["response_alpha"] = float(posterior.get("response_alpha") or 1.0) + (1.0 if response_success else 0.0)
        posterior["response_beta"] = float(posterior.get("response_beta") or 1.0) + (0.0 if response_success else 1.0)
        posterior["mean_abs_delta_rate_hz"] = old_mean + ((abs_delta - old_mean) / float(trials))
        posterior["last_effect_direction"] = "increase" if delta > 0 else "decrease" if delta < 0 else "flat"
        posterior["last_completed_at"] = completed_at.isoformat()
        if recovery_ok:
            posterior["safety_alpha"] = float(posterior.get("safety_alpha") or 1.0) + 1.0
            posterior["blocked_until"] = ""
        else:
            posterior["safety_beta"] = float(posterior.get("safety_beta") or 1.0) + 1.0
            posterior["safety_failures"] = int(posterior.get("safety_failures") or 0) + 1
            rest_hours = 24.0 if status == "hyperexcitable_halt_future_stim" else 6.0
            posterior["blocked_until"] = (completed_at + timedelta(hours=rest_hours)).isoformat()
        updates.append({
            "channel": channel,
            "response_success": response_success,
            "pre_rate_hz": pre_rate,
            "post_rate_hz": post_rate,
            "delta_rate_hz": delta,
            "recovery_ok": recovery_ok,
        })

    health_entry = {
        "completed_at": completed_at.isoformat(),
        "path": str(path),
        "recovery_status": status,
        "recovery_sfr_ratio": ratio,
        "updated_channels": sorted({int(item["channel"]) for item in updates}),
    }
    adaptive.setdefault("health_history", []).append(health_entry)
    adaptive["health_history"] = adaptive["health_history"][-128:]
    adaptive["updated_at"] = completed_at.isoformat()
    return {
        "schema": ADAPTIVE_WGP_SCHEMA,
        "strategy": "constrained_thompson_sampling",
        "path": str(path),
        "completed_at": completed_at.isoformat(),
        "recovery_ok": recovery_ok,
        "recovery_status": status,
        "recovery_sfr_ratio": ratio,
        "updates": updates,
    }


def record_rest_health(
    *,
    resting_sfr_hz: float | None,
    baseline_sfr_hz: float | None,
    active_channel_count: int | None = None,
    baseline_active_channel_count: int | None = None,
    channel_count: int | None = None,
    duration_s: float | None = None,
    spike_count: int | None = None,
    path: str | Path = DEFAULT_POLICY_PATH,
    timestamp: datetime | None = None,
) -> None:
    state = load_policy_state(path)
    if resting_sfr_hz is None or baseline_sfr_hz in (None, 0):
        return
    ts = timestamp or now_utc()
    ratio = float(resting_sfr_hz) / float(baseline_sfr_hz)
    existing = state.get("health", {})
    if baseline_active_channel_count is None:
        baseline_active_channel_count = existing.get("baseline_active_channel_count")
    if baseline_active_channel_count is None and active_channel_count is not None:
        baseline_active_channel_count = int(active_channel_count)
    active_ratio = None
    if active_channel_count is not None and baseline_active_channel_count not in (None, 0):
        active_ratio = float(active_channel_count) / float(baseline_active_channel_count)
    state["health"] = {
        "updated_at": ts.isoformat(),
        "resting_sfr_hz": float(resting_sfr_hz),
        "baseline_sfr_hz": float(baseline_sfr_hz),
        "resting_sfr_ratio": ratio,
        "active_channel_count": int(active_channel_count) if active_channel_count is not None else None,
        "baseline_active_channel_count": int(baseline_active_channel_count) if baseline_active_channel_count is not None else None,
        "active_channel_ratio": active_ratio,
        "channel_count": int(channel_count) if channel_count is not None else None,
        "duration_s": float(duration_s) if duration_s is not None else None,
        "spike_count": int(spike_count) if spike_count is not None else None,
        "health_gate": "clean_window_passive_only",
        "guideline_version": "wgp_wetware_guidelines_v2.2",
    }
    state.setdefault("health_log", []).append(dict(state["health"]))
    state["health_log"] = state["health_log"][-256:]
    save_policy_state(state, path)


def assay_allowed(
    *,
    state: dict[str, Any] | None = None,
    policy: AssayPolicy | None = None,
    at: datetime | None = None,
) -> tuple[bool, str]:
    state = state or {"assays": [], "health": {}}
    policy = policy or policy_from_state(state)
    at = at or now_utc()
    assays = [_parse_time(item.get("completed_at") or item.get("started_at")) for item in state.get("assays", [])]
    assays = [x for x in assays if x is not None]

    health = state.get("health", {})
    ratio = health.get("resting_sfr_ratio")
    updated_at = _parse_time(health.get("updated_at"))
    if policy.require_health_state and (ratio is None or updated_at is None):
        return False, "no recent resting health state; collect resting data before WGP-style assay"
    if updated_at is not None:
        max_age = timedelta(hours=float(policy.max_health_age_hours))
        if at - updated_at > max_age:
            return False, f"resting health state is older than {max_age}; collect rest before assay"
    if ratio is not None:
        ratio = float(ratio)
        if ratio < float(policy.min_resting_sfr_ratio):
            return False, f"resting SFR ratio {ratio:.3f} below healthy lower gate"
        if ratio > float(policy.max_resting_sfr_ratio):
            return False, f"resting SFR ratio {ratio:.3f} above healthy upper gate"
    active_ratio = health.get("active_channel_ratio")
    if active_ratio is not None:
        active_ratio = float(active_ratio)
        if active_ratio < float(policy.min_active_channel_ratio):
            required = max(1, int(policy.active_channel_drop_consecutive_reads))
            recent_health = state.get("health_log", [])[-required:]
            low_reads = [
                item for item in recent_health
                if item.get("active_channel_ratio") is not None
                and float(item["active_channel_ratio"]) < float(policy.min_active_channel_ratio)
            ]
            if len(low_reads) >= required:
                return False, (
                    f"sustained active-channel ratio {active_ratio:.3f} below WGP clean-window gate "
                    f"({required} consecutive passive reads)"
                )

    cadence = effective_assay_cadence(state, policy)
    min_hours = float(cadence["min_hours_between_assays"])
    max_per_24h = int(cadence["max_assays_per_24h"])
    cadence_detail = (
        f"cadence={cadence['health_class']} "
        f"min_hours={min_hours:g} max_24h={max_per_24h}"
    )
    if assays:
        last = max(assays)
        elapsed = at - last
        min_elapsed = timedelta(hours=min_hours)
        if elapsed < min_elapsed:
            remaining = min_elapsed - elapsed
            return False, f"cooldown active; {remaining} remains before next WGP-style assay ({cadence_detail})"

    cutoff = at - timedelta(hours=24)
    recent = [x for x in assays if x >= cutoff]
    if len(recent) >= max_per_24h:
        return False, f"daily assay limit reached ({len(recent)}/{max_per_24h}; {cadence_detail})"

    return True, f"assay allowed ({cadence_detail})"


def record_assay(
    *,
    mode: str,
    path: str | Path,
    state_path: str | Path = DEFAULT_POLICY_PATH,
    started_at: datetime | None = None,
    completed_at: datetime | None = None,
    policy: AssayPolicy | None = None,
) -> None:
    state = load_policy_state(state_path)
    started_at = started_at or now_utc()
    completed_at = completed_at or now_utc()
    state.setdefault("assays", []).append({
        "mode": mode,
        "path": str(path),
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
    })
    state["policy"] = asdict(policy or policy_from_state(state))
    save_policy_state(state, state_path)
