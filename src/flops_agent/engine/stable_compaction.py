"""Generation-scoped context projections. No persistence or provider dependencies.

Canonical history is an append-only input. A generation records decisions, not
rewritten messages. Unlisted (new) tool results always receive their first-use
budget; only an explicitly committed compaction can age retained tool results.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union, cast, overload

from typing_extensions import override

from .compaction import (
    CompactionPolicy, ContextProjection, FormatMetadata, ProjectionConfig,
    SUMMARY_SYSTEM_TAG, adjust_tail_start_for_tool_protocol,
    build_context_projection,
    content_text_and_image_count, format_reinject_system_content,
    gather_recent_tool_results_for_reinject,
    _projected_message_weight, _projection_wire_tokens,  # pyright: ignore[reportPrivateUsage] -- shared engine accounting primitives
)
from ..seams.compaction_store import CompactionRecord

STRATEGY_VERSION = "stable-tool-generations-v1"
STATE_KEY = "context_projection_state_v1"


class ProjectionFailure(ValueError):
    """A safe, content-free reason to keep the previous generation / refuse send."""


@dataclass
class SummaryFoldTelemetry:
    """Content-free counters for one logical summary task.

    The product layer may persist these values.  They deliberately contain no
    transcript, summary, exception text, or provider credentials.
    """

    model_calls: int = 0
    segmented_calls: int = 0
    split_events: int = 0
    max_depth: int = 0
    initial_overflow: bool = False


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


_NON_SERIALIZABLE_PROJECTION_FIELDS = frozenset({
    "sanitize_tool_content",
    "sanitize_tool_text",
    "user_soft_trim_exempt_predicate",
})
#: Fields whose default matches the v0.3.0 schema-v1 wire contract. Omitting
#: them when equal to their default keeps serialized ``parameters`` and
#: ``parameters_sha256`` byte-identical for v0.3.0 rollback / mixed deploys,
#: while any non-default value is persisted explicitly so new semantics are
#: never silently dropped or falsely marked v0.3.0-compatible.
_OMIT_IF_DEFAULT_PROJECTION_FIELDS: Dict[str, Any] = {
    "user_soft_trim_exempt_field": "isMeta",
}
_VALID_SERIALIZED_PROJECTION_FIELDS = frozenset(
    f.name for f in fields(ProjectionConfig)
    if f.name not in _NON_SERIALIZABLE_PROJECTION_FIELDS
)


def parameters(config: ProjectionConfig, policy: CompactionPolicy) -> Dict[str, Any]:
    projection: Dict[str, Any] = {}
    for field in fields(ProjectionConfig):
        if field.name in _NON_SERIALIZABLE_PROJECTION_FIELDS:
            continue
        value = getattr(config, field.name)
        if not callable(value):
            if (
                field.name in _OMIT_IF_DEFAULT_PROJECTION_FIELDS
                and value == _OMIT_IF_DEFAULT_PROJECTION_FIELDS[field.name]
            ):
                continue
            projection[field.name] = sorted(cast(frozenset[str], value)) if isinstance(value, frozenset) else value
    return {"projection": projection, "compaction": asdict(policy), "renderer": STRATEGY_VERSION}


def tool_identity(index: int, message: Dict[str, Any]) -> str:
    # Do not use a DB msg_id: it may be assigned after the first request.
    return digest([index, message.get("role"), message.get("tool_call_id")])


_DIGEST_KEYS = ("role", "content", "tool_calls", "tool_call_id", "reasoning_content", "thinking", "reasoning")
#: Fields a persistence layer may materialize as explicit ``None`` on reload.
_NULLABLE_DIGEST_KEYS = ("content", "tool_calls", "tool_call_id", "reasoning_content")
HISTORY_DIGEST_VERSION = 2
#: Identity-chain digests. Each message contributes only the persistence layer's
#: identity for it (the field named by ``state["history_identity_field"]``), never
#: its content. Sound only when the persistence layer guarantees that one identity
#: never names two different model-visible contents, i.e. it issues a new identity
#: whenever such content changes. Nothing derived from message bodies is recorded.
IDENTITY_DIGEST_VERSION = 3
#: Digest versions that authenticate the summarized prefix.
VERIFIED_DIGEST_VERSIONS = (HISTORY_DIGEST_VERSION, IDENTITY_DIGEST_VERSION)
#: Older summary checkpoints kept for safe fallback after a rewrite of summarized history.
SUMMARY_CHECKPOINT_LIMIT = 16
_CHAIN_SEED = hashlib.sha256(b"flops-history-chain-v2").hexdigest()


def history_digest(messages: Sequence[Dict[str, Any]]) -> str:
    """Version-1 digest. Key presence matters, so ``{"content": None}`` differs from ``{}``.

    Kept byte-for-byte: committed v1 generations and other stored identities
    (for example product run boundaries) were hashed with it. New generations
    use :func:`history_digest_v2`.
    """
    # Exclude usage, persisted IDs and transport metadata added after a send.
    return digest([{key: msg[key] for key in _DIGEST_KEYS if key in msg} for msg in messages])


def _canonical_message(message: Dict[str, Any]) -> Dict[str, Any]:
    # A missing key and an explicit None are the same fact: an in-memory turn and
    # its storage round trip must hash identically.
    return {key: message[key] for key in _DIGEST_KEYS if message.get(key) is not None}


def message_identity(message: Dict[str, Any], identity_field: str) -> Optional[str]:
    """The persistence identity a message carries, or ``None`` before it is assigned."""
    value = message.get(identity_field)
    return value if isinstance(value, str) and value else None


#: Stand-in for a message that has no persistence identity yet (an uncommitted
#: in-memory tail turn). Content-free, so such a turn changes the chain only
#: when it later receives its identity.
_PENDING_IDENTITY_DIGEST = digest(["pending-identity"])


def message_digest(message: Dict[str, Any], identity_field: Optional[str] = None) -> str:
    """Digest of one message: model-visible fields (v2) or its identity (v3)."""
    if identity_field is not None:
        identity = message_identity(message, identity_field)
        return digest(["identity", identity]) if identity is not None else _PENDING_IDENTITY_DIGEST
    return digest(_canonical_message(message))


def _chain_step(previous: str, message: Dict[str, Any], identity_field: Optional[str] = None) -> str:
    return hashlib.sha256(bytes.fromhex(previous)
                          + bytes.fromhex(message_digest(message, identity_field))).hexdigest()


def chain_digest(messages: Sequence[Dict[str, Any]], start: int = 0, end: Optional[int] = None,
                 *, seed: Optional[str] = None, identity_field: Optional[str] = None) -> str:
    """Resumable digest of ``messages[start:end]`` (v2 content, or v3 with ``identity_field``).

    ``chain_digest(m, a, c) == chain_digest(m, b, c, seed=chain_digest(m, a, b))``,
    so a verified prefix digest can be extended without rehashing the prefix.
    """
    value = seed or _CHAIN_SEED
    hi = len(messages) if end is None else min(end, len(messages))
    for i in range(max(0, start), hi):
        value = _chain_step(value, messages[i], identity_field)
    return value


def chain_digests_at(messages: Sequence[Dict[str, Any]], ends: List[int], *,
                     identity_field: Optional[str] = None) -> Dict[int, str]:
    """Prefix digests ``chain_digest(messages, 0, e)`` for every ``e`` in one pass."""
    wanted = sorted({e for e in ends if 0 <= e <= len(messages)})
    out: Dict[int, str] = {}
    value, position = _CHAIN_SEED, 0
    for end in wanted:
        for i in range(position, end):
            value = _chain_step(value, messages[i], identity_field)
        position = end
        out[end] = value
    return out


def identity_field_of(state: Dict[str, Any]) -> Optional[str]:
    """The identity field a v3 generation hashes, or ``None`` for content digests."""
    if state.get("history_digest_version") != IDENTITY_DIGEST_VERSION:
        return None
    field = state.get("history_identity_field")
    if not isinstance(field, str) or not field:
        raise ProjectionFailure("context_identity_field_missing")
    return field


def _require_identities(messages: Sequence[Dict[str, Any]], end: int, identity_field: Optional[str],
                        *, start: int = 0) -> None:
    """A verified identity prefix must consist of committed (identified) messages."""
    if identity_field is None:
        return
    hi = min(end, len(messages))
    for i in range(max(0, start), hi):
        if message_identity(messages[i], identity_field) is None:
            raise ProjectionFailure("history_identity_incomplete")


def history_digest_v2(messages: Sequence[Dict[str, Any]]) -> str:
    return chain_digest(messages)


@dataclass(frozen=True)
class HistoryVerdict:
    """Outcome of comparing current history with a committed generation.

    ``match``: unchanged.  ``tail_rewritten``: only messages after the summary
    boundary changed (summary still exact).  ``prefix_changed``: summarized
    history changed; ``fallback`` is the newest still-exact older checkpoint or
    ``None`` (no summary is valid).  ``unverifiable``: a v1 generation has no
    prefix digest, so a rewrite cannot be proven to spare summarized history.
    """

    status: str
    legacy: bool
    fallback: Optional[Dict[str, Any]] = None


def _legacy_views(messages: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    # v1 hashes were taken either from storage reloads (nullable columns present as
    # None) or from in-memory turns (keys absent); accept either uniform shape.
    raw = list(messages)
    as_storage = [{**{key: None for key in _NULLABLE_DIGEST_KEYS}, **msg} for msg in raw]
    stripped = [_canonical_message(msg) for msg in raw]
    # Runner-built turns: a tool-call reply without text carries an explicit
    # ``content: None`` while the other nullable keys are absent.
    runner = [{**m, "content": None} if m.get("role") == "assistant" and m.get("tool_calls")
              and "content" not in m else m for m in stripped]
    return [raw, as_storage, stripped, runner]


def history_matches(state: Dict[str, Any], messages: Sequence[Dict[str, Any]]) -> bool:
    """Check the committed tail and its immediate predecessor."""
    count, start = int(state["boundary_count"]), int(state["tail_start"])
    if len(messages) < count or not 0 <= start <= count:
        return False
    if state.get("history_digest_version") in VERIFIED_DIGEST_VERSIONS:
        field = identity_field_of(state)
        if chain_digest(messages, start, count, identity_field=field) != state["boundary_history_sha256"]:
            return False
        last = state.get("prefix_last_message_sha256")
        return start == 0 or last is None or message_digest(messages[start - 1], field) == last
    expected = state["boundary_history_sha256"]
    tail_slice = [messages[i] for i in range(start, count)]
    return any(history_digest(view) == expected for view in _legacy_views(tail_slice))


PrefixSource = Optional[Callable[[], Sequence[Dict[str, Any]]]]


def _full(messages: Sequence[Dict[str, Any]], prefix_messages: PrefixSource) -> Sequence[Dict[str, Any]]:
    """Fully prepared history (e.g. completely decrypted) for prefix digests."""
    full = prefix_messages() if prefix_messages is not None else messages
    if len(full) != len(messages):
        raise ProjectionFailure("prefix_view_length_mismatch")
    return full


def check_history(state: Dict[str, Any], messages: Sequence[Dict[str, Any]], *,
                  prefix_messages: PrefixSource = None,
                  prefix_verified: bool = False) -> HistoryVerdict:
    """Classify current history against ``state`` (see :class:`HistoryVerdict`).

    ``prefix_messages`` lazily supplies the same history with every message
    prepared (needed whenever a summary covers a prefix).
    ``prefix_verified`` may be set to ``True`` only when the caller has already
    authenticated the v3 identity prefix ``[0, tail_start)`` out-of-band (for
    example via a database prefix-epoch check); the boundary predecessor and
    active tail are still checked in full here.
    """
    legacy = state.get("history_digest_version") not in VERIFIED_DIGEST_VERSIONS
    start = int(state["tail_start"])
    matches = history_matches(state, messages)
    if legacy:
        if matches:
            return HistoryVerdict("match", legacy)
        return HistoryVerdict("prefix_changed" if len(messages) < start else "unverifiable", legacy)
    if start == 0:
        return HistoryVerdict("match" if matches else "tail_rewritten", legacy)
    field = identity_field_of(state)
    if prefix_verified and field is not None and len(messages) >= start:
        last = state.get("prefix_last_message_sha256")
        if last is None or message_digest(messages[start - 1], field) == last:
            return HistoryVerdict("match" if matches else "tail_rewritten", legacy)
    # Identities live on the stored records themselves; no prepared copy is needed.
    full = messages if field is not None else _full(messages, prefix_messages)
    checkpoints = _checkpoints(state)
    ends = [start] + [int(cp["covers_exclusive_end"]) for cp in checkpoints]
    # An uncommitted turn inside the summarized prefix cannot be authenticated.
    _require_identities(full, min(max(ends), len(full)), field)
    digests = chain_digests_at(full, ends, identity_field=field)
    if start in digests and digests[start] == state["prefix_history_sha256"]:
        return HistoryVerdict("match" if matches else "tail_rewritten", legacy)
    for cp in reversed(checkpoints):
        end = int(cp["covers_exclusive_end"])
        if end in digests and digests[end] == cp["prefix_sha256"] and end < start:
            return HistoryVerdict("prefix_changed", legacy, dict(cp))
    return HistoryVerdict("prefix_changed", legacy)


def _boundary_fields(messages: Sequence[Dict[str, Any]], start: int, prefix_sha256: str,
                     identity_field: Optional[str] = None) -> Dict[str, Any]:
    fields_: Dict[str, Any] = {
        "history_digest_version": IDENTITY_DIGEST_VERSION if identity_field else HISTORY_DIGEST_VERSION,
        "boundary_count": len(messages),
        "boundary_history_sha256": chain_digest(messages, start, identity_field=identity_field),
        "prefix_history_sha256": prefix_sha256,
        "prefix_last_message_sha256": message_digest(messages[start - 1], identity_field) if start > 0 else None}
    if identity_field:
        fields_["history_identity_field"] = identity_field
    return fields_


def _checkpoints(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [dict(cp) for cp in cast(List[Dict[str, Any]], state.get("summary_checkpoints") or [])]


def _checkpoint(record: CompactionRecord, prefix_sha256: str) -> Dict[str, Any]:
    return {"summary_id": record.id, "covers_exclusive_end": int(record.covers_exclusive_end),
            "prefix_sha256": prefix_sha256}


def upgrade_legacy_state(state: Dict[str, Any], messages: Sequence[Dict[str, Any]],
                         active: Optional[CompactionRecord], *,
                         prefix_messages: PrefixSource = None) -> Dict[str, Any]:
    """Add v2 digests to a v1 generation that :func:`history_matches` just accepted.

    Decisions (projection id, generation, tail, tiers) are unchanged, so concurrent
    readers of the v1 state remain correct. Only call after a successful match:
    the digests certify the history as it is now.
    """
    if state.get("history_digest_version") in VERIFIED_DIGEST_VERSIONS:
        return state
    if not history_matches(state, messages):
        raise ProjectionFailure("history_changed_since_context_boundary")
    start, count = int(state["tail_start"]), int(state["boundary_count"])
    full = _full(messages, prefix_messages)
    ends = [start] + ([int(active.covers_exclusive_end)] if active else [])
    digests = chain_digests_at(full, ends)
    upgraded = {**state, **_boundary_fields(messages[:count], start, digests[start])}
    checkpoints: List[Dict[str, Any]] = []
    if active and int(active.covers_exclusive_end) in digests:
        checkpoints.append(_checkpoint(active, digests[int(active.covers_exclusive_end)]))
    upgraded["summary_checkpoints"] = checkpoints
    return upgraded


def adopt_identity(state: Dict[str, Any], messages: Sequence[Dict[str, Any]], identity_field: str, *,
                   prefix_messages: PrefixSource = None) -> Dict[str, Any]:
    """Re-key a content-verified v2 generation onto persistence identities (v3).

    The v2 content digests are checked against ``messages`` first; only a full
    ``match`` is re-keyed, so the identity chain certifies exactly the history the
    content chain just proved. Decisions (projection id, generation, reason, tail,
    tiers, active summary) are unchanged: an adopted (unverified) boundary stays
    labelled as such. Fallback checkpoints survive only if their own content prefix
    still matches; the rest are dropped rather than re-keyed unproven. The result
    stores no content-derived digest.
    """
    if not identity_field:
        raise ValueError("identity_field is required")
    if state.get("history_digest_version") == IDENTITY_DIGEST_VERSION:
        if identity_field_of(state) != identity_field:
            raise ProjectionFailure("context_identity_field_changed")
        return state
    if state.get("history_digest_version") != HISTORY_DIGEST_VERSION:
        raise ProjectionFailure("context_boundary_unverifiable")
    if check_history(state, messages, prefix_messages=prefix_messages).status != "match":
        raise ProjectionFailure("history_changed_since_context_boundary")
    start, count = int(state["tail_start"]), int(state["boundary_count"])
    _require_identities(messages, count, identity_field)
    checkpoints = _checkpoints(state)
    ends = [start] + [int(cp["covers_exclusive_end"]) for cp in checkpoints]
    content = chain_digests_at(_full(messages, prefix_messages), ends)
    identities = chain_digests_at(messages, ends, identity_field=identity_field)
    kept = [{**cp, "prefix_sha256": identities[end]} for cp in checkpoints
            for end in [int(cp["covers_exclusive_end"])]
            if end in content and content[end] == cp["prefix_sha256"]]
    adopted = {**state, **_boundary_fields(messages[:count], start, identities[start], identity_field),
               "summary_checkpoints": kept, "identity_adopted_from": HISTORY_DIGEST_VERSION}
    return adopted


def reanchor_state(state: Dict[str, Any], messages: Sequence[Dict[str, Any]], *,
                   reason: str = "history_rewritten") -> Dict[str, Any]:
    """New generation for a ``tail_rewritten`` verdict: same summary and boundary.

    Frozen tool tiers survive for tool messages whose identity is unchanged;
    rewritten ones get the first-use budget like any new message.
    """
    if state.get("history_digest_version") not in VERIFIED_DIGEST_VERSIONS:
        raise ProjectionFailure("context_boundary_unverifiable")
    field = identity_field_of(state)
    start = int(state["tail_start"])
    if not 0 <= start <= len(messages) or adjust_tail_start_for_tool_protocol(messages, start) != start:
        raise ProjectionFailure("invalid_context_tail_boundary")
    old_tiers = cast(Dict[str, str], state.get("tool_tiers") or {})
    tiers = {ident: old_tiers[ident] for ident in
             (tool_identity(i, messages[i]) for i in range(start, len(messages)) if messages[i].get("role") == "tool")
             if ident in old_tiers}
    new = {**state, "generation": int(state["generation"]) + 1, "projection_id": uuid.uuid4().hex,
           "reason": reason, "tool_tiers": tiers,
           **_boundary_fields(messages, start, state["prefix_history_sha256"], field)}
    new.pop("committed_tokens", None)
    new.pop("target_missed", None)
    return new


def rebase_state(config: ProjectionConfig, state: Dict[str, Any], messages: Sequence[Dict[str, Any]],
                 record: Optional[CompactionRecord], *, prefix_messages: PrefixSource = None,
                 reason: str = "summarized_history_rewritten") -> Dict[str, Any]:
    """New generation for a ``prefix_changed`` verdict.

    ``record`` must be the verdict's fallback checkpoint summary (still exact for
    the current prefix) or ``None``: then no summary is used and all raw history
    is retained, so a later compaction rebuilds from complete history. Nothing is
    discarded silently either way.
    """
    start = int(record.covers_exclusive_end) if record else 0
    field = identity_field_of(state)
    full = _full(messages, prefix_messages)
    if record is not None and start > len(full):
        raise ProjectionFailure("summary_checkpoint_mismatch")
    if start > len(full) or adjust_tail_start_for_tool_protocol(messages, start) != start:
        raise ProjectionFailure("invalid_context_tail_boundary")
    _require_identities(messages, start, field)
    prefix = chain_digests_at(messages if field else full, [start], identity_field=field)[start]
    checkpoints = _checkpoints(state)
    kept = [cp for cp in checkpoints if int(cp["covers_exclusive_end"]) <= start]
    if record is not None:
        match = [cp for cp in kept if cp["summary_id"] == record.id and cp["prefix_sha256"] == prefix]
        if not match:
            raise ProjectionFailure("summary_checkpoint_mismatch")
    tiers = config.compute_tool_tiers(full, start=start)
    new: Dict[str, Any] = {**state, "generation": int(state["generation"]) + 1,
        "projection_id": uuid.uuid4().hex, "reason": reason,
        "active_summary_id": record.id if record else None, "tail_start": start,
        "tool_tiers": {tool_identity(i, messages[i]): tier for i, tier in tiers.items() if i >= start},
        "reinject_indices": [], "summary_checkpoints": kept,
        **_boundary_fields(messages if field else full, start, prefix, field)}
    new.pop("committed_tokens", None)
    new.pop("target_missed", None)
    return new


@dataclass
class FrozenConfig(ProjectionConfig):
    tiers_by_identity: Optional[Dict[str, str]] = None

    @override
    def compute_tool_tiers(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        start: int = 0,
        end: Optional[int] = None,
    ) -> Dict[int, str]:
        frozen = self.tiers_by_identity or {}
        lo = max(0, int(start))
        hi = len(messages) if end is None else min(int(end), len(messages))
        out: Dict[int, str] = {}
        for i in range(lo, hi):
            msg = messages[i]
            if msg.get("role") == "tool":
                out[i] = frozen.get(tool_identity(i, msg), "full")
        return out

    @override
    def apply_image_recency_policy(self, llm_msgs: List[Dict[str, Any]], keep: Optional[int] = None) -> List[Dict[str, Any]]:
        # Applied explicitly to the fixed boundary below, never a moving tail.
        return llm_msgs


def frozen_config(config: ProjectionConfig, state: Dict[str, Any]) -> FrozenConfig:
    if state.get("strategy_version") != STRATEGY_VERSION or state.get("schema_version") != 1:
        raise ProjectionFailure("unsupported_context_strategy")
    params_raw: Any = state.get("parameters")
    if not isinstance(params_raw, dict):
        raise ProjectionFailure("unsupported_projection_parameters")
    saved_raw: Any = cast(Dict[str, Any], params_raw).get("projection")
    if not isinstance(saved_raw, dict):
        raise ProjectionFailure("unsupported_projection_parameters")
    saved = cast(Dict[str, Any], saved_raw)
    unknown = sorted(k for k in saved if k not in _VALID_SERIALIZED_PROJECTION_FIELDS)
    if unknown:
        raise ProjectionFailure(f"unsupported_projection_parameters:{','.join(unknown)}")
    tiers_raw: Any = state.get("tool_tiers")
    if tiers_raw is not None and not isinstance(tiers_raw, dict):
        raise ProjectionFailure("invalid_projection_parameters")
    kwargs: Dict[str, Any] = {field.name: getattr(config, field.name) for field in fields(ProjectionConfig)}
    # Restore canonical schema-v1 defaults for omitted backward-compat fields
    # before overlaying persisted values, so an older/default-omitted state
    # never silently inherits a mutated runtime default.
    kwargs.update(_OMIT_IF_DEFAULT_PROJECTION_FIELDS)
    kwargs.update(saved)
    exempt_raw = kwargs.get("tool_soft_trim_exempt_names")
    if isinstance(exempt_raw, (str, bytes)) or not isinstance(exempt_raw, Iterable):
        raise ProjectionFailure("invalid_projection_parameters")
    kwargs["tool_soft_trim_exempt_names"] = frozenset(cast(Iterable[str], exempt_raw))
    try:
        return FrozenConfig(**kwargs, tiers_by_identity=cast(Optional[Dict[str, str]], tiers_raw))
    except TypeError as exc:
        raise ProjectionFailure("invalid_projection_parameters") from exc


def trace(state: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("strategy_version", "schema_version", "parameters_sha256", "generation", "projection_id",
            "reason", "active_summary_id", "tail_start", "boundary_count", "target_tokens", "committed_tokens")
    return {key: state[key] for key in keys if key in state}


def initial_state(config: ProjectionConfig, policy: CompactionPolicy, messages: Sequence[Dict[str, Any]],
                  active: Optional[CompactionRecord], *, format_metadata: FormatMetadata,
                  window_usable: int = 0, fixed_overhead_tokens: int = 0,
                  prefix_messages: PrefixSource = None,
                  identity_field: Optional[str] = None) -> Dict[str, Any]:
    """Generation 0. With ``identity_field`` the boundary is an identity chain (v3)
    and the summarized prefix must already be identified (committed)."""
    # Adoption is an explicit boundary, not a claim that legacy prefixes were stable.
    legacy = len(messages) > 1 or active is not None
    selected = build_context_projection(config, messages, active, format_metadata=format_metadata,
        min_tail_tokens=policy.verbatim_min_tail_tokens(window_usable),
        min_tail_messages=policy.verbatim_min_tail_messages,
        max_total_tokens=policy.verbatim_hard_max_tokens(window_usable),
        fixed_overhead_tokens=fixed_overhead_tokens)
    params = parameters(config, policy)
    tiers = config.compute_tool_tiers(messages, start=selected.tail_start) if legacy else {}
    state: Dict[str, Any] = {
        "schema_version": 1, "strategy_version": STRATEGY_VERSION,
        "generation": 0, "projection_id": uuid.uuid4().hex,
        "reason": "legacy_adoption" if legacy else "new_session",
        "parameters": params, "parameters_sha256": digest(params),
        "active_summary_id": active.id if active else None,
        "tail_start": selected.tail_start,
        "tool_tiers": {tool_identity(i, messages[i]): tier for i, tier in tiers.items() if i >= selected.tail_start},
        # No duplicate restoration of outputs already present in the selected tail.
        "reinject_indices": [],
    }
    start = selected.tail_start
    ends = [start] + ([int(active.covers_exclusive_end)] if active else [])
    if identity_field:
        _require_identities(messages, max(ends), identity_field)
        digests = chain_digests_at(messages, ends, identity_field=identity_field)
    else:
        digests = chain_digests_at(_full(messages, prefix_messages), ends)
    state.update(_boundary_fields(messages, start, digests[start], identity_field))
    state["summary_checkpoints"] = (
        [_checkpoint(active, digests[int(active.covers_exclusive_end)])]
        if active and int(active.covers_exclusive_end) in digests else [])
    return state


@dataclass
class StableProjection(ContextProjection):
    policy_trace: Optional[Dict[str, Any]] = None


def validate_history(state: Dict[str, Any], messages: Sequence[Dict[str, Any]], *,
                     prefix_messages: PrefixSource = None,
                     prefix_verified: bool = False) -> None:
    """Require the committed prefix and tail to match the current history."""
    if check_history(state, messages, prefix_messages=prefix_messages,
                     prefix_verified=prefix_verified).status != "match":
        raise ProjectionFailure("history_changed_since_context_boundary")


#: Turns one stored message into its prepared form (e.g. decrypts it). Must be pure:
#: the same input always yields the same output, and the input is never modified.
PrepareMessage = Callable[[Dict[str, Any]], Dict[str, Any]]


class _LazyView(Sequence[Dict[str, Any]]):
    """Zero-copy read view combining prepared entries with underlying raw sequence."""

    __slots__ = ("_raw", "_prepared")

    def __init__(self, raw: Sequence[Dict[str, Any]], prepared: Dict[int, Dict[str, Any]]) -> None:
        self._raw = raw
        self._prepared = prepared

    @override
    def __len__(self) -> int:
        return len(self._raw)

    @overload
    def __getitem__(self, index: int) -> Dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> List[Dict[str, Any]]: ...

    @override
    def __getitem__(self, index: Union[int, slice]) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self._raw))
            return [self[i] for i in range(start, stop, step)]
        n = len(self._raw)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError("message index out of range")
        hit = self._prepared.get(index)
        if hit is not None:
            return hit
        return self._raw[index]


class _LazyHistory:
    """Read view over stored history: rows from ``ready_from`` on are prepared up front,
    earlier rows only when a projection rule reads their bodies (reinjected tool
    results, the calls naming them, tool names a window cannot resolve itself).

    Roles, ``tool_call_id`` and identity fields of unprepared rows are read as stored,
    so a storage layer must keep those fields readable; bodies may stay sealed. One
    view lives for a single projection or plan call and is never shared.
    """

    def __init__(self, messages: Sequence[Dict[str, Any]], ready_from: int, prepare: PrepareMessage) -> None:
        self.prepare = prepare
        n = len(messages)
        ready = max(0, min(int(ready_from), n))
        # Tool-protocol alignment looks back from a leading tool result to the call that
        # issued it: keep that whole turn prepared so alignment never reads a sealed body.
        while 0 < ready < n and messages[ready].get("role") == "tool":
            ready -= 1
        self.ready_from = ready
        self._raw = messages
        self._prepared: Dict[int, Dict[str, Any]] = {}
        for index in range(self.ready_from, n):
            self._prepared[index] = prepare(messages[index])
        self.view: Sequence[Dict[str, Any]] = _LazyView(messages, self._prepared)

    def body(self, index: int) -> Dict[str, Any]:
        n = len(self._raw)
        if index < 0:
            index += n
        hit = self._prepared.get(index)
        if hit is not None:
            return hit
        prepared = self.prepare(self._raw[index])
        self._prepared[index] = prepared
        return prepared

    def full(self) -> List[Dict[str, Any]]:
        return [self.body(i) for i in range(len(self._raw))]

    def tool_names(self, start: int, end: int) -> Dict[str, str]:
        """``tool_call_id -> name`` for tool results in ``[start, end)``.

        Same result as scanning every assistant in history with later entries
        overriding earlier ones, but the scan runs from the newest message backward
        and stops once every needed id is resolved, so only an unresolvable id (a
        tool result whose call is missing or sealed in older history) reaches back.
        """
        n = len(self._raw)
        needed: set[str] = set()
        for index in range(max(0, start), min(end, n)):
            message = self.view[index]
            tcid = message.get("tool_call_id") if message.get("role") == "tool" else None
            if isinstance(tcid, str) and tcid:
                needed.add(tcid)
        if not needed:
            return {}
        names: Dict[str, str] = {}

        def _scan(hi_excl: int, lo_incl: int) -> None:
            for index in range(hi_excl - 1, lo_incl - 1, -1):
                if not needed:
                    break
                if self.view[index].get("role") != "assistant":
                    continue
                calls = self.body(index).get("tool_calls")
                if not isinstance(calls, list):
                    continue
                found: Dict[str, str] = {}
                for call in cast(List[Any], calls):
                    if not isinstance(call, dict):
                        continue
                    call = cast(Dict[str, Any], call)
                    function_raw = call.get("function")
                    function: Dict[str, Any] = cast(Dict[str, Any], function_raw) if isinstance(function_raw, dict) else {}
                    tcid, name = call.get("id"), function.get("name")
                    if isinstance(tcid, str) and isinstance(name, str):
                        found[tcid] = name
                for tcid, name in found.items():
                    if tcid in needed:
                        names[tcid] = name
                        needed.discard(tcid)

        _scan(n, self.ready_from)
        if needed and self.ready_from > 0:
            resolver = getattr(self._raw, "resolve_tool_names", None)
            if callable(resolver):
                resolved = cast(Dict[str, str], resolver(set(needed), max_index=self.ready_from))
                for tcid, name in resolved.items():
                    if tcid in needed:
                        names[tcid] = name
                        needed.discard(tcid)
            else:
                _scan(self.ready_from, 0)
        return names

    def reinject_item(self, config: ProjectionConfig, index: int) -> Optional[tuple[int, str, str]]:
        """The restoration a full-history ``gather_recent_tool_results_for_reinject(...,
        index + 1, k=1)`` yields for exactly ``index`` (or ``None``), reading only that
        tool result and the latest earlier call carrying its id."""
        tool = self.body(index)
        if tool.get("role") != "tool":
            return None
        tcid = tool.get("tool_call_id")
        parent: Optional[Dict[str, Any]] = None
        if isinstance(tcid, str) and tcid:
            finder = getattr(self._raw, "find_tool_call_message", None)
            if callable(finder):
                raw_parent = cast(Optional[Dict[str, Any]], finder(tcid, before_index=index))
                if raw_parent is not None:
                    parent = self.prepare(raw_parent)
            else:
                for j in range(index - 1, -1, -1):
                    if self.view[j].get("role") != "assistant":
                        continue
                    calls = self.body(j).get("tool_calls")
                    if isinstance(calls, list) and any(
                            isinstance(c, dict) and cast(Dict[str, Any], c).get("id") == tcid
                            for c in cast(List[Any], calls)):
                        parent = self.body(j)
                        break
        window = ([parent] if parent is not None else []) + [tool]
        item = gather_recent_tool_results_for_reinject(config, window, len(window), k=1, budget_chars=2**31 - 1)
        if not item or item[0][0] != len(window) - 1:
            return None
        return (index, item[0][1], item[0][2])


def _reinject_item_direct(
    config: ProjectionConfig,
    messages: Sequence[Dict[str, Any]],
    index: int,
) -> Optional[tuple[int, str, str]]:
    """Bounded single-index reinject restoration without scanning ``[0, index)`` when
    ``messages`` provides ``find_tool_call_message`` or the parent call is nearby."""
    tool = messages[index]
    if tool.get("role") != "tool":
        return None
    tcid = tool.get("tool_call_id")
    parent: Optional[Dict[str, Any]] = None
    if isinstance(tcid, str) and tcid:
        finder = getattr(messages, "find_tool_call_message", None)
        if callable(finder):
            parent = cast(Optional[Dict[str, Any]], finder(tcid, before_index=index))
        else:
            for j in range(index - 1, -1, -1):
                m = messages[j]
                if m.get("role") != "assistant":
                    continue
                calls = m.get("tool_calls")
                if isinstance(calls, list) and any(
                        isinstance(c, dict) and cast(Dict[str, Any], c).get("id") == tcid
                        for c in cast(List[Any], calls)):
                    parent = m
                    break
    window = ([parent] if parent is not None else []) + [tool]
    item = gather_recent_tool_results_for_reinject(config, window, len(window), k=1, budget_chars=2**31 - 1)
    if not item or item[0][0] != len(window) - 1:
        return None
    return (index, item[0][1], item[0][2])


def _expand(config: FrozenConfig, messages: Sequence[Dict[str, Any]], start: int, end: int,
            boundary: int, fmt: FormatMetadata, *, summary_input: bool = False,
            hard_max_chars: int = 0, injection_chars: int = 0,
            lazy: Optional[_LazyHistory] = None) -> List[Dict[str, Any]]:
    cfg = replace(config, user_msg_soft_trim_enabled=False, toolcall_args_soft_trim_enabled=False) if summary_input else config
    names: Optional[Dict[str, str]] = None
    if lazy is not None:
        if start < lazy.ready_from:
            raise ProjectionFailure("projection_window_not_prepared")
        messages = lazy.view
        names = lazy.tool_names(start, end)
    tiers = cfg.compute_tool_tiers(messages, start=start, end=end)
    # Keep the existing user regime; only tool/image decisions become generation-scoped.
    override_ = cfg.latest_user_regime_b_override(messages, start, end, fmt, tool_tiers=tiers,
        inj_chars=injection_chars, overhead_chars=0, hard_max_chars=hard_max_chars)
    overrides = {override_[0]: override_[1]} if override_ else None
    split = min(end, max(start, boundary))
    old = cfg.expand_canonical_to_llm_messages(messages, start_idx=start, end_idx=split,
        format_metadata=fmt, tool_tiers=tiers, user_trim_overrides=overrides, tool_call_names=names)
    old = ProjectionConfig.apply_image_recency_policy(cfg, old)
    new = cfg.expand_canonical_to_llm_messages(messages, start_idx=split, end_idx=end,
        format_metadata=fmt, tool_tiers=tiers, user_trim_overrides=overrides, tool_call_names=names)
    for message in new:
        # New images keep their first per-message representation until a boundary.
        old.extend(ProjectionConfig.apply_image_recency_policy(cfg, [message]))
    return old


def project(config: ProjectionConfig, messages: Sequence[Dict[str, Any]], active: Optional[CompactionRecord],
            state: Dict[str, Any], *, format_metadata: FormatMetadata, fixed_overhead_tokens: int = 0,
            check_history: bool = True, prefix_messages: PrefixSource = None,
            prepare_message: Optional[PrepareMessage] = None,
            prefix_verified: bool = False) -> StableProjection:
    """Wire projection of ``messages`` under the committed generation ``state``.

    Without ``prepare_message`` every message must already be prepared. With it,
    ``messages`` may be stored rows: the retained tail is prepared, and older rows
    only where a rule reads their bodies (see :class:`_LazyHistory`). The result is
    identical either way.
    """
    start = int(state["tail_start"])
    lazy = _LazyHistory(messages, start, prepare_message) if prepare_message is not None else None
    return _project(config, messages, active, state, format_metadata=format_metadata,
                    fixed_overhead_tokens=fixed_overhead_tokens, check_history=check_history,
                    prefix_messages=prefix_messages, lazy=lazy, prefix_verified=prefix_verified)


def _project(config: ProjectionConfig, messages: Sequence[Dict[str, Any]], active: Optional[CompactionRecord],
             state: Dict[str, Any], *, format_metadata: FormatMetadata, fixed_overhead_tokens: int,
             check_history: bool, prefix_messages: PrefixSource,
             lazy: Optional[_LazyHistory], prefix_verified: bool = False) -> StableProjection:
    if lazy is not None:
        # Content digests (v1/v2) cover bodies across the boundary: prepare everything.
        messages = lazy.view if identity_field_of(state) is not None else lazy.full()
    if check_history:
        validate_history(state, messages, prefix_messages=prefix_messages,
                         prefix_verified=prefix_verified)
    cfg = frozen_config(config, state)
    if (active.id if active else None) != state["active_summary_id"]:
        raise ProjectionFailure("torn_context_generation")
    start = int(state["tail_start"])
    if not 0 <= start <= len(messages) or adjust_tail_start_for_tool_protocol(messages, start) != start:
        raise ProjectionFailure("invalid_context_tail_boundary")
    summary = SUMMARY_SYSTEM_TAG + active.summary_text.strip() if active else ""
    prefix: List[Dict[str, Any]] = [{"role": "system", "content": summary}] if active else []
    picks: List[tuple[int, str, str]] = []
    retained = {
        str(messages[i].get("tool_call_id"))
        for i in range(start, len(messages))
        if messages[i].get("role") == "tool"
    }
    for index in cast(List[int], state["reinject_indices"]):
        if index >= start or str(messages[index].get("tool_call_id")) in retained:
            continue
        if lazy is not None:
            lazy_item = lazy.reinject_item(cfg, index)
            if lazy_item is not None:
                picks.append(lazy_item)
            continue
        direct_item = _reinject_item_direct(cfg, messages, index)
        if direct_item is not None:
            picks.append(direct_item)
    reinject = format_reinject_system_content(picks) or ""
    if reinject:
        prefix.append({"role": "system", "content": reinject})
    tail = _expand(cfg, messages, start, len(messages), int(state["boundary_count"]), format_metadata,
        hard_max_chars=int(state["parameters"]["compaction"]["verbatim_hard_max_chars"]),
        injection_chars=len(summary) + len(reinject), lazy=lazy)
    wire = prefix + tail
    return StableProjection(messages=wire, tail_start=start,
        tail_tokens=sum(_projected_message_weight(cfg, msg, "token") for msg in tail),
        tail_chars=sum(_projected_message_weight(cfg, msg, "char") for msg in tail),
        summary_tokens=cfg.estimate_tokens(summary), summary_chars=len(summary),
        reinject_tokens=cfg.estimate_tokens(reinject), reinject_chars=len(reinject),
        total_tokens=max(0, fixed_overhead_tokens) + _projection_wire_tokens(cfg, wire), policy_trace=trace(state))



def projection_budget(projection: ContextProjection) -> Dict[str, int]:
    """Return the estimator's total and its separately measured content components."""
    return {"total_tokens": projection.total_tokens, "tail_content_tokens": projection.tail_tokens,
            "summary_content_tokens": projection.summary_tokens,
            "restored_tool_content_tokens": projection.reinject_tokens}


def summary_reserve_tokens(config: ProjectionConfig, policy: CompactionPolicy) -> int:
    """Upper-bound room for the summary that does not exist yet: its system-message
    framing plus the summary call's output ceiling (``max_output_tokens``)."""
    framing = _projection_wire_tokens(config, [{"role": "system", "content": SUMMARY_SYSTEM_TAG}])
    return framing + max(0, int(policy.max_output_tokens))


@dataclass
class BoundaryChoice:
    """Result of :func:`choose_recent_boundary` (all numbers in projected wire tokens)."""

    boundary: int
    start: int
    estimated_tokens: int
    start_tokens: int
    reserve_tokens: int
    selection: str


def choose_recent_boundary(config: ProjectionConfig, policy: CompactionPolicy,
                           messages: Sequence[Dict[str, Any]], previous_end: int, *,
                           target_tokens: int, fixed_overhead_tokens: int,
                           format_metadata: FormatMetadata, fold_to_start: bool = False,
                           prepare_message: Optional[PrepareMessage] = None) -> BoundaryChoice:
    """See :func:`_choose_recent_boundary`. ``prepare_message`` as in :func:`project`:
    only history from ``previous_end`` on (plus rules' reads) is prepared."""
    lazy = _LazyHistory(messages, previous_end, prepare_message) if prepare_message is not None else None
    return _choose_recent_boundary(config, policy, messages, previous_end, target_tokens=target_tokens,
                                   fixed_overhead_tokens=fixed_overhead_tokens, format_metadata=format_metadata,
                                   fold_to_start=fold_to_start, lazy=lazy)


def _choose_recent_boundary(config: ProjectionConfig, policy: CompactionPolicy,
                            messages: Sequence[Dict[str, Any]], previous_end: int, *,
                            target_tokens: int, fixed_overhead_tokens: int,
                            format_metadata: FormatMetadata, fold_to_start: bool,
                            lazy: Optional[_LazyHistory]) -> BoundaryChoice:
    """Pick the summary boundary by walking from the recent-tail boundary toward older
    messages only.

    * Start = the boundary that keeps the latest ``policy.reserved_tail_messages`` raw
      messages, aligned so a tool call and its results are never separated (alignment
      can only keep *more* messages).
    * Every candidate is measured with one measure — fixed overhead + summary reserve
      (:func:`summary_reserve_tokens`) + the projected wire of the retained tail under
      the aged tool tiers the committed generation will use. Optional tool
      restorations are excluded: they yield to the target at commit time.
    * If the start already reaches the target it is chosen (compaction never gives up
      because the target is out of reach). Otherwise the boundary moves one aligned
      message at a time toward older history, keeping as much raw history as possible,
      and stops at the last boundary before keeping one more message would exceed the
      target.
    * Candidates never reach back to (or before) the active summary's coverage; when
      nothing older than the recent tail is left to fold, ``irreducible_tail_floor``.
    """
    if lazy is not None:
        if previous_end < lazy.ready_from:
            raise ProjectionFailure("projection_window_not_prepared")
        messages = lazy.view
    count = len(messages)
    recent = max(0, int(policy.reserved_tail_messages))
    if count - recent <= previous_end:
        raise ProjectionFailure("irreducible_tail_floor")
    latest_start = count - recent
    start = adjust_tail_start_for_tool_protocol(messages, latest_start)
    if start > latest_start or any(
        adjust_tail_start_for_tool_protocol(messages, index) > index
        for index in range(max(1, start), count) if messages[index].get("role") == "tool"
    ):
        raise ProjectionFailure("recent_tail_contains_orphan_tool_result")
    if start <= previous_end:
        raise ProjectionFailure("irreducible_tail_floor")
    aged = FrozenConfig(**{field.name: getattr(config, field.name) for field in fields(ProjectionConfig)},
        tiers_by_identity={tool_identity(i, messages[i]): tier for i, tier in config.compute_tool_tiers(messages, start=previous_end).items()})
    reserve = summary_reserve_tokens(aged, policy)
    base = max(0, int(fixed_overhead_tokens)) + reserve

    def total(boundary: int) -> int:
        tail = _expand(aged, messages, boundary, count, count, format_metadata,
                       hard_max_chars=policy.verbatim_hard_max_chars, lazy=lazy)
        return base + _projection_wire_tokens(aged, tail)

    start_tokens = total(start)
    if fold_to_start:
        return BoundaryChoice(start, start, start_tokens, start_tokens, reserve, "forced_recent_boundary")
    if start_tokens >= target_tokens:
        return BoundaryChoice(start, start, start_tokens, start_tokens, reserve, "start_reaches_target")
    chosen, chosen_tokens = start, start_tokens
    candidate = start - 1
    while candidate > previous_end:
        aligned = adjust_tail_start_for_tool_protocol(messages, candidate)
        if aligned <= previous_end or aligned > candidate:
            break
        if aligned <= candidate:
            candidate_tokens = total(aligned)
            if candidate_tokens > target_tokens:
                return BoundaryChoice(chosen, start, chosen_tokens, start_tokens, reserve, "extended_within_target")
            chosen, chosen_tokens = aligned, candidate_tokens
        candidate = min(aligned, candidate) - 1
    return BoundaryChoice(chosen, start, chosen_tokens, start_tokens, reserve, "all_older_history_fits")


def plan(config: ProjectionConfig, policy: CompactionPolicy, messages: Sequence[Dict[str, Any]],
         active: Optional[CompactionRecord], state: Dict[str, Any], *, format_metadata: FormatMetadata,
         window_usable: int, fixed_overhead_tokens: int, force: bool = False,
         send_safety_tokens: int = 0,
         prepare_message: Optional[PrepareMessage] = None,
         budget: Optional[Dict[str, Any]] = None,
         prefix_verified: bool = False) -> Optional[Dict[str, Any]]:
    """Decide whether to compact and where (see :func:`choose_recent_boundary`).

    ``target_tokens`` (window × ``min_window_fraction``) is a selection goal only.
    ``force`` permits a checkpoint below the automatic trigger. In that case it folds
    everything before the recent boundary, so a manual checkpoint or provider-overflow
    recovery can reduce the request even when local accounting reports low usage.
    ``send_safety_tokens`` (optional, product's final request line): when even the
    recent tail with no summary at all cannot fit under it, no summary can help, so the
    plan is refused before spending a model call.
    ``prepare_message`` as in :func:`project`; the plan is identical either way.
    """
    previous_end = active.covers_exclusive_end if active else 0
    lazy = (_LazyHistory(messages, min(previous_end, int(state["tail_start"])), prepare_message)
            if prepare_message is not None else None)
    current = _project(config, messages, active, state, format_metadata=format_metadata,
                       fixed_overhead_tokens=fixed_overhead_tokens, check_history=True,
                       prefix_messages=None, lazy=lazy, prefix_verified=prefix_verified)
    trigger = policy.thresholds(window_usable)[0]
    target = policy.selection_target_tokens(window_usable)
    if budget is not None:
        budget.update(current=projection_budget(current), trigger_tokens=trigger, target_tokens=target,
                      message_count=len(messages), previous_end=previous_end,
                      reserved_tail_messages=policy.reserved_tail_messages)
    if not policy.enabled or (not force and current.total_tokens <= trigger):
        return None
    choice = _choose_recent_boundary(config, policy, messages, previous_end, target_tokens=target,
        fixed_overhead_tokens=fixed_overhead_tokens, format_metadata=format_metadata,
        fold_to_start=force and current.total_tokens <= trigger, lazy=lazy)
    recent_without_summary = choice.start_tokens - choice.reserve_tokens
    if budget is not None:
        budget.update(selected_tail_start=choice.boundary, selection=choice.selection,
                      recent_boundary=choice.start, summary_reserve_tokens=choice.reserve_tokens,
                      selected_estimated_total_tokens=choice.estimated_tokens,
                      recent_total_without_summary_tokens=recent_without_summary,
                      selected_tail_wire_tokens=choice.estimated_tokens - choice.reserve_tokens - max(0, fixed_overhead_tokens))
    if send_safety_tokens > 0 and recent_without_summary > send_safety_tokens:
        raise ProjectionFailure("recent_tail_exceeds_send_safety")
    return {"prev_end": previous_end, "prev_text": active.summary_text if active else "",
            "new_until": choice.boundary, "target_tokens": target, "trigger_tokens": trigger,
            "minimum_tail_tokens": 0, "current_tokens": current.total_tokens,
            "estimated_tokens": choice.estimated_tokens, "start_boundary": choice.start,
            "summary_reserve_tokens": choice.reserve_tokens, "selection": choice.selection}


def plan_exact_boundary(config: ProjectionConfig, policy: CompactionPolicy,
                        messages: Sequence[Dict[str, Any]], active: Optional[CompactionRecord],
                        state: Dict[str, Any], *, format_metadata: FormatMetadata,
                        window_usable: int, fixed_overhead_tokens: int,
                        exact_tail_start: int, send_safety_tokens: int = 0,
                        budget: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Plan a manual compaction whose raw tail starts at an authoritative boundary.

    Unlike :func:`plan`, this never searches for a cheaper boundary.  The caller
    supplies a durable run boundary and receives a refusal if the boundary cannot
    be honored exactly.  This is deliberately unsuitable for automatic compaction.
    """
    if not policy.enabled:
        raise ProjectionFailure("disabled")
    previous_end = active.covers_exclusive_end if active else 0
    boundary = int(exact_tail_start)
    if budget is not None:
        budget.update(exact_tail_start=boundary, message_count=len(messages), previous_end=previous_end)
    if boundary < 0 or boundary > len(messages):
        raise ProjectionFailure("extreme_run_boundary_stale")
    if previous_end > boundary:
        raise ProjectionFailure("extreme_boundary_before_active_summary")
    if previous_end == boundary:
        raise ProjectionFailure("extreme_already_at_boundary")
    if adjust_tail_start_for_tool_protocol(messages, boundary) != boundary:
        raise ProjectionFailure("extreme_boundary_splits_tool_pair")
    target = policy.selection_target_tokens(window_usable)
    aged = FrozenConfig(**{field.name: getattr(config, field.name) for field in fields(ProjectionConfig)},
        tiers_by_identity={tool_identity(i, messages[i]): tier for i, tier in config.compute_tool_tiers(messages, start=boundary).items()})
    tail = _expand(aged, messages, boundary, len(messages), len(messages),
                   format_metadata, hard_max_chars=policy.verbatim_hard_max_chars)
    tail_wire_tokens = _projection_wire_tokens(aged, tail)
    total_without_summary = max(0, fixed_overhead_tokens) + tail_wire_tokens
    if budget is not None:
        budget.update(target_tokens=target, selected_tail_wire_tokens=tail_wire_tokens,
                      selected_total_without_summary_tokens=total_without_summary)
    if send_safety_tokens > 0 and total_without_summary > send_safety_tokens:
        raise ProjectionFailure("extreme_fixed_and_run_budget_unattainable")
    return {"prev_end": previous_end, "prev_text": active.summary_text if active else "",
            "new_until": boundary, "target_tokens": target, "trigger_tokens": 0,
            "minimum_tail_tokens": 0}


def summary_history(config: ProjectionConfig, messages: Sequence[Dict[str, Any]], state: Dict[str, Any],
                    plan_: Dict[str, Any], *, format_metadata: FormatMetadata) -> List[Dict[str, Any]]:
    """Return the complete, pre-generation-change history projection to summarize.

    Images remain represented by a count because the summary endpoint is text
    only.  No size cap is applied here: the provider is the authority on its
    context window, and :func:`fold_summary_on_context_overflow` handles an
    explicit overflow without silently discarding history.
    """
    cfg = frozen_config(config, state)
    wire = _expand(cfg, messages, int(plan_["prev_end"]), int(plan_["new_until"]),
                   int(state["boundary_count"]), format_metadata, summary_input=True)
    # Summary endpoint is text-only; never serialize image/base64 blobs into text.
    normalized: List[Dict[str, Any]] = []
    for msg in wire:
        text, images = content_text_and_image_count(msg.get("content"))
        normalized.append({**msg, "content": text, **({"image_count": images} if images else {})})
    return normalized


def summary_transcript_from_history(previous_summary: str, history: List[Dict[str, Any]]) -> str:
    """Serialize one complete chronological summary segment without truncation."""
    return json.dumps({"previous_summary": previous_summary, "new_history": history}, ensure_ascii=False)


def summary_transcript(config: ProjectionConfig, messages: Sequence[Dict[str, Any]], state: Dict[str, Any],
                       plan_: Dict[str, Any], *, format_metadata: FormatMetadata, max_chars: int = 0) -> str:
    """Compatibility wrapper returning the uncapped summary transcript.

    ``max_chars`` remains in the public signature for callers compiled against
    the previous API, but no longer rejects or truncates input.  Provider
    context overflow is handled only after a real summary attempt.
    """
    _ = max_chars
    history = summary_history(config, messages, state, plan_, format_metadata=format_metadata)
    return summary_transcript_from_history(str(plan_.get("prev_text") or ""), history)


def _summary_split_index(history: List[Dict[str, Any]]) -> Optional[int]:
    """Choose the character-balanced chronological boundary nearest the middle.

    A boundary is ineligible when a tool result on the right belongs to an
    assistant tool call on the left.  This keeps the call/result protocol unit
    intact even for batches with several tool results.
    """
    if len(history) < 2:
        return None
    weights = [max(1, len(json.dumps(msg, ensure_ascii=False, separators=(",", ":")))) for msg in history]
    total = sum(weights)
    prefix = 0
    candidates: List[tuple[int, int]] = []

    def call_ids(items: List[Dict[str, Any]]) -> set[str]:
        identities: set[str] = set()
        for message in items:
            raw_calls = message.get("tool_calls")
            if not isinstance(raw_calls, list):
                continue
            for raw_call in cast(List[Any], raw_calls):
                if not isinstance(raw_call, dict):
                    continue
                identity = cast(Dict[str, Any], raw_call).get("id")
                if identity:
                    identities.add(str(identity))
        return identities

    right_result_counts = Counter(
        str(message.get("tool_call_id"))
        for message in history
        if message.get("role") == "tool" and message.get("tool_call_id")
    )
    crossing_ids: set[str] = set()
    for index in range(1, len(history)):
        prefix += weights[index - 1]
        moved = history[index - 1]
        for identity in call_ids([moved]):
            if right_result_counts[identity] > 0:
                crossing_ids.add(identity)
        if moved.get("role") == "tool" and moved.get("tool_call_id"):
            identity = str(moved["tool_call_id"])
            right_result_counts[identity] -= 1
            if right_result_counts[identity] <= 0:
                crossing_ids.discard(identity)
        if history[index].get("role") == "tool":
            continue
        if crossing_ids:
            continue
        candidates.append((abs(total - 2 * prefix), index))
    return min(candidates)[1] if candidates else None


def fold_summary_on_context_overflow(
    previous_summary: str,
    history: List[Dict[str, Any]],
    summarize: Callable[[str, List[Dict[str, Any]]], str],
    is_context_overflow: Callable[[BaseException], bool],
    *,
    telemetry: Optional[SummaryFoldTelemetry] = None,
    max_depth: int = 12,
    max_calls: int = 64,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> str:
    """Summarize all history, splitting only after an explicit provider overflow.

    The first call always receives ``previous_summary`` plus the complete
    ``history``.  On an explicit context-window rejection, the earlier half is
    folded into an in-memory summary before the later half.  A child may split
    recursively.  Other failures propagate unchanged.  The caller alone owns
    persistence, so no intermediate result can advance a generation.
    """
    if max_depth < 1 or max_calls < 1:
        raise ValueError("summary split limits must be positive")
    stats = telemetry if telemetry is not None else SummaryFoldTelemetry()

    def run(previous: str, segment: List[Dict[str, Any]], depth: int) -> str:
        if diagnostics is not None:
            diagnostics.update(max_split_depth=max_depth, max_model_calls=max_calls,
                               attempted_depth=depth, segment_messages=len(segment))
        if depth > max_depth:
            raise ProjectionFailure("summary_split_depth_exceeded")
        if stats.model_calls >= max_calls:
            raise ProjectionFailure("summary_split_call_budget_exceeded")
        stats.model_calls += 1
        if depth > 0:
            stats.segmented_calls += 1
        stats.max_depth = max(stats.max_depth, depth)
        try:
            result = summarize(previous, segment)
        except Exception as exc:
            if not is_context_overflow(exc):
                raise
            overflow_error: Exception = exc
            if depth == 0:
                stats.initial_overflow = True
        else:
            clean = str(result or "").strip()
            if not clean:
                if diagnostics is not None:
                    diagnostics.update(summary_chars=len(clean), minimum_chars=1)
                raise ProjectionFailure("empty_summary_segment")
            return clean

        # Leave the provider exception handler before issuing child requests.
        # Otherwise an unrelated child error receives the parent overflow as
        # implicit ``__context__`` and can be misclassified as another overflow.
        boundary = _summary_split_index(segment)
        if boundary is None:
            raise ProjectionFailure("summary_segment_indivisible") from overflow_error
        if depth >= max_depth:
            raise ProjectionFailure("summary_split_depth_exceeded") from overflow_error
        stats.split_events += 1
        earlier = run(previous, segment[:boundary], depth + 1)
        return run(earlier, segment[boundary:], depth + 1)

    return run(previous_summary, history, 0)


def next_generation(config: ProjectionConfig, policy: CompactionPolicy, messages: Sequence[Dict[str, Any]],
                    previous: Dict[str, Any], record: CompactionRecord, *, format_metadata: FormatMetadata,
                    target_tokens: int, fixed_overhead_tokens: int, minimum_tail_tokens: int = 0,
                    reason: str = "context_threshold", send_safety_tokens: int = 0,
                    baseline_tokens: Optional[int] = None,
                    prefix_messages: PrefixSource = None,
                    budget: Optional[Dict[str, Any]] = None,
                    prefix_verified: bool = False) -> Dict[str, Any]:
    """Build the candidate generation for an already generated summary.

    Optional tool restorations are dropped (oldest first) until ``target_tokens`` is met.
    Without ``send_safety_tokens`` the target is a hard gate (historic behaviour). With it,
    the target is a goal: once no optional restoration is left, a result above the target
    is still accepted when it fits the send safety line and — if ``baseline_tokens`` (the
    previous generation's projection of the same history) is given — is strictly smaller
    than it, so a generation can never grow the request. ``target_missed`` records that.
    """
    start = adjust_tail_start_for_tool_protocol(messages, record.covers_exclusive_end)
    if start != record.covers_exclusive_end:
        raise ProjectionFailure("summary_splits_tool_pair")
    params = parameters(config, policy)
    tiers = config.compute_tool_tiers(messages, start=start)
    previous_start = int(previous["tail_start"])
    field = identity_field_of(previous)
    can_extend_prefix = (
        previous.get("history_digest_version") in VERIFIED_DIGEST_VERSIONS
        and previous_start <= start
    )
    _require_identities(
        messages,
        start,
        field,
        start=previous_start if (prefix_verified and can_extend_prefix) else 0,
    )
    if can_extend_prefix:
        # The caller verified the previous prefix (history_matches/check_history), and
        # messages from the previous tail onward are prepared: extend, don't rehash.
        prefix = chain_digest(messages, previous_start, start, seed=previous["prefix_history_sha256"],
                              identity_field=field)
    elif field is not None:
        prefix = chain_digests_at(messages, [start], identity_field=field)[start]
    else:
        prefix = chain_digests_at(_full(messages, prefix_messages), [start])[start]
    checkpoints = [cp for cp in _checkpoints(previous) if int(cp["covers_exclusive_end"]) < start]
    checkpoints = (checkpoints + [_checkpoint(record, prefix)])[-SUMMARY_CHECKPOINT_LIMIT:]
    state: Dict[str, Any] = {**previous, "generation": int(previous["generation"]) + 1,
        "projection_id": uuid.uuid4().hex, "reason": reason,
        "parameters": params, "parameters_sha256": digest(params),
        "active_summary_id": record.id, "tail_start": start,
        **_boundary_fields(messages, start, prefix, field), "summary_checkpoints": checkpoints,
        "tool_tiers": {tool_identity(i, messages[i]): tier for i, tier in tiers.items() if i >= start},
        "target_tokens": target_tokens, "reinject_indices": []}
    picks = gather_recent_tool_results_for_reinject(config, messages, start,
        k=policy.reinject_tool_results_count, budget_chars=policy.reinject_budget_chars)
    retained = {
        str(messages[i].get("tool_call_id"))
        for i in range(start, len(messages))
        if messages[i].get("role") == "tool"
    }
    seen: set[str] = set(retained)
    # Keep at most one restoration for each call, entirely outside the tail.
    selected: List[int] = []
    for index, _label, _text in reversed(picks):
        identity = str(messages[index].get("tool_call_id"))
        if identity not in seen:
            selected.append(index)
            seen.add(identity)
    state["reinject_indices"] = sorted(selected)
    while True:
        result = project(config, messages, record, state, format_metadata=format_metadata,
                         fixed_overhead_tokens=fixed_overhead_tokens, check_history=False)
        if budget is not None:
            budget.update(candidate=projection_budget(result), minimum_tail_tokens=minimum_tail_tokens,
                          retained_restorations=len(state["reinject_indices"]))
        if result.tail_tokens < minimum_tail_tokens:
            raise ProjectionFailure("post_compaction_tail_floor_unattainable")
        within_safety = send_safety_tokens <= 0 or result.total_tokens <= send_safety_tokens
        reduced = baseline_tokens is None or result.total_tokens < baseline_tokens
        meets_target = result.total_tokens <= target_tokens
        if within_safety and reduced and (meets_target or send_safety_tokens > 0 and not state["reinject_indices"]):
            state["committed_tokens"] = result.total_tokens
            if meets_target:
                state.pop("target_missed", None)
            else:
                state["target_missed"] = True
            return state
        if not state["reinject_indices"]:
            if not within_safety:
                raise ProjectionFailure("post_compaction_send_safety_exceeded")
            if not reduced:
                raise ProjectionFailure("post_compaction_no_reduction")
            raise ProjectionFailure("post_compaction_target_unattainable")
        # Optional whole restorations may be removed; instructions/pairs never sliced.
        state["reinject_indices"].pop(0)
