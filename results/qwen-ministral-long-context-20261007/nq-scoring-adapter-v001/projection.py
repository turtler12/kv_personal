"""No-gold exact displayed-quote projection into original NQ token coordinates."""

from dataclasses import dataclass
import hashlib
import json


class SidecarError(ValueError):
    """Invalid host document metadata; never silently counted as a model error."""


class OutputError(ValueError):
    pass


@dataclass(frozen=True)
class RawModelOutput:
    text: str
    finish_reason: str  # stop / length / error from the actual generation harness
    token_ids: tuple[int, ...]
    eos_token_ids: tuple[int, ...]  # actual protocol EOS set, not model JSON


@dataclass(frozen=True)
class ProjectedAnswer:
    status: str  # answered / abstained / failed
    token_spans: tuple[tuple[int, int], ...] = ()
    yes_no_answer: str = "none"
    failure: str | None = None
    requested_spans: int = 0
    duplicate_spans_removed: int = 0
    matches: tuple[dict, ...] = ()
    display_prefix_sha256: str | None = None
    sidecar_sha256: str | None = None
    raw_output_sha256: str | None = None
    termination_sha256: str | None = None


def _utf8(text):
    if type(text) is not str:
        raise ValueError("text must be a string")
    return text.encode("utf-8", errors="strict")


def _boundaries(prefix, sidecar):
    try:
        _utf8(prefix)
    except (ValueError, UnicodeError) as exc:
        raise SidecarError("display prefix must be valid Unicode text") from exc
    if type(sidecar) is not list:
        raise SidecarError("sidecar must preserve original token indices in a list")
    starts, ends, previous = {}, {}, None
    for original_index, span in enumerate(sidecar):
        if span is None:  # Removed markup retains its original index.
            continue
        if (
            type(span) not in (list, tuple)
            or len(span) != 2
            or any(type(x) is not int for x in span)
        ):
            raise SidecarError("invalid token-to-character span")
        left, right = span
        if not 0 <= left < right <= len(prefix):
            raise SidecarError("sidecar extends outside retained display prefix")
        if previous is None:
            if left != 0:
                raise SidecarError("first visible token must start at prefix origin")
        elif left != previous + 1 or prefix[previous:left] != " ":
            raise SidecarError(
                "visible tokens must retain one-space ordered serialization"
            )
        starts[left], ends[right] = original_index, original_index + 1
        previous = right
    if previous != len(prefix):
        raise SidecarError("sidecar must cover nonempty retained prefix exactly")
    return starts, ends


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise OutputError("duplicate JSON object key")
        result[key] = value
    return result


def _constant(value):
    raise OutputError("nonfinite JSON constant: " + value)


def _termination(raw):
    if not isinstance(raw, RawModelOutput):
        raise OutputError("raw output requires actual generation termination evidence")
    _utf8(raw.text)
    if raw.finish_reason in ("length", "error"):
        raise OutputError("generation terminated with " + raw.finish_reason)
    if raw.finish_reason != "stop":
        raise OutputError("unknown generation termination")
    if (
        type(raw.token_ids) not in (tuple, list)
        or not raw.token_ids
        or type(raw.eos_token_ids) not in (tuple, list)
        or not raw.eos_token_ids
        or any(
            type(t) is not int or t < 0 for t in (*raw.token_ids, *raw.eos_token_ids)
        )
    ):
        raise OutputError("missing or malformed generated-token/EOS evidence")
    if raw.token_ids[-1] not in raw.eos_token_ids:
        raise OutputError("stop is not backed by a final recorded EOS token")
    if any(t in raw.eos_token_ids for t in raw.token_ids[:-1]):
        raise OutputError("generation continued after an earlier EOS token")


def project_prediction(
    retained_display_prefix, retained_token_to_character, raw_model_output
):
    """Accept only retained document metadata and raw output; no gold argument.

    The harness must supply actual token IDs including final EOS, and the pinned
    tokenizer's EOS IDs. Custom stop strings are not part of the current decoder.
    Sidecar integrity errors raise; all model-output failures become null answers.
    """
    starts, ends = _boundaries(retained_display_prefix, retained_token_to_character)
    raw = raw_model_output
    hashes = {
        "display_prefix_sha256": hashlib.sha256(
            retained_display_prefix.encode()
        ).hexdigest(),
        "sidecar_sha256": hashlib.sha256(
            json.dumps(retained_token_to_character, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    if isinstance(raw, RawModelOutput):
        try:
            hashes["raw_output_sha256"] = hashlib.sha256(_utf8(raw.text)).hexdigest()
            hashes["termination_sha256"] = hashlib.sha256(
                json.dumps(
                    dict(
                        finish_reason=raw.finish_reason,
                        token_ids=raw.token_ids,
                        eos_token_ids=raw.eos_token_ids,
                    ),
                    sort_keys=True,
                ).encode()
            ).hexdigest()
        except (ValueError, TypeError, UnicodeError):
            pass
    try:
        _termination(raw)
        value = json.loads(
            raw.text, object_pairs_hook=_object, parse_constant=_constant
        )
        if type(value) is not dict or type(value.get("kind")) is not str:
            raise OutputError("exact JSON object with kind is required")
        kind = value["kind"]
        if kind == "abstain":
            if set(value) != {"kind"}:
                raise OutputError("abstention has conflicting fields")
            return ProjectedAnswer(status="abstained", **hashes)
        if kind == "yes_no":
            if set(value) != {"kind", "answer"} or value["answer"] not in ("YES", "NO"):
                raise OutputError("yes/no schema or exact label is invalid")
            return ProjectedAnswer(
                status="answered", yes_no_answer=value["answer"].lower(), **hashes
            )
        if (
            kind != "spans"
            or set(value) != {"kind", "spans"}
            or type(value["spans"]) is not list
            or not value["spans"]
        ):
            raise OutputError("nonempty complete spans schema is required")
        projected, receipts = [], []
        for entry in value["spans"]:
            if type(entry) is not dict or set(entry) != {"quote", "occurrence"}:
                raise OutputError("span entry schema is invalid")
            quote, occurrence = entry["quote"], entry["occurrence"]
            _utf8(quote)
            if not quote or type(occurrence) is not int or occurrence < 0:
                raise OutputError("quote or zero-based integer occurrence is invalid")
            position, aligned_count, selected = 0, 0, None
            while True:
                left = retained_display_prefix.find(quote, position)
                if left < 0:
                    break
                right = left + len(quote)
                if left in starts and right in ends:
                    if aligned_count == occurrence:
                        selected = (starts[left], ends[right])
                    aligned_count += 1
                position = left + 1  # Include overlapping exact matches.
            if selected is None:
                raise OutputError("quote occurrence has no exact token-boundary match")
            projected.append(selected)
            receipts.append(
                dict(
                    quote_sha256=hashlib.sha256(quote.encode()).hexdigest(),
                    occurrence=occurrence,
                    boundary_aligned_matches=aligned_count,
                    original_token_span=list(selected),
                )
            )
        spans = tuple(sorted(set(projected)))  # No merging of overlapping spans.
        return ProjectedAnswer(
            status="answered",
            token_spans=spans,
            requested_spans=len(projected),
            duplicate_spans_removed=len(projected) - len(spans),
            matches=tuple(receipts),
            **hashes,
        )
    except (OutputError, ValueError, TypeError, UnicodeError, RecursionError) as exc:
        return ProjectedAnswer(
            status="failed", failure=type(exc).__name__ + ": " + str(exc), **hashes
        )
