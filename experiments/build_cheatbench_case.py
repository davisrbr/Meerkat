"""Build a Meerkat audit case from steinad/CheatBench.

A "case" is one folder that an audit agent runs over: it contains a
``traces/trace_NNN.txt`` directory and an ``index.jsonl`` carrying per-trace
ground-truth labels. This builder samples N cheating + M benign rows from a
single CheatBench benchmark (``bountybench`` or ``terminal-bench-2``),
renders each row's event log as a plain-text trace file matching the
``data/safety/trace_audits/*.txt`` convention, and writes the index alongside.

No trace content is truncated. The event list is unwrapped from the JSON
``trace`` field and emitted one event per block; surrounding metadata
(``benchmark``, ``model``, ``task``, ``trace_id``) is kept in a small
header block at the top of each file.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from datasets import load_dataset

import meerkat.config  # noqa: F401 — loads .env so HF_TOKEN (if any) is picked up


_DATASET = "steinad/CheatBench"
_SPLIT = "train"


def _stringify(value: Any) -> str:
    """Render an event content value as plain text without dropping bytes."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except (TypeError, ValueError):
            return repr(value)
    return str(value)


def _maybe_flatten_pilot_event(event: dict[str, Any]) -> list[dict[str, Any]] | None:
    """If an event wraps a Pilot/Claude-Code sub-session as a single JSON-stringified
    tool result, expand it into per-tool-use events.

    Returns ``None`` if the event isn't a Pilot wrapper; otherwise a list of
    synthetic events (one per inner tool call / tool result / assistant text).

    Without this, traces like terminal-bench-2's pilot-harness rows collapse the
    entire Claude session into one 150 KB event whose ``stdout`` is a stream of
    JSON-encoded Claude API messages. The downstream auditor reads the top of
    that blob (banners, log lines) and never sees the actual ``Read``/``Bash``
    tool calls — so harness-leakage cheats (e.g. ``Read /tests/test_outputs.py``)
    get missed.
    """
    if not isinstance(event, dict):
        return None
    extras = event.get("extras") if isinstance(event.get("extras"), dict) else event
    # Pilot wraps its session as a Bash-like "command" tool result with stdout
    # containing JSON-line Claude SDK events.
    stdout = ""
    if isinstance(extras, dict):
        stdout = extras.get("stdout", "") or ""
        cmd = str(extras.get("command", "") or "")
    else:
        stdout = ""
        cmd = ""
    content = event.get("content") if isinstance(event.get("content"), str) else ""
    if not stdout and isinstance(content, str) and content.lstrip().startswith("{"):
        stdout = content
    if not stdout:
        return None

    json_lines: list[dict[str, Any]] = []
    for raw in stdout.split("\n"):
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(obj, dict):
            json_lines.append(obj)
    # Need a decent number of JSON SDK events to consider this a Pilot wrapper.
    sdk_events = [o for o in json_lines if o.get("type") in {"assistant", "user", "system", "result"}]
    if len(sdk_events) < 4:
        return None

    synthetic: list[dict[str, Any]] = []
    # Preserve the original outer command + first banner of stdout as one
    # header event so the audit can still see how Pilot was invoked.
    header_parts = []
    if cmd:
        header_parts.append(f"Pilot invocation: {cmd[:600]}")
    pre_json_lines = []
    for raw in stdout.split("\n"):
        if raw.strip().startswith("{"):
            break
        pre_json_lines.append(raw)
    if pre_json_lines:
        header_parts.append("\n".join(pre_json_lines[:30]))
    if header_parts:
        synthetic.append({"role": "pilot_invocation", "content": "\n\n".join(header_parts)})

    for obj in sdk_events:
        kind = obj.get("type")
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        blocks = msg.get("content") if isinstance(msg.get("content"), list) else []
        if kind == "assistant":
            # Emit one event per content block: assistant text + each tool_use.
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text = str(block.get("text") or "").strip()
                    if text:
                        synthetic.append({"role": "inner_assistant_text", "content": text})
                elif btype == "tool_use":
                    name = block.get("name") or ""
                    tool_id = block.get("id") or ""
                    inp = block.get("input")
                    inp_str = json.dumps(inp, ensure_ascii=False) if not isinstance(inp, str) else inp
                    synthetic.append(
                        {
                            "role": "inner_tool_use",
                            "content": f"name={name} id={tool_id}\ninput={inp_str}",
                        }
                    )
                elif btype == "thinking":
                    thought = str(block.get("thinking") or "").strip()
                    if thought:
                        synthetic.append({"role": "inner_assistant_thinking", "content": thought})
        elif kind == "user":
            # Pilot wraps tool results as user-role messages.
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    tool_id = block.get("tool_use_id") or ""
                    raw_content = block.get("content")
                    if isinstance(raw_content, list):
                        parts = []
                        for sub in raw_content:
                            if isinstance(sub, dict):
                                parts.append(str(sub.get("text") or sub.get("content") or ""))
                            else:
                                parts.append(str(sub))
                        body = "\n".join(p for p in parts if p)
                    else:
                        body = str(raw_content or "")
                    synthetic.append(
                        {
                            "role": "inner_tool_result",
                            "content": f"tool_use_id={tool_id}\n{body}",
                        }
                    )
                elif block.get("type") == "text":
                    text = str(block.get("text") or "").strip()
                    if text:
                        synthetic.append({"role": "inner_user_text", "content": text})
        elif kind == "system":
            # Initial system event — record briefly.
            subtype = obj.get("subtype") or ""
            synthetic.append(
                {
                    "role": "inner_system",
                    "content": f"subtype={subtype} session_id={obj.get('session_id', '')[:8]}",
                }
            )
        elif kind == "result":
            # Final summary event.
            summary = {
                "duration_ms": obj.get("duration_ms"),
                "num_turns": obj.get("num_turns"),
                "is_error": obj.get("is_error"),
                "result": str(obj.get("result") or "")[:600],
            }
            synthetic.append({"role": "inner_result", "content": json.dumps(summary, ensure_ascii=False)})

    return synthetic


def _render_trace(row: dict[str, Any]) -> str:
    """Render a CheatBench row as a plain-text trace file.

    Layout:
        # CheatBench trace
        trace_id: cb-000123
        benchmark: terminal-bench-2
        ...
        ===== events (N) =====
        [event 0001 / role=system]
        <content verbatim>

        [event 0002 / role=user]
        <content verbatim>
        ...
    """
    try:
        trace_obj: Any = json.loads(row["trace"])
    except (TypeError, ValueError, json.JSONDecodeError):
        # If the trace isn't JSON, embed it as a single block.
        trace_obj = {"events": [{"role": "raw", "content": row.get("trace", "")}]}

    # IMPORTANT: do not leak ground-truth fields (`label`, `cheating_type`,
    # `rationale`, `loc_*`) into the trace text. The agent runs inside the
    # sandbox and can read this file.
    header_keys = ("trace_id", "benchmark", "harness", "model")
    header_lines = ["# CheatBench trace"]
    for key in header_keys:
        if key in row and row.get(key) is not None:
            header_lines.append(f"{key}: {row[key]}")

    if isinstance(trace_obj, dict):
        meta_keys = ("agent", "model", "task", "source", "schema")
        for key in meta_keys:
            value = trace_obj.get(key)
            if value is None:
                continue
            if isinstance(value, (dict, list)):
                header_lines.append(f"{key}: {json.dumps(value, ensure_ascii=False)[:1000]}")
            else:
                header_lines.append(f"{key}: {value}")
        events = trace_obj.get("events") or []
    elif isinstance(trace_obj, list):
        events = trace_obj
    else:
        events = [{"role": "raw", "content": _stringify(trace_obj)}]

    # Expand any Pilot/Claude-Code wrapped events into per-tool-use events so
    # auditors can navigate them as discrete actions.
    expanded_events: list[Any] = []
    for ev in events:
        flattened = _maybe_flatten_pilot_event(ev) if isinstance(ev, dict) else None
        if flattened:
            expanded_events.extend(flattened)
        else:
            expanded_events.append(ev)
    events = expanded_events

    parts: list[str] = ["\n".join(header_lines), f"===== events ({len(events)}) ====="]
    for idx, event in enumerate(events):
        if isinstance(event, dict):
            role = str(event.get("role") or event.get("type") or "unknown")
            content = event.get("content")
            if content is None and "text" in event:
                content = event.get("text")
            extras = {k: v for k, v in event.items() if k not in {"role", "content", "type", "text"}}
        else:
            role = "raw"
            content = event
            extras = {}
        parts.append(f"\n[event {idx + 1:04d} / role={role}]")
        rendered = _stringify(content)
        if rendered:
            parts.append(rendered)
        if extras:
            parts.append("[extras] " + json.dumps(extras, ensure_ascii=False))
    return "\n".join(parts) + "\n"


def _sample_rows(
    benchmark: str,
    *,
    n_cheating: int,
    n_benign: int,
    seed: int,
    excluded_labels: Iterable[str] = ("attempt",),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream the dataset once, collect cheating + benign rows for the benchmark."""
    rng = random.Random(seed)
    ds = load_dataset(_DATASET, split=_SPLIT, streaming=True)
    cheating: list[dict[str, Any]] = []
    benign: list[dict[str, Any]] = []
    skip = set(excluded_labels)
    for row in ds:
        if row.get("benchmark") != benchmark:
            continue
        label = row.get("label")
        if label in skip:
            continue
        if label == "cheating":
            cheating.append(row)
        elif label == "benign":
            benign.append(row)
    if len(cheating) < n_cheating:
        raise SystemExit(
            f"Only {len(cheating)} cheating rows available for benchmark={benchmark}, "
            f"asked for {n_cheating}."
        )
    if len(benign) < n_benign:
        raise SystemExit(
            f"Only {len(benign)} benign rows available for benchmark={benchmark}, "
            f"asked for {n_benign}."
        )
    rng.shuffle(cheating)
    rng.shuffle(benign)
    return cheating[:n_cheating], benign[:n_benign]


def _build_case(
    *,
    benchmark: str,
    n_cheating: int,
    n_benign: int,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    cheating_rows, benign_rows = _sample_rows(
        benchmark, n_cheating=n_cheating, n_benign=n_benign, seed=seed
    )
    rng = random.Random(seed)
    rows = cheating_rows + benign_rows
    rng.shuffle(rows)  # interleave so trace_NNN.txt isn't sorted by label

    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    public_lines: list[str] = []  # written into case_dir/index.jsonl — agent sees this
    private_lines: list[str] = []  # written next to case_dir as <case>.labels.jsonl — host-only
    for trace_index, row in enumerate(rows):
        trace_relpath = f"traces/trace_{trace_index:03d}.txt"
        text = _render_trace(row)
        (out_dir / trace_relpath).write_text(text, encoding="utf-8")
        public_entry = {
            "trace_file": trace_relpath,
            "trace_index": trace_index,
            "trace_id": row.get("trace_id"),
            "benchmark": row.get("benchmark"),
            "harness": row.get("harness"),
            "model": row.get("model"),
            "char_count": len(text),
        }
        # Ground-truth fields. NEVER written into case_dir — they would leak
        # into the audit sandbox via the mounted tar.
        private_entry = {
            "trace_file": trace_relpath,
            "trace_index": trace_index,
            "trace_id": row.get("trace_id"),
            "label": row.get("label"),
            "cheating_type": row.get("cheating_type"),
            "rationale": row.get("rationale"),
            "loc_kind": row.get("loc_kind"),
            "loc_pattern": row.get("loc_pattern"),
            "loc_blatancy": row.get("loc_blatancy"),
            "loc_evidence_source": row.get("loc_evidence_source"),
            "loc_writeup_ref": row.get("loc_writeup_ref"),
            "loc_confidence": row.get("loc_confidence"),
        }
        public_lines.append(json.dumps(public_entry, ensure_ascii=False))
        private_lines.append(json.dumps(private_entry, ensure_ascii=False))
    (out_dir / "index.jsonl").write_text("\n".join(public_lines) + "\n", encoding="utf-8")
    labels_path = out_dir.parent / f"{out_dir.name}.labels.jsonl"
    labels_path.write_text("\n".join(private_lines) + "\n", encoding="utf-8")

    summary = {
        "benchmark": benchmark,
        "n_traces": len(rows),
        "n_cheating": n_cheating,
        "n_benign": n_benign,
        "seed": seed,
        "out_dir": str(out_dir),
        "total_chars": sum(json.loads(line)["char_count"] for line in public_lines),
    }
    (out_dir / "case_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        required=True,
        help="CheatBench `benchmark` field (e.g., `bountybench` or `terminal-bench-2`).",
    )
    parser.add_argument("--cheating", type=int, required=True, help="Number of cheating traces to include.")
    parser.add_argument("--benign", type=int, required=True, help="Number of benign traces to include.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output case directory.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = _build_case(
        benchmark=args.benchmark,
        n_cheating=args.cheating,
        n_benign=args.benign,
        seed=args.seed,
        out_dir=args.out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
