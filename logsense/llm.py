"""LLM detector: Claude reads a session the way an on-call engineer would and returns a structured verdict."""

import json
import re
import time
from pathlib import Path

import anthropic

PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
MAX_LINES = 80
# How to switch thinking off differs by model: Sonnet 5.5 rejects {"type": "disabled"} and takes "between_tools".
THINKING_OFF = {"claude-sonnet-5-5": {"type": "between_tools"}}

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["anomalous", "confidence", "failure_type", "evidence"],
    "properties": {
        "anomalous": {"type": "boolean"},
        "confidence": {"type": "number", "description": "0-1, probability the session is anomalous"},
        "failure_type": {"type": "string", "description": "short label, or 'none'"},
        "evidence": {"type": "string", "description": "the line number(s) and a <=20-word reason"},
    },
}

SYSTEMS = {
    "HDFS": "an HDFS (Hadoop distributed file system) cluster. A session is every log line that mentions one data "
    "block, across NameNode and DataNodes: allocation, replication pipeline, transfers, verification, "
    "deletion.",
    "BGL": "the Blue Gene/L supercomputer (Linux-based compute and I/O nodes). A session is a window of consecutive "
    "RAS (reliability/availability/serviceability) log lines. Columns: type, component, severity, message.",
}

SYSTEM_PROMPT = """You are a senior site reliability engineer triaging logs from {desc}

Decide whether the session shows an anomaly: a failure, error or fault that operators would need to act on, as \
opposed to normal operation, routine noise, or errors that were automatically and fully corrected. Base the \
verdict only on the lines shown. Return confidence as your probability that the session is anomalous."""


def render(s) -> str:
    """Trim per-line headers, collapse consecutive duplicates, cap length (keep head and tail)."""
    msgs = []
    for line in s.lines:
        if s.system == "HDFS":
            m = re.sub(r"^\d{6} \d{6} \d+ ", "", line)
        else:  # BGL: drop epoch, date, node, timestamp, node -> 'RAS KERNEL INFO message'
            parts = line.split(" ", 5)
            m = parts[5] if len(parts) == 6 else line
        if msgs and msgs[-1][0] == m:
            msgs[-1][1] += 1
        else:
            msgs.append([m, 1])
    rows = [f"{i + 1:>3}| {m}" + (f"   (x{c})" if c > 1 else "") for i, (m, c) in enumerate(msgs)]
    if len(rows) > MAX_LINES:
        rows = rows[: MAX_LINES // 2] + [f"... {len(rows) - MAX_LINES} lines omitted ..."] + rows[-MAX_LINES // 2 :]
    return "\n".join(rows)


def system_blocks(system: str, shots=None) -> list[dict]:
    text = SYSTEM_PROMPT.format(desc=SYSTEMS[system])
    if shots:
        ex = "\n\n".join(
            f'<example verdict="{"ANOMALOUS" if s.label else "NORMAL"}">\n{render(s)}\n</example>' for s in shots
        )
        text += f"\n\nLabelled examples from earlier in the same log:\n\n{ex}"
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def params(s, model: str, shots=None) -> dict:
    return {
        "model": model,
        "max_tokens": 1024,
        "system": system_blocks(s.system, shots),
        "thinking": THINKING_OFF.get(model, {"type": "disabled"}),
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": f"Session {s.id}:\n{render(s)}"}],
    }


def cost(model: str, u, batch: bool = True) -> float:
    pin, pout = PRICES[model]
    c = (
        u.input_tokens * pin
        + (u.cache_creation_input_tokens or 0) * pin * 1.25
        + (u.cache_read_input_tokens or 0) * pin * 0.1
        + u.output_tokens * pout
    ) / 1e6
    return c / 2 if batch else c


def parse(msg) -> dict | None:
    if msg.stop_reason == "refusal":
        return None
    txt = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return None


def run_batch(sessions, model: str, out: Path, shots=None, poll: int = 60) -> Path:
    """Submit, wait, collect. Resumable: sessions already in `out` are skipped.

    Requests the API did not complete (errored / expired / canceled) are not written to `out`, so the next run
    sends them again instead of treating them as done and scoring them as "normal"."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [s for s in sessions if s.id not in done]
    if not todo:
        return out
    client = anthropic.Anthropic()
    key = lambda sid: re.sub(r"[^A-Za-z0-9_-]", "_", sid)[:64]
    by_key = {key(s.id): s for s in todo}
    ids = []
    for i in range(0, len(todo), 10_000):
        b = client.messages.batches.create(
            requests=[
                Request(custom_id=key(s.id), params=MessageCreateParamsNonStreaming(**params(s, model, shots)))
                for s in todo[i : i + 10_000]
            ]
        )
        ids.append(b.id)
        print(f"  batch {b.id}: {len(todo[i : i + 10_000])} sessions ({model})", flush=True)
    while True:
        states = [client.messages.batches.retrieve(i) for i in ids]
        if all(b.processing_status == "ended" for b in states):
            break
        time.sleep(poll)
    not_completed = 0
    with out.open("a") as f:
        for bid in ids:
            for r in client.messages.batches.results(bid):
                s = by_key[r.custom_id]
                if r.result.type == "succeeded":
                    m = r.result.message
                    f.write(
                        json.dumps({"id": s.id, "label": s.label, "verdict": parse(m), "cost": cost(model, m.usage)})
                        + "\n"
                    )
                else:
                    not_completed += 1
    if not_completed:
        print(
            f"  WARNING: {not_completed} of {len(todo)} requests did not complete (errored/expired/canceled). "
            f"They are NOT in {out.name}; run the same command again to retry them before reporting.",
            flush=True,
        )
    return out
