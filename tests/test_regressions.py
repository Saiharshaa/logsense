"""Regression tests for the Dec 2026 bug sweep. No network: the Anthropic client is replaced by a fake."""

import json
from types import SimpleNamespace

import numpy as np

from logsense import cli, datasets, llm


def _session(i, label=0):
    return datasets.Session(f"s{i}", "HDFS", [f"081109 203615 148 INFO dfs.X: msg {i}"], label, [], i)


class _FakeBatches:
    """Mimics client.messages.batches; `fail` holds custom_ids that come back as errored."""

    def __init__(self, fail):
        self.fail, self.sent = fail, []

    def create(self, requests):
        self.sent.append([r["custom_id"] for r in requests])
        return SimpleNamespace(id=f"batch{len(self.sent)}")

    def retrieve(self, _id):
        return SimpleNamespace(processing_status="ended")

    def results(self, bid):
        for cid in self.sent[int(bid[5:]) - 1]:
            if cid in self.fail:
                yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="errored"))
                continue
            usage = SimpleNamespace(
                input_tokens=100, output_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=0
            )
            text = json.dumps({"anomalous": True, "confidence": 0.9, "failure_type": "x", "evidence": "1"})
            msg = SimpleNamespace(
                stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)], usage=usage
            )
            yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=msg))


def test_errored_batch_requests_are_retried_not_recorded_as_done(tmp_path, monkeypatch):
    """An errored/expired request used to be written as verdict=None, which made the resume logic skip it for
    ever and the scorer count it as a 'normal' prediction."""
    batches = _FakeBatches(fail={"s1"})
    monkeypatch.setattr(llm.anthropic, "Anthropic", lambda: SimpleNamespace(messages=SimpleNamespace(batches=batches)))
    sessions, out = [_session(i) for i in range(3)], tmp_path / "run.jsonl"

    llm.run_batch(sessions, "claude-haiku-5-5", out, poll=0)
    assert {json.loads(l)["id"] for l in out.open()} == {"s0", "s2"}  # no fake row for the failed request

    batches.fail = set()
    llm.run_batch(sessions, "claude-haiku-5-5", out, poll=0)
    assert batches.sent[-1] == ["s1"]  # only the failed one is sent again
    rows = [json.loads(l) for l in out.open()]
    assert sorted(r["id"] for r in rows) == ["s0", "s1", "s2"] and all(r["verdict"] for r in rows)


def test_hybrid_ignores_stale_verdicts_for_sessions_not_flagged_now(tmp_path, monkeypatch):
    """The hybrid results file is resumable, so it can hold verdicts from an earlier run that flagged different
    sessions. Those used to be turned into positive predictions (and cost) for sessions Isolation Forest did not
    flag this time."""
    monkeypatch.setattr(cli, "RES", tmp_path)
    test = [_session(i) for i in range(20)]
    monkeypatch.setattr(cli, "load_split", lambda system: ([], test))
    scores = np.arange(20, dtype=float)  # top 10% = s19, s18
    (tmp_path / "pred" / "HDFS").mkdir(parents=True)
    np.save(tmp_path / "pred" / "HDFS" / "iforest_test_scores.npy", scores)
    yes = {"anomalous": True, "confidence": 0.9}
    stale = [{"id": "s0", "label": 0, "verdict": yes, "cost": 1.0}]  # left over from an earlier flagged set
    fresh = [{"id": "s19", "label": 0, "verdict": yes, "cost": 0.5}]  # s18's request did not complete

    def fake_run_batch(flagged, model, out, shots=None):
        assert [s.id for s in flagged] == ["s18", "s19"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in stale + fresh))
        return out

    monkeypatch.setattr(cli.llm, "run_batch", fake_run_batch)
    cli.cmd_hybrid(SimpleNamespace(system="HDFS", model="claude-haiku-5-5", flag_top=0.10))

    rows = {r["id"]: r for r in map(json.loads, next((tmp_path / "pred" / "HDFS").glob("LLM hybrid*.jsonl")).open())}
    assert [i for i, r in rows.items() if r["pred"]] == ["s19"]
    assert rows["s0"]["cost"] == 0.0 and not rows["s0"]["failed"]
    assert rows["s18"]["failed"]  # flagged but never answered: reported, not silently "normal"
