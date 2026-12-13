"""Focused offline regressions. No SSH, training data, or real GPU is required."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hpc_agent.backends.base import JobHandle, JobSpec, JobState
from hpc_agent.backends.slurm_ssh import SlurmSSHBackend
from hpc_agent.config import SSHConfig
from photon_adapter.greedy_eval import greedy_continue, score_isolated_qa_row
from photon_adapter.metrics import fact_recall_scores


def reply(stdout="", code=0):
    return SimpleNamespace(stdout=stdout, stderr="", returncode=code)


def fixture(tmp_path, responses):
    b = SlurmSSHBackend(SSHConfig(host="example.invalid", user="fixture"), local_staging=tmp_path)
    h = JobHandle("42", JobSpec("offline", "generic_sbatch", {}, output_dir="run"),
                  state=JobState.RUNNING, remote_path="/remote/hpc/offline")
    calls = []
    def ssh(cmd, check=False):
        calls.append(cmd)
        return responses(cmd.split()[0])
    b._run_ssh = ssh
    return b, h, calls


@pytest.mark.parametrize("queue,accounting", [
    (reply(code=255), reply(code=255)),
    (reply(), reply()),
    (reply("COMPLETED\n"), reply("42.batch|COMPLETED|0:0\n")),
    (reply(), reply("42|COMPLETED|invalid\n")),
    (reply(), reply("42|RUNNING|0:0\n")),
    (reply(), reply("42|COMPLETED|0:0\n42|FAILED|1:0\n")),
])
def test_unconfirmed_status_stops_without_success(tmp_path, queue, accounting):
    b, h, calls = fixture(tmp_path, lambda name: {"squeue": queue, "sacct": accounting}[name])
    result = b.wait(h, poll_seconds=0)
    assert result.state == JobState.UNVERIFIED and not result.ok
    assert len(calls) == 8
    assert "Could not verify" in result.stderr


@pytest.mark.parametrize("state,exit_code,target", [
    ("FAILED", "1:0", JobState.FAILED),
    ("TIMEOUT", "0:15", JobState.FAILED),
    ("CANCELLED by 1000", "0:0", JobState.CANCELLED),
    ("COMPLETED", "1:0", JobState.FAILED),
    ("COMPLETED", "0:9", JobState.FAILED),
    ("COMPLETED", "0:0", JobState.COMPLETED),
])
def test_accounting_and_metrics_path(tmp_path, state, exit_code, target):
    replies = {"squeue": reply(), "sacct": reply(f"42|{state}|{exit_code}\n"),
               "cat": reply('{"residual":0.25}')}
    b, h, calls = fixture(tmp_path, replies.__getitem__)
    result = b.wait(h, poll_seconds=0)
    assert result.state == target
    assert result.ok == (target == JobState.COMPLETED)
    if result.ok:
        assert result.metrics == {"residual": 0.25}
        assert calls[-1] == "cat /remote/hpc/offline/run/metrics.json"
    else:
        assert not any(c.startswith("cat ") for c in calls)


@pytest.mark.parametrize("metrics", [reply(code=1), reply("[]"), reply('{"residual": NaN}'), reply("{}")])
def test_completed_without_valid_metrics_is_not_reported_as_success(tmp_path, metrics):
    responses = {"squeue": reply(), "sacct": reply("42|COMPLETED|0:0\n"), "cat": metrics}
    b, h, _ = fixture(tmp_path, responses.__getitem__)
    result = b.wait(h, poll_seconds=0)
    assert result.state == JobState.UNVERIFIED
    assert not result.ok


def test_accounting_delay_recovers(tmp_path):
    delayed = iter([reply(), reply(), reply("42|COMPLETED|0:0\n")])
    def responses(cmd):
        if cmd == "sacct":
            return next(delayed)
        return reply('{"residual":1}') if cmd == "cat" else reply()
    b, h, _ = fixture(tmp_path, responses)
    assert b.wait(h, poll_seconds=0).ok


@pytest.mark.parametrize("pred,gold", [
    ("1423", "42"), ("2 and 5", "25"), ("042", "42"), ("-42", "42"),
    ("42.5", "42"), ("42.5kg", "42"), ("id42", "42"), ("42 or 53", "42"), ("1423", "4"),
])
def test_numeric_false_positives_do_not_earn_digit_or_substring_credit(pred, gold):
    scores = fact_recall_scores(pred, gold)
    assert scores["digit_em"] == scores["contains_gold"] == scores["primary_score"] == 0


@pytest.mark.parametrize("pred,gold", [(" 042 ", "042"), ("the code is 203", "203"), ("-42", "-42")])
def test_whole_numeric_match_retained(pred, gold):
    assert fact_recall_scores(pred, gold)["digit_em"] == 1


class ScriptedModel(torch.nn.Module):
    def __init__(self, sequence):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 2)
        self.sequence = iter(sequence)
        self.calls = 0
        self.generation_config = SimpleNamespace(eos_token_id=[8, 9])
    def forward(self, *args, **kwargs):
        self.calls += 1
        logits = torch.zeros(1, 1, 10)
        logits[0, 0, next(self.sequence)] = 1
        return SimpleNamespace(logits=logits, past_key_values=("past",))
    def get_input_embeddings(self):
        return self.embedding


@pytest.mark.parametrize("cache", [None, ("past",)])
def test_shared_limit_and_eos_in_both_generation_paths(cache):
    m = ScriptedModel([2, 8, 3])
    assert greedy_continue(m, torch.zeros(2, 2), 10, past_key_values=cache) == [2]
    assert m.calls == 2
    m = ScriptedModel([2, 3, 4])
    assert greedy_continue(m, torch.zeros(2, 2), 2, past_key_values=cache) == [2, 3]
    assert m.calls == 2
    assert greedy_continue(m, torch.zeros(2, 2), 0, past_key_values=cache) == []


def test_gold_length_must_not_create_a_correct_prefix():
    m = ScriptedModel([4, 2, 9])
    encoder = SimpleNamespace(
        width=2, soft_tokens=1, lora_modules=None, encode=lambda x: x[:, -1:, :],
        qa_prefix=lambda mem, q: torch.cat((mem, q), dim=1))
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(str(i) for i in ids))
    row = {"document_ids": [1, 2], "question_ids": [3], "response_ids": [4], "response": "4"}
    score = score_isolated_qa_row(m, encoder, m.embedding, row, tokenizer, max_new_tokens=5)
    assert score["pred"] == "42" and score["exact_match"] == score["digit_em"] == 0


def test_release_cli_blocks_live_slurm(monkeypatch, capsys):
    import hpc_agent.__main__ as cli
    monkeypatch.setattr(cli, "run_agent", lambda _cfg: pytest.fail("unexpected agent launch"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--backend", "slurm_ssh"])
    assert exc.value.code == 2
    assert "live Slurm submission is disabled" in capsys.readouterr().err
