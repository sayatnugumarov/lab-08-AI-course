"""Bad checkpoints and mismatched resumes: non-zero exit, a message, no traceback, no --out."""

import json

import pytest

from conftest import run_module
from shoplearn import checkpoint


@pytest.fixture
def good(cli, tmp_path):
    path = tmp_path / "good.json"
    code, _, _ = cli("train", "--fee", 200, "--days", 300, "--seed", 0, "--out", path)
    assert code == 0
    return path


def _edit(good, change, resign=False):
    """The good checkpoint with ``change(document)`` applied; ``resign`` fixes its checksum,
    so that the damage gets past the checksum to the consistency checks behind it."""
    document = json.loads(good.read_text())
    change(document)
    if resign:
        document["sha256"] = checkpoint._digest(document["body"])
    return json.dumps(document)


def _set(*keys_and_value):
    """A change that sets ``document[k1][k2]...[kn] = value``."""
    *keys, last, value = keys_and_value

    def change(document):
        for key in keys:
            document = document[key]
        document[last] = value
    return change


DAMAGE = {
    "truncated": lambda good: good.read_text()[: len(good.read_text()) // 2],
    "cut one byte": lambda good: good.read_text().rstrip()[:-1],
    "empty": lambda good: "",
    "not json": lambda good: "\x00\x01 this is not a checkpoint",
    "json list": lambda good: "[1, 2, 3]",
    "other format": lambda good: json.dumps({"format": "something-else", "version": 1}),
    "version 2": lambda good: _edit(good, _set("version", 2)),
    "no version": lambda good: _edit(good, lambda d: d.pop("version")),
    "edited q": lambda good: _edit(good, _set("body", "q", 0, 0, 1.0)),
    "NaN in q": lambda good: good.read_text().replace(
        repr(json.loads(good.read_text())["body"]["q"][0][0]), "NaN", 1),
    "visits do not add up": lambda good: _edit(good, _set("body", "visits", 0, 0, 10**6), True),
    "value on illegal order": lambda good: _edit(good, _set("body", "q", 10, 10, 1.0), True),
    "day past the horizon": lambda good: _edit(good, _set("body", "env", "day", 100), True),
    "missing agent generator": lambda good: _edit(
        good, lambda d: d["body"].pop("agent_rng"), True),
    "negative fee": lambda good: _edit(good, _set("body", "settings", "fee", -1), True),
}


@pytest.fixture(params=sorted(DAMAGE))
def damaged(request, good, tmp_path):
    path = tmp_path / "damaged.json"
    path.write_text(DAMAGE[request.param](good))
    return path


def _clean_failure(code, stdout, stderr):
    assert code != 0
    assert stderr.startswith("shoplearn: error:") and "Traceback" not in stderr
    assert len(stderr.strip().splitlines()) == 1


def test_evaluate_refuses_damaged_checkpoint(cli, damaged):
    code, stdout, stderr = cli("evaluate", damaged)
    _clean_failure(code, stdout, stderr)
    assert stdout == ""


def test_resume_refuses_damaged_checkpoint(cli, damaged, tmp_path):
    out = tmp_path / "out.json"
    _clean_failure(*cli("train", "--fee", 200, "--days", 10, "--seed", 0,
                        "--resume", damaged, "--out", out))
    assert not out.exists()


def test_resume_refuses_missing_checkpoint(cli, tmp_path):
    out = tmp_path / "out.json"
    code, stdout, stderr = cli("train", "--fee", 200, "--days", 10, "--seed", 0,
                               "--resume", tmp_path / "absent.json", "--out", out)
    _clean_failure(code, stdout, stderr)
    assert "not found" in stderr and not out.exists()


def test_directory_instead_of_checkpoint(cli, tmp_path):
    _clean_failure(*cli("evaluate", tmp_path))


def test_version_message_names_the_version(cli, good, tmp_path):
    path = tmp_path / "v2.json"
    path.write_text(_edit(good, _set("version", 2)))
    assert "version 2" in cli("evaluate", path)[2]


def test_truncated_checkpoint_in_a_fresh_interpreter(good, tmp_path):
    path = tmp_path / "cut.json"
    path.write_bytes(good.read_bytes()[:500])
    done = run_module("train", "--fee", 200, "--days", 5, "--seed", 0, "--resume", path,
                      "--out", path)
    assert done.returncode != 0 and "Traceback" not in done.stderr
    assert "truncated" in done.stderr
    assert path.read_bytes() == good.read_bytes()[:500]   # --out (here the same file) untouched


@pytest.mark.parametrize("flags, named", [
    (["--fee", 100, "--seed", 0], "--fee"),
    (["--fee", 200, "--seed", 1], "--seed"),
    (["--fee", 200, "--seed", 0, "--alpha", 0.25], "--alpha"),
    (["--fee", 200, "--seed", 0, "--half-life", "inf"], "--half-life"),
    (["--fee", 200, "--seed", 0, "--epsilon", 0.1], "--epsilon"),
])
def test_mismatched_resume_is_refused(cli, good, tmp_path, flags, named):
    out = tmp_path / "out.json"
    code, stdout, stderr = cli("train", *flags, "--days", 10, "--resume", good, "--out", out)
    _clean_failure(code, stdout, stderr)
    assert named in stderr and "do not match" in stderr
    assert not out.exists()


def test_mismatch_with_out_equal_to_resume_keeps_the_file(cli, good):
    before = good.read_bytes()
    code, _, _ = cli("train", "--fee", 999, "--seed", 0, "--days", 10, "--resume", good,
                     "--out", good)
    assert code != 0 and good.read_bytes() == before


@pytest.mark.parametrize("flags", [["--seed", 0], ["--fee", 200]])
def test_resume_still_needs_fee_and_seed(cli, good, tmp_path, flags):
    out = tmp_path / "out.json"
    code, _, stderr = cli("train", *flags, "--days", 10, "--resume", good, "--out", out)
    assert code != 0 and "required" in stderr and not out.exists()
