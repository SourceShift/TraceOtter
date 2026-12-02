"""Redaction covers every episode field, and no pipeline output keeps a secret."""

from __future__ import annotations

import json

import pytest

from traceotter.adapters import parse_file
from traceotter.pipeline import run_pipeline
from traceotter.redact import redact_text, scan_for_secrets

GITHUB_TOKEN = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
PRIVATE_KEY = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"


@pytest.mark.parametrize("secret", [
    GITHUB_TOKEN,
    "github_pat_" + "11ABCDEFG0123456789_abcdefghijklmnop",
    AWS_KEY,
    PRIVATE_KEY,
    JWT,
    "xoxb-" + "1234567890-abcdefghij",
    "sk-ant-" + "api03-abcdefghijklmnopqrstuvwx",
    "hf_" + "abcdefghijklmnopqrstuvwx",
    "postgres://admin:hunter2secret@db.internal:5432/app",
])
def test_known_credential_shapes_are_redacted(secret):
    redacted = redact_text(f"value: {secret} end")
    assert secret not in redacted
    assert scan_for_secrets(redacted) == []


def test_short_assignment_secrets_are_redacted():
    assert "hunter2" not in redact_text("password=hunter2")


def test_private_path_prefixes_are_rewritten():
    assert redact_text("/Users/alice/ps/app/main.py") == "~/ps/app/main.py"
    assert redact_text("/Volumes/disk1/ps/app") == "<volume>/ps/app"


def test_a_bare_home_dir_is_rewritten_at_any_delimiter():
    # Seen in a real mini-ork export: an env dump inside a JSON-escaped string.
    assert redact_text('"HOME": "/Users/admin"') == '"HOME": "~"'
    assert redact_text('env \\"/Users/admin\\" x') == 'env \\"~\\" x'
    assert redact_text("HOME=/Users/admin") == "HOME=~"
    assert redact_text("cd /Volumes/docker-ssd && ls") == "cd <volume> && ls"


def _secret_session(tmp_path):
    rows = [
        {"cwd": "/Users/alice/ps/app", "message": {"role": "user",
                                                    "content": f"deploy with token {GITHUB_TOKEN}"}},
        {"cwd": "/Users/alice/ps/app", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Bash",
             "input": {"command": f"AWS_ACCESS_KEY_ID={AWS_KEY} pytest -q /Volumes/disk1/ps/app/tests"}},
            {"type": "tool_use", "id": "t2", "name": "Write",
             "input": {"file_path": "/Users/alice/ps/app/config.py", "content": PRIVATE_KEY}}]}},
        {"cwd": "/Users/alice/ps/app", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "5 passed", "is_error": False}]}},
        {"cwd": "/Users/alice/ps/app", "message": {"role": "assistant", "content": f"final: done {JWT}"}},
    ]
    path = tmp_path / "history" / "secret-session.jsonl"
    path.parent.mkdir()
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_every_episode_field_is_scrubbed(tmp_path):
    episode = parse_file(_secret_session(tmp_path))
    serialized = json.dumps(episode.to_dict())
    for secret in (GITHUB_TOKEN, AWS_KEY, JWT, "alice", "/Volumes/disk1"):
        assert secret not in serialized, secret
    assert scan_for_secrets(serialized) == []
    assert episode.cwd == "~/ps/app"
    assert episode.outcome.files_written == ["~/ps/app/config.py"]


def test_no_pipeline_output_file_keeps_a_secret(tmp_path):
    _secret_session(tmp_path)
    out = tmp_path / "out"
    run_pipeline([tmp_path / "history"], out)
    episodes = (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(episodes) == 1, "the secret-laden session must actually be ingested"
    written = [p for p in out.rglob("*") if p.is_file()]
    for path in written:
        text = path.read_text(encoding="utf-8", errors="replace")
        assert scan_for_secrets(text) == [], path
        for secret in (GITHUB_TOKEN, AWS_KEY, JWT):
            assert secret not in text, path
