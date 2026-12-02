"""Naming a test runner is not running one."""

from __future__ import annotations

from traceotter.adapters import is_verification_command


def test_searching_or_printing_a_runner_name_is_not_verification():
    assert not is_verification_command("grep -n 'pytest\\|MINI_ORK_TEST_CMD' recipes/verifiers/test.py | head -40")
    assert not is_verification_command('cd /w\necho "=== make lint ==="; grep -n "^lint:" -A 6 Makefile')
    assert not is_verification_command("git log --oneline -- tests/test_parser.py | head")


def test_running_a_runner_is_verification():
    assert is_verification_command("pytest -q tests/test_parser.py")
    assert is_verification_command("cd /w\nenv CI=1 pytest -q")
    assert is_verification_command("ruff check . && npm run test")
    assert not is_verification_command("pip install pytest")
