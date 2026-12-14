"""cli_main() must never start itself.

When pip installed a console script named infinite-context that called cli_main(),
that script was the first infinite-context on PATH, so cli_main() ran it again, which
ran it again, without end. In the Docker image the script replaced the Rust binary in
/usr/local/bin, so `infinite-context bench` kept starting copies of itself until the CI
runner was killed.

Run with: ``python -m pytest tests/test_cli_main.py``
"""

import subprocess
import sys

import pytest

import infinite_context


def test_cli_main_does_not_run_itself(monkeypatch, tmp_path):
    script = tmp_path / "infinite-context"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)

    def refuse(*args, **kwargs):
        raise AssertionError(f"cli_main started a process: {args[0]}")

    monkeypatch.setattr(sys, "argv", [str(script), "bench"])
    monkeypatch.setattr("shutil.which", lambda name: str(script))
    monkeypatch.setattr(subprocess, "run", refuse)

    with pytest.raises(SystemExit) as exit_info:
        infinite_context.cli_main()
    assert exit_info.value.code == 1


def test_cli_main_runs_a_different_binary(monkeypatch, tmp_path):
    rust_binary = tmp_path / "bin" / "infinite-context"
    rust_binary.parent.mkdir()
    rust_binary.write_text("")
    calls = []

    class Done:
        returncode = 0

    monkeypatch.setattr(sys, "argv", [str(tmp_path / "python-script"), "bench"])
    monkeypatch.setattr("shutil.which", lambda name: str(rust_binary))
    monkeypatch.setattr(subprocess, "run", lambda cmd: calls.append(cmd) or Done())

    with pytest.raises(SystemExit) as exit_info:
        infinite_context.cli_main()
    assert exit_info.value.code == 0
    assert calls == [[str(rust_binary), "bench"]]


def test_wheel_installs_no_console_script():
    from importlib.metadata import distribution

    entry_points = distribution("infinite-context").entry_points
    assert [ep for ep in entry_points if ep.group == "console_scripts"] == []
