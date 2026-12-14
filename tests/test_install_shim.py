"""Tests for the opt-in PATH shim installer (install.sh --bin)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "integrations" / "hermes" / "factkit" / "install.sh"


def _run(args, env: dict | None = None):
    full = dict(os.environ)
    full.pop("FACTKIT_CHECK_VERBOSE", None)
    full.update(env or {})
    return subprocess.run(args, cwd=REPO, env=full, text=True, capture_output=True)


def _env(tmp_path: Path) -> dict:
    return {
        "HOME": str(tmp_path),
        "HERMES_PLUGINS": str(tmp_path / "plugins"),
        "FACTKIT_BIN_DIR": str(tmp_path / "bin"),
    }


def test_bin_creates_executable_shim_with_repo_path(tmp_path):
    res = _run(["bash", str(INSTALL), "--bin"], env=_env(tmp_path))
    assert res.returncode == 0, res.stderr

    shim = tmp_path / "bin" / "factkit"
    assert shim.is_file()
    assert os.access(shim, os.X_OK)
    content = shim.read_text()
    assert str(REPO) in content
    assert "@FACTKIT_REPO@" not in content


def test_bin_idempotent(tmp_path):
    env = _env(tmp_path)
    first = _run(["bash", str(INSTALL), "--bin"], env=env)
    assert first.returncode == 0, first.stderr
    shim = tmp_path / "bin" / "factkit"
    before = shim.read_bytes()

    second = _run(["bash", str(INSTALL), "--bin"], env=env)
    assert second.returncode == 0, second.stderr
    assert shim.read_bytes() == before


def test_check_bin_ok_after_install(tmp_path):
    env = _env(tmp_path)
    assert _run(["bash", str(INSTALL), "--bin"], env=env).returncode == 0

    res = _run(["bash", str(INSTALL), "--check", "--bin"], env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.strip() == "OK"


def test_check_bin_fails_when_shim_absent(tmp_path):
    env = _env(tmp_path)
    assert _run(["bash", str(INSTALL)], env=env).returncode == 0

    res = _run(["bash", str(INSTALL), "--check", "--bin"], env=env)
    assert res.returncode == 1
    assert "DRIFT factkit (shim)" in res.stdout


def test_bin_refuses_foreign_file(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    foreign = bin_dir / "factkit"
    foreign.write_bytes(b"#!/bin/sh\necho foreign\n")

    res = _run(["bash", str(INSTALL), "--bin"], env=_env(tmp_path))
    assert res.returncode == 1
    assert str(foreign) in res.stderr
    assert foreign.read_bytes() == b"#!/bin/sh\necho foreign\n"
