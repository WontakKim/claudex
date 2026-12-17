"""Tests for the shared ~/.claudex path resolver module."""

import ast
import sys
from pathlib import Path

import pytest

from claudex import paths

_PACKAGE_DIR = Path(paths.__file__).parent


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))


def test_runtime_dir_is_dot_claudex_under_home(tmp_path: Path) -> None:
    assert paths.runtime_dir() == tmp_path / ".claudex"


def test_settings_file_is_under_runtime_dir(tmp_path: Path) -> None:
    assert paths.settings_file() == tmp_path / ".claudex" / "settings.json"


def test_daemon_record_file_is_gateway_pid_under_runtime_dir(tmp_path: Path) -> None:
    assert paths.daemon_record_file() == tmp_path / ".claudex" / "gateway.pid"


def test_log_file_is_under_runtime_dir(tmp_path: Path) -> None:
    assert paths.log_file() == tmp_path / ".claudex" / "gateway.log"


def test_gptpro_paths_are_under_the_gptpro_runtime_dir(tmp_path: Path) -> None:
    expected_dir = tmp_path / ".claudex" / "gptpro"
    assert paths.gptpro_dir() == expected_dir
    assert paths.gptpro_chrome_profile_dir() == expected_dir / "chrome-profile"
    assert paths.gptpro_session_file() == expected_dir / "session.json"


def test_accounts_dir_is_under_the_accounts_root(tmp_path: Path) -> None:
    assert paths.accounts_dir("claude") == tmp_path / ".claudex" / "accounts" / "claude"


@pytest.mark.parametrize(
    "provider", ["", ".", "..", "a/b", "a\\b", "C:", "C:claude", "D:claude"]
)
def test_provider_rejects_unsafe_names(provider: str) -> None:
    with pytest.raises(ValueError):
        paths.accounts_dir(provider)


def test_claude_account_pool_dir_is_under_runtime_dir(tmp_path: Path) -> None:
    assert (
        paths.claude_account_pool_dir()
        == tmp_path / ".claudex" / "claude-account-pool"
    )


def test_claude_account_pool_dir_is_a_child_of_runtime_dir() -> None:
    assert paths.claude_account_pool_dir().parent == paths.runtime_dir()


def test_claude_account_pool_runtime_db_is_under_the_pool_dir(tmp_path: Path) -> None:
    assert (
        paths.claude_account_pool_runtime_db()
        == tmp_path
        / ".claudex"
        / "claude-account-pool"
        / "claude-account-pool-runtime.sqlite3"
    )


def test_claude_account_pool_lock_is_under_the_pool_dir(tmp_path: Path) -> None:
    assert (
        paths.claude_account_pool_lock()
        == tmp_path / ".claudex" / "claude-account-pool" / "balanced-router.lock"
    )


def test_do_not_create_the_runtime_directory(tmp_path: Path) -> None:
    paths.runtime_dir()
    paths.settings_file()
    paths.daemon_record_file()
    paths.daemon_launch_lock()
    paths.log_file()
    paths.gptpro_dir()
    paths.gptpro_chrome_profile_dir()
    paths.gptpro_session_file()
    paths.gptpro_locators_file()
    paths.gptpro_profile_lock()
    paths.gptpro_output_dir()
    paths.accounts_dir("claude")
    paths.claude_account_pool_dir()
    paths.claude_account_pool_runtime_db()
    paths.claude_account_pool_lock()
    assert not (tmp_path / ".claudex").exists()


def test_imports_only_stdlib() -> None:
    source = (_PACKAGE_DIR / "paths.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "paths must not depend on package-relative imports"
            assert node.module is not None
            assert node.module.split(".")[0] in sys.stdlib_module_names


def test_consumers_use_shared_paths_for_settings_and_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from claudex.config import GatewayConfig
    from claudex.config.schema import SETTINGS_KEYS
    from claudex.gptpro.session import session_status

    for variable in SETTINGS_KEYS.values():
        monkeypatch.delenv(variable, raising=False)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(paths, "runtime_dir", lambda: runtime)
    settings = runtime / "settings.json"
    settings.write_text('{"port": 9012}', encoding="utf-8")

    config = GatewayConfig.load()
    assert config.settings_file == settings
    assert config.port == 9012
    assert GatewayConfig.from_env().settings_file == settings
    assert session_status()["path"] == runtime / "gptpro" / "session.json"


def test_cli_daemon_uses_shared_paths_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from claudex.cli import daemon

    record_file = tmp_path / "shared-daemon-record.json"
    monkeypatch.setattr(paths, "daemon_record_file", lambda: record_file)
    daemon._write_daemon_record(123, "127.0.0.1", 54321, "synthetic-nonce")
    assert record_file.is_file()
    assert daemon._read_daemon_record() == (
        {"pid": 123, "host": "127.0.0.1", "port": 54321, "nonce": "synthetic-nonce"},
        "",
    )


def test_gptpro_output_dir_is_under_the_gptpro_runtime_dir(tmp_path: Path) -> None:
    output_dir = getattr(paths, "gptpro_output_dir", None)
    assert output_dir is not None, "paths does not define gptpro_output_dir"
    assert output_dir() == tmp_path / ".claudex" / "gptpro" / "outputs"
