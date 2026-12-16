"""Tests for gateway configuration sources and model routing."""

import io
import json
import os
import stat
from pathlib import Path

import pytest

from claudex.config import (
    BUILTIN_ROUTE_PROVIDERS,
    SETTINGS_KEYS,
    AnthropicCompatibleProvider,
    ConfigError,
    GatewayConfig,
    OpenAICompatibleProvider,
    RouteTarget,
    parse_claude_account_id,
    parse_claude_account_routing,
    parse_compaction_model,
    parse_route_target,
    update_settings_file,
)


@pytest.fixture(autouse=True)
def clear_settings_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in SETTINGS_KEYS.values():
        monkeypatch.delenv(env_name, raising=False)


def test_max_reasoning_effort_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDEX_REASONING_EFFORT", "max")
    assert GatewayConfig.from_env().reasoning_effort_override == "max"


@pytest.mark.parametrize("tier", ["fast", "ultrafast"])
def test_codex_service_tier_is_accepted_from_env(
    monkeypatch: pytest.MonkeyPatch, tier: str,
) -> None:
    monkeypatch.setenv("CLAUDEX_CODEX_SERVICE_TIER", tier)
    assert GatewayConfig.from_env().codex_service_tier == tier


def test_invalid_codex_service_tier_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDEX_CODEX_SERVICE_TIER", "priority")
    with pytest.raises(ConfigError, match="CLAUDEX_CODEX_SERVICE_TIER"):
        GatewayConfig.from_env()


def test_empty_codex_service_tier_env_disables_feature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLAUDEX_CODEX_SERVICE_TIER", "")
    assert GatewayConfig.from_env().codex_service_tier is None


def test_log_level_is_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDEX_LOG_LEVEL", "DEBUG")
    assert GatewayConfig.from_env().log_level == "debug"


def test_invalid_log_level_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDEX_LOG_LEVEL", "verbose")
    with pytest.raises(ConfigError, match="CLAUDEX_LOG_LEVEL"):
        GatewayConfig.from_env()


@pytest.mark.parametrize("port", ["0", "65536"])
def test_port_must_be_in_tcp_range(monkeypatch: pytest.MonkeyPatch, port: str) -> None:
    monkeypatch.setenv("CLAUDEX_PORT", port)
    with pytest.raises(ConfigError, match="between 1 and 65535"):
        GatewayConfig.from_env()


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_non_loopback_bind_requires_local_token(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("CLAUDEX_HOST", host)
    monkeypatch.delenv("CLAUDEX_LOCAL_TOKEN", raising=False)
    with pytest.raises(ConfigError, match="CLAUDEX_LOCAL_TOKEN"):
        GatewayConfig.from_env()


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_non_loopback_bind_accepts_local_token(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("CLAUDEX_HOST", host)
    monkeypatch.setenv("CLAUDEX_LOCAL_TOKEN", "secret")
    assert GatewayConfig.from_env().host == host


def test_model_names_must_not_be_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDEX_MODEL_MAP", '{"":"codex:gpt-5.6-sol"}')
    with pytest.raises(ConfigError, match="CLAUDEX_MODEL_MAP"):
        GatewayConfig.from_env()


def test_context_window_map_is_accepted_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLAUDEX_CONTEXT_WINDOW_MAP", '{"codex:gpt-5.6-sol": 872000}')
    assert GatewayConfig.from_env().context_window_map == {"codex:gpt-5.6-sol": 872000}


def test_malformed_context_window_map_json_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLAUDEX_CONTEXT_WINDOW_MAP", "{not json")
    with pytest.raises(ConfigError, match="CLAUDEX_CONTEXT_WINDOW_MAP"):
        GatewayConfig.from_env()


@pytest.mark.parametrize("raw", ["[]", '"gpt-5.6-sol"', "872000", "null"])
def test_non_object_context_window_map_fails(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("CLAUDEX_CONTEXT_WINDOW_MAP", raw)
    with pytest.raises(ConfigError, match="CLAUDEX_CONTEXT_WINDOW_MAP"):
        GatewayConfig.from_env()


@pytest.mark.parametrize("value", [None, "872000", True, 0, -1, 872000.5])
def test_context_window_map_values_must_be_positive_integers(
    monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    monkeypatch.setenv(
        "CLAUDEX_CONTEXT_WINDOW_MAP", json.dumps({"codex:gpt-5.6-sol": value})
    )
    with pytest.raises(ConfigError, match="CLAUDEX_CONTEXT_WINDOW_MAP"):
        GatewayConfig.from_env()


def test_context_window_map_keys_must_be_strings(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="context_window_map"):
        GatewayConfig._from_sources(
            {"context_window_map": {1: 872000}}, tmp_path / "settings.json"
        )


@pytest.mark.parametrize("target", ["code:gpt-5.6-sol", "gpt-5.6-sol"])
def test_context_window_map_keys_require_known_provider_prefix(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setenv(
        "CLAUDEX_CONTEXT_WINDOW_MAP", json.dumps({target: 872000})
    )

    with pytest.raises(ConfigError) as error:
        GatewayConfig.from_env()

    message = str(error.value)
    assert f"model target {target!r}" in message
    assert "known providers: codex, kimi, grok" in message


class TestSettingsFile:
    @staticmethod
    def _write(tmp_path: Path, payload: object) -> Path:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps(payload), encoding="utf-8")
        return settings_file

    def test_values_apply_with_native_types(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            {
                "port": 9090,
                "model_map": {"haiku": "codex:gpt-5.6-luna"},
            },
        )

        config = GatewayConfig.load(settings_file)

        assert config.port == 9090
        assert config.model_map == {"haiku": "codex:gpt-5.6-luna"}

    def test_context_window_map_applies_with_native_values(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"context_window_map": {"codex:gpt-5.6-sol": 872000}}
        )

        assert GatewayConfig.load(settings_file).context_window_map == {
            "codex:gpt-5.6-sol": 872000
        }

    def test_context_window_map_env_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"context_window_map": {"codex:gpt-5.6-sol": 272000}}
        )
        monkeypatch.setenv(
            "CLAUDEX_CONTEXT_WINDOW_MAP", '{"codex:gpt-5.6-sol": 872000}'
        )

        assert GatewayConfig.load(settings_file).context_window_map == {
            "codex:gpt-5.6-sol": 872000
        }

    def test_empty_context_window_map_env_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"context_window_map": {"codex:gpt-5.6-sol": 872000}}
        )
        monkeypatch.setenv("CLAUDEX_CONTEXT_WINDOW_MAP", "")

        assert GatewayConfig.load(settings_file).context_window_map == {}

    @pytest.mark.parametrize(
        "value", [["gpt-5.6-sol"], {"codex:gpt-5.6-sol": True}]
    )
    def test_invalid_context_window_map_setting_fails(
        self, tmp_path: Path, value: object
    ) -> None:
        settings_file = self._write(tmp_path, {"context_window_map": value})

        with pytest.raises(ConfigError, match='settings.json key "context_window_map"'):
            GatewayConfig.load(settings_file)

    def test_null_context_window_map_setting_means_no_overrides(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(tmp_path, {"context_window_map": None})

        assert GatewayConfig.load(settings_file).context_window_map == {}

    def test_env_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(tmp_path, {"reasoning_effort": "low"})
        monkeypatch.setenv("CLAUDEX_REASONING_EFFORT", "high")
        assert GatewayConfig.load(settings_file).reasoning_effort_override == "high"

    @pytest.mark.parametrize(
        "payload",
        [
            {"gptpro": {"max_concurrent_asks": 4}},
            {"gptpro.max_concurrent_asks": 4},
        ],
    )
    def test_gptpro_concurrency_applies_from_settings_file(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        payload: dict[str, object],
    ) -> None:
        monkeypatch.delenv("GPTPRO_MAX_CONCURRENT_ASKS", raising=False)
        settings_file = self._write(tmp_path, payload)
        assert GatewayConfig.load(settings_file).gptpro_max_concurrent_asks == 4

    @pytest.mark.parametrize("value", [True, False, "4", 4.0, None, 0, 11])
    def test_invalid_gptpro_concurrency_in_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: object
    ) -> None:
        monkeypatch.delenv("GPTPRO_MAX_CONCURRENT_ASKS", raising=False)
        settings_file = self._write(tmp_path, {"gptpro": {"max_concurrent_asks": value}})
        message = (
            "must be between 1 and 10" if type(value) is int else "must be an integer"
        )
        with pytest.raises(ConfigError, match=message):
            GatewayConfig.load(settings_file)

    @pytest.mark.parametrize(("value", "expected"), [("1", 1), ("10", 10), ("", 2)])
    def test_gptpro_concurrency_env_overrides_settings_file(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        value: str,
        expected: int,
    ) -> None:
        settings_file = self._write(tmp_path, {"gptpro": {"max_concurrent_asks": 4}})
        monkeypatch.setenv("GPTPRO_MAX_CONCURRENT_ASKS", value)
        assert GatewayConfig.load(settings_file).gptpro_max_concurrent_asks == expected

    @pytest.mark.parametrize("tier", ["fast", "ultrafast"])
    def test_codex_service_tier_applies_from_settings_file(
        self, tmp_path: Path, tier: str
    ) -> None:
        settings_file = self._write(tmp_path, {"codex.service_tier": tier})
        assert GatewayConfig.load(settings_file).codex_service_tier == tier

    def test_nested_registry_groups_apply_from_settings_file(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path,
            {
                "codex": {"service_tier": "fast"},
                "compaction": {"model": "claude:claude-opus-5"},
                "claude_account": {"routing": {"mode": "fallback"}},
            },
        )

        config = GatewayConfig.load(settings_file)

        assert config.codex_service_tier == "fast"
        assert config.compaction_model == "claude:claude-opus-5"
        assert config.claude_account_routing_mode == "fallback"

    def test_duplicate_flat_and_nested_registry_key_fails(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path,
            {
                "codex.service_tier": "fast",
                "codex": {"service_tier": "fast"},
            },
        )

        with pytest.raises(ConfigError, match="codex\\.service_tier"):
            GatewayConfig.load(settings_file)

    def test_unknown_nested_registry_key_fails(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"codex": {"tier": "fast"}})

        with pytest.raises(
            ConfigError, match="unknown keys: codex\\.tier.*codex\\.service_tier"
        ):
            GatewayConfig.load(settings_file)

    def test_non_object_registry_group_fails(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"codex": "fast"})

        with pytest.raises(ConfigError, match='key "codex" must contain a JSON object'):
            GatewayConfig.load(settings_file)

    def test_update_renders_dotted_key_as_nested_group(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {})

        update_settings_file(settings_file, {"codex.service_tier": "fast"})

        assert json.loads(settings_file.read_text(encoding="utf-8")) == {
            "codex": {"service_tier": "fast"}
        }

    def test_update_migrates_legacy_dotted_keys_and_preserves_other_keys(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path,
            {
                "codex.service_tier": "fast",
                "compaction.model": "claude:claude-opus-5",
                "port": 9090,
            },
        )

        update_settings_file(settings_file, {"log_level": "debug"})

        assert json.loads(settings_file.read_text(encoding="utf-8")) == {
            "codex": {"service_tier": "fast"},
            "compaction": {"model": "claude:claude-opus-5"},
            "port": 9090,
            "log_level": "debug",
        }

    @pytest.mark.parametrize("existing", [False, True])
    @pytest.mark.parametrize("phase", ["creation", "staging", "destination"])
    def test_update_keeps_sensitive_settings_private(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        existing: bool, phase: str,
    ) -> None:
        settings_file = tmp_path / "settings.json"
        sensitive_settings = {
            "local_token": "dummy-token-é",
            "custom_providers": {"dummy": {"api_key": "dummy-api-key"}},
        }
        updates: dict[str, object] = {}
        if existing:
            settings_file.write_text(json.dumps(sensitive_settings), encoding="utf-8")
            settings_file.chmod(0o600)
        else:
            updates.update(sensitive_settings)
        updates["port"] = 9090
        tmp_path.chmod(0o755)
        observed_modes: dict[str, int] = {}
        created_sizes: list[int] = []
        real_open = os.open
        real_text_open = io.open
        real_replace = os.replace

        def record_creation(file_descriptor: int) -> None:
            file_stat = os.fstat(file_descriptor)
            observed_modes["creation"] = stat.S_IMODE(file_stat.st_mode)
            created_sizes.append(file_stat.st_size)

        def recording_open(file, flags, mode=0o777, *args, **kwargs):
            file_descriptor = real_open(file, flags, mode, *args, **kwargs)
            if flags & os.O_CREAT and Path(file).parent == tmp_path:
                record_creation(file_descriptor)
            return file_descriptor

        def recording_text_open(file, mode="r", *args, **kwargs):
            handle = real_text_open(file, mode, *args, **kwargs)
            if "w" in mode and isinstance(file, (str, os.PathLike)) and Path(file).parent == tmp_path:
                record_creation(handle.fileno())
            return handle

        def recording_replace(source: Path, destination: Path) -> None:
            assert source.parent == settings_file.parent
            observed_modes["staging"] = stat.S_IMODE(source.stat().st_mode)
            real_replace(source, destination)
            observed_modes["destination"] = stat.S_IMODE(destination.stat().st_mode)

        monkeypatch.setattr(os, "open", recording_open)
        monkeypatch.setattr(io, "open", recording_text_open)
        monkeypatch.setattr(os, "replace", recording_replace)
        previous_umask = os.umask(0o022)
        try:
            update_settings_file(settings_file, updates)
        finally:
            os.umask(previous_umask)

        expected = {**sensitive_settings, "port": 9090}
        assert settings_file.read_text(encoding="utf-8") == (
            json.dumps(expected, indent=2, ensure_ascii=False) + "\n"
        )
        assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o755
        assert created_sizes == [0]
        assert observed_modes[phase] == 0o600
        assert list(tmp_path.iterdir()) == [settings_file]

    def test_update_leaves_preexisting_staging_and_reader_untouched(
        self, tmp_path: Path,
    ) -> None:
        settings_file = self._write(tmp_path, {"local_token": "dummy-token"})
        staging_file = tmp_path / "settings.json.tmp"
        staging_file.write_text("dummy-unrelated-staging", encoding="utf-8")
        staging_file.chmod(0o644)
        original_inode = staging_file.stat().st_ino

        with staging_file.open("r", encoding="utf-8") as existing_reader:
            update_settings_file(settings_file, {"port": 9090})
            assert existing_reader.read() == "dummy-unrelated-staging"

        assert staging_file.read_text(encoding="utf-8") == "dummy-unrelated-staging"
        assert staging_file.stat().st_ino == original_inode
        assert stat.S_IMODE(staging_file.stat().st_mode) == 0o644
        assert json.loads(settings_file.read_text(encoding="utf-8")) == {
            "local_token": "dummy-token", "port": 9090,
        }
        assert set(tmp_path.iterdir()) == {settings_file, staging_file}

    @pytest.mark.parametrize("failure", ["serialization", "replace"])
    def test_update_failure_preserves_destination_and_cleans_owned_staging(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str,
    ) -> None:
        settings_file = self._write(tmp_path, {"local_token": "dummy-original"})
        settings_file.chmod(0o600)
        original = settings_file.read_bytes()
        staging_file = tmp_path / "settings.json.tmp"
        staging_file.write_text("dummy-unrelated-staging", encoding="utf-8")
        updates: dict[str, object] = {"port": 9090}
        error = TypeError if failure == "serialization" else OSError

        def reject_replace(source: Path, destination: Path) -> None:
            assert source != staging_file
            assert source.parent == settings_file.parent
            assert stat.S_IMODE(source.stat().st_mode) == 0o600
            assert settings_file.read_bytes() == original
            assert json.loads(source.read_text(encoding="utf-8")) == {
                "local_token": "dummy-original", "port": 9090,
            }
            raise OSError("dummy replacement failure")

        if failure == "serialization":
            updates["port"] = object()
        else:
            monkeypatch.setattr(os, "replace", reject_replace)

        with pytest.raises(error):
            update_settings_file(settings_file, updates)

        assert settings_file.read_bytes() == original
        assert stat.S_IMODE(settings_file.stat().st_mode) == 0o600
        assert staging_file.read_text(encoding="utf-8") == "dummy-unrelated-staging"
        assert set(tmp_path.iterdir()) == {settings_file, staging_file}

    @pytest.mark.parametrize("contents", [
        "not-json", "[]", '{"unknown_key": true}',
        '{"codex.service_tier": "fast", "codex": {"service_tier": "fast"}}',
    ])
    def test_update_validates_existing_settings_before_any_write(
        self, tmp_path: Path, contents: str,
    ) -> None:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(contents, encoding="utf-8")
        settings_file.chmod(0o600)

        with pytest.raises(ConfigError):
            update_settings_file(settings_file, {"port": 9090})

        assert settings_file.read_text(encoding="utf-8") == contents
        assert stat.S_IMODE(settings_file.stat().st_mode) == 0o600
        assert list(tmp_path.iterdir()) == [settings_file]

    @pytest.mark.parametrize("operation", ["update", "delete"])
    def test_update_validates_requested_keys_before_creating_parent(
        self, tmp_path: Path, operation: str,
    ) -> None:
        settings_file = tmp_path / "missing" / "settings.json"
        updates = {"unknown_key": "dummy"} if operation == "update" else {}
        deletions = ("unknown_key",) if operation == "delete" else ()

        with pytest.raises(ConfigError):
            update_settings_file(settings_file, updates, deletions=deletions)

        assert not settings_file.parent.exists()

    def test_update_creates_missing_parent_without_changing_existing_parent(
        self, tmp_path: Path,
    ) -> None:
        settings_file = tmp_path / "nested" / "runtime" / "settings.json"
        original_parent_mode = stat.S_IMODE(tmp_path.stat().st_mode)
        previous_umask = os.umask(0o022)
        try:
            update_settings_file(settings_file, {"local_token": "dummy-token"})
        finally:
            os.umask(previous_umask)

        assert stat.S_IMODE(tmp_path.stat().st_mode) == original_parent_mode
        assert stat.S_IMODE(settings_file.parent.stat().st_mode) == 0o755
        assert stat.S_IMODE(settings_file.parent.parent.stat().st_mode) == 0o755
        assert stat.S_IMODE(settings_file.stat().st_mode) == 0o600
        assert json.loads(settings_file.read_text(encoding="utf-8")) == {
            "local_token": "dummy-token",
        }
        assert list(settings_file.parent.iterdir()) == [settings_file]

    def test_deleting_last_group_key_removes_group(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path, {"compaction": {"model": "claude:claude-opus-5"}}
        )

        update_settings_file(settings_file, {}, deletions=("compaction.model",))

        assert json.loads(settings_file.read_text(encoding="utf-8")) == {}

    def test_codex_service_tier_env_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(tmp_path, {"codex.service_tier": "invalid"})
        monkeypatch.setenv("CLAUDEX_CODEX_SERVICE_TIER", "fast")
        assert GatewayConfig.load(settings_file).codex_service_tier == "fast"

    def test_empty_env_still_overrides(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(tmp_path, {"model_map": {"haiku": "codex:gpt-5.6-luna"}})
        monkeypatch.setenv("CLAUDEX_MODEL_MAP", "")
        assert GatewayConfig.load(settings_file).model_map == {}

    def test_missing_file_uses_defaults(self, tmp_path: Path) -> None:
        config = GatewayConfig.load(tmp_path / "settings.json")
        assert config.port == 8787
        assert config.model_map == {}
        assert config.log_level == "info"

    def test_default_location_is_gateway_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        gateway_home = tmp_path / ".claudex"
        gateway_home.mkdir()
        (gateway_home / "settings.json").write_text('{"port": 9317}', encoding="utf-8")
        assert GatewayConfig.load().port == 9317

    def test_invalid_json_fails(self, tmp_path: Path) -> None:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text("{not json", encoding="utf-8")
        with pytest.raises(ConfigError, match="not valid JSON"):
            GatewayConfig.load(settings_file)

    def test_non_object_file_fails(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, ["port"])
        with pytest.raises(ConfigError, match="JSON object"):
            GatewayConfig.load(settings_file)

    def test_unknown_key_fails(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"model_mapp": {}})
        with pytest.raises(ConfigError, match="model_mapp"):
            GatewayConfig.load(settings_file)

    def test_non_numeric_port_fails_with_file_label(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"port": "not-a-port"})
        with pytest.raises(ConfigError, match='settings.json key "port"'):
            GatewayConfig.load(settings_file)

    def test_bool_port_fails(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"port": True})
        with pytest.raises(ConfigError, match="must be an integer"):
            GatewayConfig.load(settings_file)

    def test_non_object_model_map_fails(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"model_map": ["haiku"]})
        with pytest.raises(ConfigError, match="JSON object mapping model names"):
            GatewayConfig.load(settings_file)

    def test_paths_expand_user(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"codex_home": "~/.codex-alt"})
        config = GatewayConfig.load(settings_file)
        assert config.codex_home == Path.home() / ".codex-alt"


class TestCustomProviders:
    @staticmethod
    def _write(tmp_path: Path, payload: object) -> Path:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps(payload), encoding="utf-8")
        return settings_file

    @staticmethod
    def _entry(**overrides: object) -> dict[str, object]:
        entry: dict[str, object] = {
            "wire_api": "responses",
            "base_url": "https://model.example/api/v1",
            "api_key": "secret-key",
        }
        entry.update(overrides)
        return entry

    @staticmethod
    def _anthropic_entry(**overrides: object) -> dict[str, object]:
        entry: dict[str, object] = {
            "base_url": "https://messages.example/api",
            "api_key": "anthropic-secret-key",
        }
        entry.update(overrides)
        return entry

    @classmethod
    def _payload(
        cls,
        *,
        name: str = "wrtn",
        entry: object | None = None,
    ) -> dict[str, object]:
        if entry is None:
            entry = cls._entry()
        return {
            "custom_providers": {
                "openai_compatible": {
                    name: entry,
                }
            }
        }

    @classmethod
    def _anthropic_payload(
        cls,
        *,
        name: str = "messages-api",
        entry: object | None = None,
    ) -> dict[str, object]:
        if entry is None:
            entry = cls._anthropic_entry()
        return {
            "custom_providers": {
                "anthropic_compatible": {
                    name: entry,
                }
            }
        }

    def test_file_dict_form_is_parsed(self, tmp_path: Path) -> None:
        config = GatewayConfig.load(self._write(tmp_path, self._payload()))

        assert config.custom_providers == {
            "wrtn": OpenAICompatibleProvider(
                wire_api="responses",
                base_url="https://model.example/api/v1",
                api_key="secret-key",
            )
        }
        assert config.route_providers == (*BUILTIN_ROUTE_PROVIDERS, "wrtn")

    def test_context_window_map_accepts_builtin_and_custom_provider_prefixes(
        self, tmp_path: Path
    ) -> None:
        payload = self._payload()
        payload["context_window_map"] = {
            "grok:shared-model": 500000,
            "wrtn:shared-model": 600000,
        }

        config = GatewayConfig.load(self._write(tmp_path, payload))

        assert config.context_window_map == {
            "grok:shared-model": 500000,
            "wrtn:shared-model": 600000,
        }

    def test_env_json_string_form_is_parsed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = self._payload()["custom_providers"]
        monkeypatch.setenv("CLAUDEX_CUSTOM_PROVIDERS", json.dumps(document))

        assert GatewayConfig.from_env().custom_providers == {
            "wrtn": OpenAICompatibleProvider(
                wire_api="responses",
                base_url="https://model.example/api/v1",
                api_key="secret-key",
            )
        }

    def test_mixed_family_env_json_string_is_parsed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = {
            "anthropic_compatible": {"messages-api": self._anthropic_entry()},
            "openai_compatible": {"responses-api": self._entry()},
        }
        monkeypatch.setenv("CLAUDEX_CUSTOM_PROVIDERS", json.dumps(document))

        config = GatewayConfig.from_env()

        assert isinstance(
            config.custom_providers["responses-api"], OpenAICompatibleProvider
        )
        assert isinstance(
            config.custom_providers["messages-api"], AnthropicCompatibleProvider
        )

    def test_anthropic_tool_schema_regex_compat_defaults_off(
        self, tmp_path: Path
    ) -> None:
        config = GatewayConfig.load(
            self._write(tmp_path, self._anthropic_payload())
        )

        provider = config.custom_providers["messages-api"]
        assert isinstance(provider, AnthropicCompatibleProvider)
        assert provider.tool_schema_regex_compat is False

    @pytest.mark.parametrize("configured", [False, True])
    def test_anthropic_tool_schema_regex_compat_accepts_json_booleans(
        self, tmp_path: Path, configured: bool
    ) -> None:
        config = GatewayConfig.load(
            self._write(
                tmp_path,
                self._anthropic_payload(
                    entry=self._anthropic_entry(
                        tool_schema_regex_compat=configured
                    )
                ),
            )
        )

        provider = config.custom_providers["messages-api"]
        assert isinstance(provider, AnthropicCompatibleProvider)
        assert provider.tool_schema_regex_compat is configured

    def test_anthropic_tool_schema_regex_compat_loads_from_env_json(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = {
            "anthropic_compatible": {
                "messages-api": self._anthropic_entry(
                    tool_schema_regex_compat=True
                )
            }
        }
        monkeypatch.setenv("CLAUDEX_CUSTOM_PROVIDERS", json.dumps(document))

        provider = GatewayConfig.from_env().custom_providers["messages-api"]
        assert isinstance(provider, AnthropicCompatibleProvider)
        assert provider.tool_schema_regex_compat is True

    @pytest.mark.parametrize(
        "configured",
        [None, 0, 1, "false", "true", [], {}],
        ids=["null", "zero", "one", "false-string", "true-string", "list", "object"],
    )
    def test_anthropic_tool_schema_regex_compat_rejects_non_booleans(
        self, tmp_path: Path, configured: object
    ) -> None:
        settings_file = self._write(
            tmp_path,
            self._anthropic_payload(
                entry=self._anthropic_entry(
                    tool_schema_regex_compat=configured
                )
            ),
        )

        with pytest.raises(
            ConfigError,
            match="tool_schema_regex_compat must be a JSON boolean",
        ):
            GatewayConfig.load(settings_file)

    def test_settings_update_preserves_anthropic_regex_compat_option(
        self, tmp_path: Path
    ) -> None:
        payload = self._anthropic_payload(
            entry=self._anthropic_entry(tool_schema_regex_compat=True)
        )
        settings_file = self._write(tmp_path, payload)

        update_settings_file(
            settings_file,
            {"model_map": {"sonnet": "messages-api:upstream-sonnet"}},
        )

        written = json.loads(settings_file.read_text(encoding="utf-8"))
        assert written["custom_providers"] == payload["custom_providers"]
        provider = GatewayConfig.load(settings_file).custom_providers["messages-api"]
        assert isinstance(provider, AnthropicCompatibleProvider)
        assert provider.tool_schema_regex_compat is True

    def test_empty_env_means_no_custom_providers(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(tmp_path, self._payload())
        monkeypatch.setenv("CLAUDEX_CUSTOM_PROVIDERS", "")

        assert GatewayConfig.load(settings_file).custom_providers == {}

    def test_both_families_are_parsed_into_one_route_namespace(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "custom_providers": {
                "openai_compatible": {"responses-api": self._entry()},
                "anthropic_compatible": {
                    "messages-api": self._anthropic_entry()
                },
            },
            "model_map": {"haiku": "messages-api:claude-haiku"},
            "context_window_map": {
                "responses-api:gpt-model": 128000,
                "messages-api:claude-haiku": 200000,
            },
        }

        config = GatewayConfig.load(self._write(tmp_path, payload))

        assert config.custom_providers == {
            "responses-api": OpenAICompatibleProvider(
                wire_api="responses",
                base_url="https://model.example/api/v1",
                api_key="secret-key",
            ),
            "messages-api": AnthropicCompatibleProvider(
                base_url="https://messages.example/api",
                api_key="anthropic-secret-key",
            ),
        }
        assert config.route_providers == (
            *BUILTIN_ROUTE_PROVIDERS,
            "responses-api",
            "messages-api",
        )
        assert config.mapped_route("claude-haiku-4-5") == RouteTarget(
            "messages-api", "claude-haiku"
        )
        assert config.context_window_map == {
            "responses-api:gpt-model": 128000,
            "messages-api:claude-haiku": 200000,
        }

    def test_cross_family_duplicate_provider_name_fails_at_boot(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "custom_providers": {
                "openai_compatible": {
                    "shared": self._entry(api_key="openai-sensitive-key")
                },
                "anthropic_compatible": {
                    "shared": self._anthropic_entry(
                        api_key="anthropic-sensitive-key"
                    )
                },
            }
        }

        with pytest.raises(ConfigError) as error:
            GatewayConfig.load(self._write(tmp_path, payload))

        message = str(error.value)
        assert "provider name 'shared' is configured in both" in message
        assert "openai_compatible" in message
        assert "anthropic_compatible" in message
        assert "openai-sensitive-key" not in message
        assert "anthropic-sensitive-key" not in message

    def test_family_order_is_deterministic(self, tmp_path: Path) -> None:
        payload = {
            "custom_providers": {
                "anthropic_compatible": {
                    "messages-api": self._anthropic_entry()
                },
                "openai_compatible": {"responses-api": self._entry()},
            }
        }

        config = GatewayConfig.load(self._write(tmp_path, payload))

        assert tuple(config.custom_providers) == ("responses-api", "messages-api")

    def test_unknown_family_fails_at_boot(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            {"custom_providers": {"other_compatible": {}}},
        )

        with pytest.raises(
            ConfigError,
            match=(
                "unknown families: other_compatible.*"
                "valid families: openai_compatible, anthropic_compatible"
            ),
        ):
            GatewayConfig.load(settings_file)

    @pytest.mark.parametrize(
        ("name", "overrides", "message"),
        [
            pytest.param(
                "messages-api",
                {"wire_api": "responses"},
                "unknown keys: wire_api.*valid keys: api_key, base_url",
                id="wire-api-is-unknown",
            ),
            pytest.param(
                "messages-api",
                {"base_url": "http://model.example/api"},
                "https is required except for http loopback",
                id="invalid-url",
            ),
            pytest.param(
                "messages-api",
                {"api_key": ""},
                "api_key must be a non-empty string",
                id="empty-api-key",
            ),
            pytest.param(
                "anthropic",
                {},
                "custom provider name 'anthropic' is reserved",
                id="reserved-name",
            ),
        ],
    )
    def test_anthropic_compatible_validation_reuses_existing_rules(
        self,
        tmp_path: Path,
        name: str,
        overrides: dict[str, object],
        message: str,
    ) -> None:
        entry = self._anthropic_entry(api_key="sensitive-api-key")
        entry.update(overrides)
        payload = self._anthropic_payload(name=name, entry=entry)

        with pytest.raises(ConfigError, match=message) as error:
            GatewayConfig.load(self._write(tmp_path, payload))

        assert "sensitive-api-key" not in str(error.value)

    @pytest.mark.parametrize("overlap_field", ["name", "base_url"])
    def test_anthropic_compatible_rejects_credential_in_public_field(
        self, tmp_path: Path, overlap_field: str
    ) -> None:
        api_key = "sensitive-overlap-key"
        name = "messages-api"
        base_url = "https://messages.example/api/v1"
        if overlap_field == "name":
            name = f"messages-{api_key}"
        else:
            base_url = f"https://messages.example/{api_key}/v1"
        payload = self._anthropic_payload(
            name=name,
            entry=self._anthropic_entry(base_url=base_url, api_key=api_key),
        )

        with pytest.raises(ConfigError) as error:
            GatewayConfig.load(self._write(tmp_path, payload))

        message = str(error.value)
        if api_key in message:
            pytest.fail("an Anthropic-compatible credential was exposed")
        assert message.endswith(
            "anthropic_compatible custom provider credential overlaps a public field"
        )

    @pytest.mark.parametrize(
        "base_url",
        [
            pytest.param(
                "https://messages.example/v1?credential=sensitive-overlap-key-unsafe-query",
                id="query",
            ),
            pytest.param(
                "https://messages.example/v1#sensitive-overlap-key-unsafe-fragment",
                id="fragment",
            ),
            pytest.param(
                "https://[sensitive-overlap-key-unsafe-malformed",
                id="malformed-url",
            ),
            pytest.param(
                "http://sensitive-overlap-key.unsafe-insecure.example/v1",
                id="insecure-host",
            ),
        ],
    )
    def test_anthropic_overlap_precedes_unsafe_url_diagnostics(
        self, tmp_path: Path, base_url: str
    ) -> None:
        api_key = "sensitive-overlap-key"
        payload = self._anthropic_payload(
            entry=self._anthropic_entry(base_url=base_url, api_key=api_key)
        )

        with pytest.raises(ConfigError) as error:
            GatewayConfig.load(self._write(tmp_path, payload))

        message = str(error.value)
        if api_key in message or "unsafe-" in message:
            pytest.fail("unsafe Anthropic provider details were exposed")
        assert message.endswith(
            "anthropic_compatible custom provider credential overlaps a public field"
        )

    @pytest.mark.parametrize(
        "anthropic_credential_owns_overlap", [True, False]
    )
    def test_mixed_family_rejects_cross_provider_credential_overlap(
        self,
        tmp_path: Path,
        anthropic_credential_owns_overlap: bool,
    ) -> None:
        overlapping_key = "cross-family-sensitive-key"
        anthropic_key = (
            overlapping_key
            if anthropic_credential_owns_overlap
            else "anthropic-non-overlapping-key"
        )
        openai_key = (
            "openai-non-overlapping-key"
            if anthropic_credential_owns_overlap
            else overlapping_key
        )
        anthropic_base_url = "https://messages.example/v1"
        openai_base_url = "https://responses.example/v1"
        if anthropic_credential_owns_overlap:
            openai_base_url = (
                f"http://{overlapping_key}.unsafe-cross.example/v1"
            )
        else:
            anthropic_base_url = (
                f"https://messages.example/v1?credential={overlapping_key}-unsafe-cross"
            )
        payload = {
            "custom_providers": {
                "openai_compatible": {
                    "responses-api": self._entry(
                        base_url=openai_base_url, api_key=openai_key
                    )
                },
                "anthropic_compatible": {
                    "messages-api": self._anthropic_entry(
                        base_url=anthropic_base_url, api_key=anthropic_key
                    )
                },
            }
        }

        with pytest.raises(ConfigError) as error:
            GatewayConfig.load(self._write(tmp_path, payload))

        message = str(error.value)
        if overlapping_key in message or "unsafe-cross" in message:
            pytest.fail("cross-family provider details were exposed")
        assert message.endswith(
            "anthropic_compatible custom provider credential overlaps a public field"
        )

    @pytest.mark.parametrize("overlap_field", ["name", "base_url"])
    def test_openai_compatible_public_field_overlap_parsing_is_unchanged(
        self, tmp_path: Path, overlap_field: str
    ) -> None:
        api_key = "legacy-overlap-key"
        name = "responses-api"
        base_url = "https://responses.example/api/v1"
        if overlap_field == "name":
            name = f"responses-{api_key}"
        else:
            base_url = f"https://responses.example/{api_key}/v1"
        payload = self._payload(
            name=name, entry=self._entry(base_url=base_url, api_key=api_key)
        )

        config = GatewayConfig.load(self._write(tmp_path, payload))

        if name not in config.custom_providers:
            pytest.fail("legacy OpenAI-compatible configuration was rejected")

    @pytest.mark.parametrize(
        ("base_url", "found"),
        [
            (
                "https://messages.example/api/v1?tenant=sensitive-query",
                "query",
            ),
            (
                "https://messages.example/api/v1#sensitive-fragment",
                "fragment",
            ),
            (
                "https://messages.example/api/v1?tenant=one#deployment",
                "query, fragment",
            ),
        ],
    )
    def test_anthropic_compatible_rejects_base_url_suffix_semantics(
        self, tmp_path: Path, base_url: str, found: str
    ) -> None:
        settings_file = self._write(
            tmp_path,
            self._anthropic_payload(
                entry=self._anthropic_entry(base_url=base_url)
            ),
        )

        with pytest.raises(
            ConfigError,
            match=(
                "anthropic_compatible base_url must be a versioned API prefix "
                "without a query or fragment"
            ),
        ) as error:
            GatewayConfig.load(settings_file)

        message = str(error.value)
        assert f"found {found}" in message
        assert "sensitive-query" not in message
        assert "sensitive-fragment" not in message

    def test_anthropic_compatible_trailing_slashes_are_stripped(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path,
            self._anthropic_payload(
                entry=self._anthropic_entry(
                    base_url="https://messages.example/api/v1///"
                )
            ),
        )

        provider = GatewayConfig.load(settings_file).custom_providers[
            "messages-api"
        ]

        assert provider.base_url == "https://messages.example/api/v1"

    def test_openai_compatible_base_url_suffix_behavior_is_unchanged(
        self, tmp_path: Path
    ) -> None:
        base_url = "https://model.example/api/v1?tenant=one#deployment"
        settings_file = self._write(
            tmp_path,
            self._payload(entry=self._entry(base_url=base_url)),
        )

        provider = GatewayConfig.load(settings_file).custom_providers["wrtn"]

        assert provider.base_url == base_url

    def test_unknown_entry_key_fails_at_boot(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            self._payload(entry=self._entry(timeout_seconds=30)),
        )

        with pytest.raises(ConfigError, match="unknown keys: timeout_seconds"):
            GatewayConfig.load(settings_file)

    @pytest.mark.parametrize("family", ["openai_compatible", "anthropic_compatible"])
    @pytest.mark.parametrize("source", ["file", "env"])
    def test_api_key_can_be_omitted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, source: str
    ) -> None:
        entry = (
            self._entry()
            if family == "openai_compatible"
            else self._anthropic_entry()
        )
        del entry["api_key"]
        providers = {family: {"custom": entry}}
        if source == "env":
            monkeypatch.setenv("CLAUDEX_CUSTOM_PROVIDERS", json.dumps(providers))
            config = GatewayConfig.from_env()
        else:
            config = GatewayConfig.load(
                self._write(tmp_path, {"custom_providers": providers})
            )

        assert config.custom_providers["custom"].api_key == ""

    @pytest.mark.parametrize("family", ["openai_compatible", "anthropic_compatible"])
    @pytest.mark.parametrize("api_key", [None, "", "   ", 123, False])
    def test_explicit_invalid_api_key_fails_at_boot(
        self, tmp_path: Path, family: str, api_key: object
    ) -> None:
        entry = (
            self._entry()
            if family == "openai_compatible"
            else self._anthropic_entry()
        )
        entry["api_key"] = api_key
        with pytest.raises(ConfigError, match="api_key must be a non-empty string"):
            GatewayConfig.load(
                self._write(tmp_path, {"custom_providers": {family: {"custom": entry}}})
            )

    def test_openai_compatible_still_requires_responses_wire_api(
        self, tmp_path: Path
    ) -> None:
        missing_wire_api = self._entry()
        del missing_wire_api["wire_api"]

        with pytest.raises(ConfigError, match="missing required keys: wire_api"):
            GatewayConfig.load(
                self._write(tmp_path, self._payload(entry=missing_wire_api))
            )

        with pytest.raises(
            ConfigError, match="wire_api must be exactly 'responses'"
        ):
            GatewayConfig.load(
                self._write(
                    tmp_path,
                    self._payload(entry=self._entry(wire_api="messages")),
                )
            )

    def test_chat_wire_api_fails_with_specific_message(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            self._payload(entry=self._entry(wire_api="chat")),
        )

        with pytest.raises(ConfigError) as error:
            GatewayConfig.load(settings_file)

        message = str(error.value)
        assert "chat completions upstreams are not supported" in message
        assert "only 'responses' is valid" in message

    def test_non_https_non_loopback_base_url_fails_at_boot(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path,
            self._payload(
                entry=self._entry(base_url="http://model.example/api/v1")
            ),
        )

        with pytest.raises(
            ConfigError, match="https is required except for http loopback"
        ):
            GatewayConfig.load(settings_file)

    def test_http_loopback_base_url_is_allowed(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            self._payload(
                entry=self._entry(base_url="http://127.0.0.1:8080/api/v1")
            ),
        )

        provider = GatewayConfig.load(settings_file).custom_providers["wrtn"]

        assert provider.base_url == "http://127.0.0.1:8080/api/v1"

    def test_trailing_slashes_are_stripped(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            self._payload(
                entry=self._entry(base_url="https://model.example/api/v1///")
            ),
        )

        provider = GatewayConfig.load(settings_file).custom_providers["wrtn"]

        assert provider.base_url == "https://model.example/api/v1"

    def test_empty_api_key_fails_at_boot(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            self._payload(entry=self._entry(api_key="")),
        )

        with pytest.raises(ConfigError, match="api_key must be a non-empty string"):
            GatewayConfig.load(settings_file)

    def test_reserved_provider_name_fails_at_boot(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, self._payload(name="codex"))

        with pytest.raises(
            ConfigError, match="custom provider name 'codex' is reserved"
        ):
            GatewayConfig.load(settings_file)

    def test_invalid_provider_name_fails_at_boot(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, self._payload(name="Wrtn"))

        with pytest.raises(
            ConfigError, match="custom provider name 'Wrtn' is invalid"
        ):
            GatewayConfig.load(settings_file)

    def test_model_map_unknown_prefix_fails_at_boot(self, tmp_path: Path) -> None:
        payload = self._payload()
        payload["model_map"] = {"haiku": "missing:gpt-5.5"}
        settings_file = self._write(tmp_path, payload)

        with pytest.raises(ConfigError, match="unknown provider prefix 'missing'"):
            GatewayConfig.load(settings_file)

    def test_model_map_custom_prefix_succeeds(self, tmp_path: Path) -> None:
        payload = self._payload()
        payload["model_map"] = {"haiku": "wrtn:gpt-5.5"}
        config = GatewayConfig.load(self._write(tmp_path, payload))

        assert config.mapped_route("claude-haiku-4-5") == RouteTarget(
            "wrtn", "gpt-5.5"
        )
        assert config.maps_to_provider("wrtn")


class TestMappedRoute:
    def test_bare_value_is_rejected(self) -> None:
        # A programmatically built config bypasses load-time validation, so
        # the bare target surfaces as a parse error at route time instead.
        config = GatewayConfig(model_map={"claude-fable-5": "gpt-5.6-sol"})
        with pytest.raises(ConfigError, match="no provider prefix"):
            config.mapped_route("claude-fable-5")

    def test_codex_prefix_is_accepted(self) -> None:
        config = GatewayConfig(model_map={"haiku": "codex:gpt-5.6-luna"})
        assert config.mapped_route("claude-haiku-4-5") == RouteTarget("codex", "gpt-5.6-luna")

    def test_kimi_prefix_routes_to_kimi(self) -> None:
        config = GatewayConfig(model_map={"opus": "kimi:k2.5"})
        assert config.mapped_route("claude-opus-5") == RouteTarget("kimi", "k2.5")

    def test_grok_prefix_routes_to_grok(self) -> None:
        config = GatewayConfig(model_map={"opus": "grok:grok-4.5"})
        assert config.mapped_route("claude-opus-5") == RouteTarget("grok", "grok-4.5")
        assert config.maps_to_provider("grok")

    def test_substring_match(self) -> None:
        config = GatewayConfig(model_map={"haiku": "codex:gpt-5.6-luna"})
        assert config.mapped_route("claude-haiku-4-5-20251001") == RouteTarget(
            "codex", "gpt-5.6-luna"
        )

    def test_longest_substring_key_wins_over_map_order(self) -> None:
        config = GatewayConfig(
            model_map={"claude": "codex:gpt-5.5", "claude-haiku": "kimi:k2.5"}
        )
        assert config.mapped_route("claude-haiku-4-5") == RouteTarget("kimi", "k2.5")
        assert config.mapped_route("claude-fable-5") == RouteTarget("codex", "gpt-5.5")

    def test_exact_match_beats_substring_keys(self) -> None:
        config = GatewayConfig(
            model_map={"fable": "codex:gpt-5.6-sol", "claude-fable-5": "codex:gpt-5.5"}
        )
        assert config.mapped_route("claude-fable-5") == RouteTarget("codex", "gpt-5.5")

    def test_unmapped_model_returns_none(self) -> None:
        config = GatewayConfig(model_map={"haiku": "codex:gpt-5.6-luna"})
        assert config.mapped_route("claude-sonnet-4-6") is None

    def test_missing_model_returns_none(self) -> None:
        config = GatewayConfig(model_map={"haiku": "codex:gpt-5.6-luna"})
        assert config.mapped_route(None) is None
        assert config.mapped_route("") is None

    def test_maps_to_provider(self) -> None:
        config = GatewayConfig(model_map={"opus": "kimi:k2.5", "haiku": "codex:gpt-5.6-luna"})
        assert config.maps_to_provider("kimi")
        assert config.maps_to_provider("codex")
        assert not GatewayConfig(model_map={"haiku": "codex:gpt-5.6-luna"}).maps_to_provider("kimi")


class TestRouteTargetValidation:
    def test_bare_value_fails_at_load(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLAUDEX_MODEL_MAP", '{"haiku": "gpt-5.6-luna"}')
        with pytest.raises(ConfigError, match="no provider prefix"):
            GatewayConfig.from_env()

    def test_unknown_prefix_fails_at_load(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLAUDEX_MODEL_MAP", '{"opus": "kim:k2.5"}')
        with pytest.raises(ConfigError, match="unknown provider prefix 'kim'"):
            GatewayConfig.from_env()

    def test_empty_model_after_prefix_fails_at_load(self, tmp_path: Path) -> None:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(
            json.dumps({"model_map": {"opus": "kimi:"}}), encoding="utf-8"
        )
        with pytest.raises(ConfigError, match="names no model after the provider prefix"):
            GatewayConfig.load(settings_file)

    def test_cli_credential_locations(self) -> None:
        config = GatewayConfig()
        assert config.kimi_code_home == Path.home() / ".kimi-code"
        assert config.grok_home == Path.home() / ".grok"

    def test_kimi_code_home_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("KIMI_CODE_HOME", "~/kimi-code-alt")
        assert GatewayConfig.from_env().kimi_code_home == Path.home() / "kimi-code-alt"


class TestParseCompactionModel:
    def test_returns_canonical_model_id(self) -> None:
        assert parse_compaction_model("claude:claude-opus-5") == "claude-opus-5"

    @pytest.mark.parametrize(
        "value",
        ["sonnet-5", "codex:x", "claude:", "claude: ", "anthropic:claude-sonnet-5"],
    )
    def test_invalid_values_are_rejected(self, value: str) -> None:
        with pytest.raises(ConfigError):
            parse_compaction_model(value)

    def test_claude_prefix_is_still_rejected_as_a_route_target(self) -> None:
        # Locked contract: "claude" must never become a valid model_map route
        # provider, so parse_route_target keeps rejecting it.
        with pytest.raises(ConfigError, match="unknown provider prefix 'claude'"):
            parse_route_target("claude:claude-opus-5", BUILTIN_ROUTE_PROVIDERS)


class TestCompactionModelSetting:
    @staticmethod
    def _write(tmp_path: Path, payload: object) -> Path:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps(payload), encoding="utf-8")
        return settings_file

    def test_valid_value_populates_the_raw_field(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path, {"compaction.model": "claude:claude-opus-5"}
        )
        config = GatewayConfig.load(settings_file)
        # The field holds the raw "claude:<id>" value, not the canonical id
        # returned by parse_compaction_model.
        assert config.compaction_model == "claude:claude-opus-5"

    def test_absent_key_disables_the_feature(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {})
        assert GatewayConfig.load(settings_file).compaction_model is None

    def test_env_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"compaction.model": "claude:claude-opus-5"}
        )
        monkeypatch.setenv("CLAUDEX_COMPACTION_MODEL", "claude:claude-sonnet-6")
        config = GatewayConfig.load(settings_file)
        assert config.compaction_model == "claude:claude-sonnet-6"

    def test_empty_env_forces_disabled_even_with_file_value(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"compaction.model": "claude:claude-opus-5"}
        )
        monkeypatch.setenv("CLAUDEX_COMPACTION_MODEL", "")
        assert GatewayConfig.load(settings_file).compaction_model is None

    @pytest.mark.parametrize("value", [None, True, 1, [], {}])
    def test_non_string_file_value_fails_to_load(
        self, tmp_path: Path, value: object
    ) -> None:
        settings_file = self._write(tmp_path, {"compaction.model": value})
        with pytest.raises(ConfigError, match='compaction.model" must be a string'):
            GatewayConfig.load(settings_file)

    @pytest.mark.parametrize(
        "value",
        ["sonnet-5", "codex:", "claude:", "claude: ", "anthropic:claude-sonnet-5"],
    )
    def test_invalid_string_value_fails_to_load(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("CLAUDEX_COMPACTION_MODEL", value)
        with pytest.raises(ConfigError, match="CLAUDEX_COMPACTION_MODEL"):
            GatewayConfig.from_env()


_ACCOUNT_ID = "8f9c2a4e-1234-4a5b-9c6d-0e1f2a3b4c5d"


class TestParseClaudeAccountId:
    def test_canonical_uuid_is_returned_unchanged(self) -> None:
        assert parse_claude_account_id(_ACCOUNT_ID) == _ACCOUNT_ID

    @pytest.mark.parametrize(
        "value",
        [
            "not-a-uuid",
            _ACCOUNT_ID.upper(),  # canonical form only, no case variants
            "{" + _ACCOUNT_ID + "}",
            _ACCOUNT_ID.replace("-", ""),
            "user@example.com",  # email resolution belongs to the CLI
        ],
    )
    def test_non_canonical_values_are_rejected(self, value: str) -> None:
        with pytest.raises(ConfigError, match="canonical account UUID"):
            parse_claude_account_id(value)


class TestClaudeAccountIdSetting:
    @staticmethod
    def _write(tmp_path: Path, payload: object) -> Path:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps(payload), encoding="utf-8")
        return settings_file

    def test_valid_value_populates_the_field(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"claude_account.id": _ACCOUNT_ID})
        assert GatewayConfig.load(settings_file).claude_account_id == _ACCOUNT_ID

    def test_absent_key_disables_the_feature(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {})
        assert GatewayConfig.load(settings_file).claude_account_id is None

    def test_env_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        other_id = "0a1b2c3d-4e5f-4678-9abc-def012345678"
        settings_file = self._write(tmp_path, {"claude_account.id": _ACCOUNT_ID})
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ID", other_id)
        assert GatewayConfig.load(settings_file).claude_account_id == other_id

    def test_empty_env_forces_disabled_even_with_file_value(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(tmp_path, {"claude_account.id": _ACCOUNT_ID})
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ID", "")
        assert GatewayConfig.load(settings_file).claude_account_id is None

    @pytest.mark.parametrize("value", [None, True, 1, [], {}])
    def test_non_string_file_value_fails_to_load(
        self, tmp_path: Path, value: object
    ) -> None:
        settings_file = self._write(tmp_path, {"claude_account.id": value})
        with pytest.raises(ConfigError, match='claude_account.id" must be a string'):
            GatewayConfig.load(settings_file)

    def test_invalid_string_value_fails_to_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ID", "not-a-uuid")
        with pytest.raises(ConfigError, match="CLAUDEX_CLAUDE_ACCOUNT_ID"):
            GatewayConfig.from_env()


class TestClaudeAccountRoutingSetting:
    @staticmethod
    def _write(tmp_path: Path, payload: object) -> Path:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps(payload), encoding="utf-8")
        return settings_file

    def test_absent_key_defaults_to_disabled(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {})
        config = GatewayConfig.load(settings_file)
        assert config.claude_account_routing_mode == "disabled"
        assert config.claude_account_include_local_login is True

    def test_file_document_sets_the_mode(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path, {"claude_account.routing": {"mode": "fallback"}}
        )
        assert (
            GatewayConfig.load(settings_file).claude_account_routing_mode == "fallback"
        )

    def test_env_json_string_overrides_settings_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"claude_account.routing": {"mode": "disabled"}}
        )
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ROUTING", '{"mode": "fallback"}')
        assert (
            GatewayConfig.load(settings_file).claude_account_routing_mode == "fallback"
        )

    def test_empty_env_forces_disabled_even_with_file_value(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"claude_account.routing": {"mode": "fallback"}}
        )
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ROUTING", "")
        assert (
            GatewayConfig.load(settings_file).claude_account_routing_mode == "disabled"
        )

    def test_balanced_mode_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ROUTING", '{"mode": "balanced"}')
        assert GatewayConfig.from_env().claude_account_routing_mode == "balanced"

    def test_explicit_false_excludes_local_login(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            {
                "claude_account.routing": {
                    "mode": "balanced",
                    "include_local_login": False,
                }
            },
        )
        config = GatewayConfig.load(settings_file)
        assert config.claude_account_routing_mode == "balanced"
        assert config.claude_account_include_local_login is False

    def test_balanced_mode_still_rejects_unknown_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A future-shaped document must name the real (unknown-key) reason,
        # not a stale "not implemented" one.
        monkeypatch.setenv(
            "CLAUDEX_CLAUDE_ACCOUNT_ROUTING",
            '{"mode": "balanced", "balanced": {"window": "session"}}',
        )
        with pytest.raises(ConfigError, match="unknown keys: balanced"):
            GatewayConfig.from_env()

    def test_unknown_mode_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ROUTING", '{"mode": "round-robin"}')
        with pytest.raises(
            ConfigError, match="must be one of disabled, fallback, balanced"
        ):
            GatewayConfig.from_env()

    def test_unknown_document_keys_are_rejected(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            {"claude_account.routing": {"mode": "fallback", "weights": [1, 2]}},
        )
        with pytest.raises(ConfigError, match="unknown keys: weights"):
            GatewayConfig.load(settings_file)

    def test_non_boolean_include_local_login_is_rejected(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            {
                "claude_account.routing": {
                    "mode": "balanced",
                    "include_local_login": "yes",
                }
            },
        )
        with pytest.raises(ConfigError, match="must be a JSON boolean"):
            GatewayConfig.load(settings_file)

    def test_missing_mode_key_is_rejected(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"claude_account.routing": {}})
        with pytest.raises(
            ConfigError, match="must be one of disabled, fallback, balanced"
        ):
            GatewayConfig.load(settings_file)

    @pytest.mark.parametrize("value", [None, True, 1, [], "fallback"])
    def test_non_object_file_value_fails_to_load(
        self, tmp_path: Path, value: object
    ) -> None:
        settings_file = self._write(tmp_path, {"claude_account.routing": value})
        with pytest.raises(ConfigError, match="claude_account.routing"):
            GatewayConfig.load(settings_file)

    def test_invalid_env_json_fails_to_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLAUDEX_CLAUDE_ACCOUNT_ROUTING", "fallback")
        with pytest.raises(ConfigError, match="CLAUDEX_CLAUDE_ACCOUNT_ROUTING"):
            GatewayConfig.from_env()

    def test_parse_returns_disabled_for_explicit_disabled_document(self) -> None:
        policy = parse_claude_account_routing({"mode": "disabled"})
        assert policy.mode == "disabled"

    def test_parse_returns_balanced_policy_with_local_login_default(self) -> None:
        policy = parse_claude_account_routing({"mode": "balanced"})
        assert policy.mode == "balanced"
        assert policy.include_local_login is True

    def test_parse_returns_balanced_policy_without_local_login(self) -> None:
        policy = parse_claude_account_routing(
            {"mode": "balanced", "include_local_login": False}
        )
        assert policy.mode == "balanced"
        assert policy.include_local_login is False

    @staticmethod
    def _write(tmp_path: Path, payload: object) -> Path:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps(payload), encoding="utf-8")
        return settings_file

    def test_deleting_an_existing_key_removes_it(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path, {"compaction.model": "claude:claude-opus-5"}
        )
        update_settings_file(settings_file, {}, deletions=("compaction.model",))
        written = json.loads(settings_file.read_text(encoding="utf-8"))
        assert "compaction.model" not in written

    def test_deleting_the_last_key_leaves_a_valid_empty_object(
        self, tmp_path: Path
    ) -> None:
        settings_file = self._write(
            tmp_path, {"compaction.model": "claude:claude-opus-5"}
        )
        update_settings_file(settings_file, {}, deletions=("compaction.model",))
        assert json.loads(settings_file.read_text(encoding="utf-8")) == {}

    def test_deleting_an_absent_key_is_a_no_op(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"port": 9090})
        update_settings_file(settings_file, {}, deletions=("compaction.model",))
        assert json.loads(settings_file.read_text(encoding="utf-8")) == {"port": 9090}

    def test_unknown_deletion_key_raises(self, tmp_path: Path) -> None:
        settings_file = self._write(tmp_path, {"port": 9090})
        with pytest.raises(ConfigError, match="unknown settings keys"):
            update_settings_file(settings_file, {}, deletions=("not_a_key",))

    def test_combined_updates_and_deletions_apply_both(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path, {"compaction.model": "claude:claude-opus-5"}
        )
        update_settings_file(
            settings_file,
            {"port": 9317},
            deletions=("compaction.model",),
        )
        written = json.loads(settings_file.read_text(encoding="utf-8"))
        assert written == {"port": 9317}

    def test_unrelated_keys_survive_a_deletion(self, tmp_path: Path) -> None:
        settings_file = self._write(
            tmp_path,
            {"compaction.model": "claude:claude-opus-5", "port": 9090},
        )
        update_settings_file(settings_file, {}, deletions=("compaction.model",))
        written = json.loads(settings_file.read_text(encoding="utf-8"))
        assert written == {"port": 9090}


@pytest.mark.parametrize(("value", "expected"), [(None, 2), ("", 2), ("4", 4)])
def test_gptpro_concurrency_from_env(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: int
) -> None:
    if value is None:
        monkeypatch.delenv("GPTPRO_MAX_CONCURRENT_ASKS", raising=False)
    else:
        monkeypatch.setenv("GPTPRO_MAX_CONCURRENT_ASKS", value)
    assert GatewayConfig.from_env().gptpro_max_concurrent_asks == expected


@pytest.mark.parametrize("value", ["0", "11", "invalid", "1.5"])
def test_invalid_gptpro_concurrency_from_env(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("GPTPRO_MAX_CONCURRENT_ASKS", value)
    message = "must be between 1 and 10" if value in ("0", "11") else "must be an integer"
    with pytest.raises(ConfigError, match=message):
        GatewayConfig.from_env()


@pytest.mark.parametrize("source", ["file", "env"])
@pytest.mark.parametrize("effort_map", [{}, {"minimal": "low", "medium": "high"}, {"none": "low", "max": "none"}])
def test_custom_reasoning_effort_map_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
    effort_map: dict[str, str],
) -> None:
    providers = {"openai_compatible": {"local": {
        "wire_api": "responses", "base_url": "http://127.0.0.1:8000/v1",
        "reasoning_effort_map": effort_map,
    }}}
    settings_file = tmp_path / "settings.json"
    if source == "env":
        monkeypatch.setenv("CLAUDEX_CUSTOM_PROVIDERS", json.dumps(providers))
        settings_file.write_text("{}")
    else:
        monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
        settings_file.write_text(json.dumps({"custom_providers": providers}))
    config = GatewayConfig.load(settings_file)
    assert config.custom_providers["local"].reasoning_effort_map == effort_map


@pytest.mark.parametrize("effort_map", [
    None, [], "medium=low", 1, True,
    {"unknown": "low"}, {"medium": "unknown"}, {"medium": 75},
    {"medium": None}, {"medium": []}, {"Medium": "low"}, {"medium": " low "},
])
def test_custom_reasoning_effort_map_rejects_invalid_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effort_map: object,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"custom_providers": {"openai_compatible": {
        "local": {"wire_api": "responses", "base_url": "http://127.0.0.1:8000/v1",
                  "reasoning_effort_map": effort_map},
    }}}))
    with pytest.raises(ConfigError, match="reasoning_effort_map"):
        GatewayConfig.load(settings_file)


def test_anthropic_custom_provider_rejects_reasoning_effort_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"custom_providers": {"anthropic_compatible": {
        "local": {"base_url": "http://127.0.0.1:8000/v1",
                  "reasoning_effort_map": {"medium": "low"}},
    }}}))
    with pytest.raises(ConfigError, match="unknown keys: reasoning_effort_map"):
        GatewayConfig.load(settings_file)


def _custom_providers_fixture() -> dict[str, object]:
    return {
        "openai_compatible": {
            "custom": {
                "wire_api": "responses",
                "base_url": "http://127.0.0.1:8000/v1",
            },
        },
        "anthropic_compatible": {
            "anthro": {
                "base_url": "http://127.0.0.1:8001/v1",
            },
        },
    }


def test_model_reasoning_maps_default_to_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text("{}")

    config = GatewayConfig.load(settings_file)

    assert config.model_reasoning_effort_map == {}
    assert config.model_reasoning_summary_map == {}


@pytest.mark.parametrize("source", ["file", "env"])
def test_model_reasoning_maps_load_valid_targets_and_open_ended_model_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    effort_map = {
        "custom:vendor/model-a": {"medium": "low", "xhigh": "high"},
        " custom : org/future-model:v2 ": {"none": "low", "max": "none"},
        "custom:empty-override": {},
    }
    summary_map = {
        "custom:vendor/model-a": False,
        " custom : org/future-model:v2 ": True,
    }
    settings_file = tmp_path / "settings.json"
    if source == "env":
        settings_file.write_text(
            json.dumps({"custom_providers": _custom_providers_fixture()})
        )
        monkeypatch.setenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", json.dumps(effort_map))
        monkeypatch.setenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", json.dumps(summary_map))
    else:
        settings_file.write_text(
            json.dumps(
                {
                    "custom_providers": _custom_providers_fixture(),
                    "model_reasoning_effort_map": effort_map,
                    "model_reasoning_summary_map": summary_map,
                }
            )
        )

    config = GatewayConfig.load(settings_file)

    assert config.model_reasoning_effort_map == {
        "custom:vendor/model-a": {"medium": "low", "xhigh": "high"},
        "custom:org/future-model:v2": {"none": "low", "max": "none"},
        "custom:empty-override": {},
    }
    assert config.model_reasoning_summary_map == {
        "custom:vendor/model-a": False,
        "custom:org/future-model:v2": True,
    }


def test_model_reasoning_maps_env_overrides_and_empty_env_clears_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                "model_reasoning_effort_map": {"custom:model-a": {"medium": "low"}},
                "model_reasoning_summary_map": {"custom:model-a": False},
            }
        )
    )
    monkeypatch.setenv(
        "CLAUDEX_MODEL_REASONING_EFFORT_MAP",
        json.dumps({"custom:model-b": {"xhigh": "high"}}),
    )
    monkeypatch.setenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", "")

    config = GatewayConfig.load(settings_file)

    assert config.model_reasoning_effort_map == {"custom:model-b": {"xhigh": "high"}}
    assert config.model_reasoning_summary_map == {}

    monkeypatch.setenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", "")
    monkeypatch.setenv(
        "CLAUDEX_MODEL_REASONING_SUMMARY_MAP",
        json.dumps({"custom:model-b": True}),
    )

    config = GatewayConfig.load(settings_file)

    assert config.model_reasoning_effort_map == {}
    assert config.model_reasoning_summary_map == {"custom:model-b": True}


@pytest.mark.parametrize(
    "setting_key,valid_value",
    [
        ("model_reasoning_effort_map", {"medium": "low"}),
        ("model_reasoning_summary_map", False),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "model-a",
        "custom:",
        "custom:   ",
        "unknown:model-a",
        "codex:gpt-5.6-sol",
        "kimi:k2.5",
        "grok:grok-4",
        "claude:claude-sonnet-4-6",
        "anthropic:claude-sonnet-4-6",
        "anthro:model-a",
    ],
)
def test_model_reasoning_maps_reject_non_applicable_or_malformed_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_key: str,
    valid_value: object,
    target: str,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                setting_key: {target: valid_value},
            }
        )
    )

    with pytest.raises(ConfigError, match=setting_key):
        GatewayConfig.load(settings_file)


@pytest.mark.parametrize(
    "setting_key,entry_value",
    [
        ("model_reasoning_effort_map", {"medium": "low"}),
        ("model_reasoning_summary_map", False),
    ],
)
def test_model_reasoning_maps_reject_duplicate_canonical_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_key: str,
    entry_value: object,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                setting_key: {
                    "custom:model-a": entry_value,
                    " custom : model-a ": entry_value,
                },
            }
        )
    )

    with pytest.raises(ConfigError, match="duplicate"):
        GatewayConfig.load(settings_file)


@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        [],
        "{}",
        "",
        1,
        True,
        {"custom:model-a": None},
        {"custom:model-a": []},
        {"custom:model-a": "low"},
        {"custom:model-a": 1},
        {"custom:model-a": True},
        {"custom:model-a": {"unknown": "low"}},
        {"custom:model-a": {"medium": "unknown"}},
        {"custom:model-a": {"medium": 75}},
        {"custom:model-a": {"medium": None}},
        {"custom:model-a": {"Medium": "low"}},
        {"custom:model-a": {"medium": " low "}},
    ],
)
def test_model_reasoning_effort_map_rejects_invalid_types_and_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_value: object,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                "model_reasoning_effort_map": bad_value,
            }
        )
    )

    with pytest.raises(ConfigError, match="model_reasoning_effort_map"):
        GatewayConfig.load(settings_file)


@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        [],
        "{}",
        "",
        1,
        True,
        {"custom:model-a": None},
        {"custom:model-a": 0},
        {"custom:model-a": 1},
        {"custom:model-a": "true"},
        {"custom:model-a": "false"},
        {"custom:model-a": []},
        {"custom:model-a": {}},
    ],
)
def test_model_reasoning_summary_map_rejects_invalid_types_and_non_strict_booleans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_value: object,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                "model_reasoning_summary_map": bad_value,
            }
        )
    )

    with pytest.raises(ConfigError, match="model_reasoning_summary_map"):
        GatewayConfig.load(settings_file)


@pytest.mark.parametrize(
    "env_name",
    ["CLAUDEX_MODEL_REASONING_EFFORT_MAP", "CLAUDEX_MODEL_REASONING_SUMMARY_MAP"],
)
@pytest.mark.parametrize("raw", ["{not json", "[]", '"str"', "123", "null"])
def test_model_reasoning_maps_reject_malformed_or_non_object_env_json(
    monkeypatch: pytest.MonkeyPatch, env_name: str, raw: str,
) -> None:
    monkeypatch.setenv(env_name, raw)

    with pytest.raises(ConfigError, match=env_name):
        GatewayConfig.from_env()


@pytest.mark.parametrize("source", ["file", "env"])
def test_model_reasoning_maps_load_ordered_regex_and_exact_selectors_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    effort_map = {
        "^custom:vendor/model-[ab]$": {"medium": "low"},
        "custom:vendor/model.a": {"xhigh": "high"},
        r"^custom:vendor/model\.v[0-9]+$": {},
        "^custom:.*": {"max": "high"},
    }
    summary_map = {
        "^custom:vendor/model-[ab]$": False,
        "custom:vendor/model.a": True,
        "^custom:.*": False,
    }
    settings_file = tmp_path / "settings.json"
    if source == "env":
        settings_file.write_text(
            json.dumps({"custom_providers": _custom_providers_fixture()})
        )
        monkeypatch.setenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", json.dumps(effort_map))
        monkeypatch.setenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", json.dumps(summary_map))
    else:
        settings_file.write_text(
            json.dumps(
                {
                    "custom_providers": _custom_providers_fixture(),
                    "model_reasoning_effort_map": effort_map,
                    "model_reasoning_summary_map": summary_map,
                }
            )
        )

    config = GatewayConfig.load(settings_file)

    assert list(config.model_reasoning_effort_map.items()) == list(effort_map.items())
    assert list(config.model_reasoning_summary_map.items()) == list(summary_map.items())


@pytest.mark.parametrize(
    "setting_key,valid_value",
    [
        ("model_reasoning_effort_map", {"medium": "low"}),
        ("model_reasoning_summary_map", False),
    ],
)
@pytest.mark.parametrize(
    "pattern",
    [
        "^custom:[unclosed",
        "^custom:(unclosed",
        "^custom:vendor/*invalid(",
    ],
)
def test_model_reasoning_maps_reject_invalid_regex_syntax_at_boot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_key: str,
    valid_value: object,
    pattern: str,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                setting_key: {pattern: valid_value},
            }
        )
    )

    with pytest.raises(ConfigError, match="regex"):
        GatewayConfig.load(settings_file)


@pytest.mark.parametrize(
    "setting_key,valid_value",
    [
        ("model_reasoning_effort_map", {"medium": "low"}),
        ("model_reasoning_summary_map", False),
    ],
)
@pytest.mark.parametrize(
    "pattern",
    [
        "^",
        "^custom",
        "^custom:",
        "^custom:   ",
        "^:model-a",
        "^ custom:model-a",
        "^.*:model-a",
        "^(custom|other):model-a",
        "^custom?:model-a",
        "^unknown:model-a",
        "^codex:gpt-5.*",
        "^anthro:model-.*",
    ],
)
def test_model_reasoning_maps_reject_invalid_regex_provider_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting_key: str,
    valid_value: object,
    pattern: str,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        json.dumps(
            {
                "custom_providers": _custom_providers_fixture(),
                setting_key: {pattern: valid_value},
            }
        )
    )

    with pytest.raises(ConfigError, match=setting_key):
        GatewayConfig.load(settings_file)


def test_model_reasoning_maps_preserve_declaration_order_through_settings_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CLAUDEX_CUSTOM_PROVIDERS", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_EFFORT_MAP", raising=False)
    monkeypatch.delenv("CLAUDEX_MODEL_REASONING_SUMMARY_MAP", raising=False)
    settings_file = tmp_path / "settings.json"
    ordered_effort = {
        "^custom:z-family/.*": {"xhigh": "high"},
        "custom:z-family/model-a": {"medium": "low"},
        "^custom:a-family/.*": {},
        "custom:a-family/model-1": {"max": "medium"},
    }
    ordered_summary = {
        "^custom:z-family/.*": False,
        "custom:z-family/model-a": True,
        "^custom:a-family/.*": False,
    }

    update_settings_file(
        settings_file,
        {
            "custom_providers": _custom_providers_fixture(),
            "model_reasoning_effort_map": ordered_effort,
            "model_reasoning_summary_map": ordered_summary,
        },
    )
    # A subsequent unrelated settings update must also preserve rule key order.
    update_settings_file(settings_file, {"port": 9090})

    persisted = json.loads(settings_file.read_text(encoding="utf-8"))
    assert list(persisted["model_reasoning_effort_map"]) == list(ordered_effort)
    assert list(persisted["model_reasoning_summary_map"]) == list(ordered_summary)

    config = GatewayConfig.load(settings_file)
    assert list(config.model_reasoning_effort_map) == list(ordered_effort)
    assert list(config.model_reasoning_summary_map) == list(ordered_summary)
