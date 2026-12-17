"""Entrypoint for `claudex-gateway` / `python -m claudex`."""

from __future__ import annotations

import sys

from claudex.cli import accounts, compact, daemon, gptpro


def main() -> None:
    arguments = sys.argv[1:]
    # stop must work even when the current configuration is broken.
    if arguments == ["stop"]:
        daemon._stop_background()
        return

    # Registry commands work without gateway settings. Only `account use`
    # loads them to resolve the active daemon and the serving account.
    if arguments and arguments[0] == "account":
        result = accounts._account_main(arguments[1:])
        if result != 0:
            raise SystemExit(result)
        return

    # `compact set` checks syntax before reading settings and provider
    # registration before contacting the daemon.
    if arguments and arguments[0] == "compact":
        result = compact._compact_main(arguments[1:])
        if result != 0:
            raise SystemExit(result)
        return

    # GPT Pro CLI commands run independently of gateway settings.
    if arguments and arguments[0] == "gptpro":
        result = gptpro._gptpro_main(arguments[1:])
        if result != 0:
            raise SystemExit(result)
        return

    config = daemon._load_config()
    if not arguments:
        daemon._start_background(config)
        return
    if arguments == ["--foreground"]:
        daemon._run_foreground(config)
        return

    print("usage: claudex-gateway [--foreground|stop]", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
