#!/usr/bin/env python3
"""Helper for headless Google Colab CLI OAuth2 -> ADC credential setup.

Two subcommands:
  - init: generates the Google OAuth consent URL and stores PKCE state/verifier
          with 0600 permissions so a subsequent `exchange` can complete PKCE.
  - exchange: reads COLAB_AUTH_CODE from environment variables (never printed),
              exchanges it for OAuth tokens, and writes ADC-compatible
              authorized_user JSON to ~/.config/colab-cli/adc_credentials.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import resources
from pathlib import Path
from typing import Any

from google_auth_oauthlib.flow import InstalledAppFlow

from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI

CONFIG_DIR = Path.home() / ".config" / "colab-cli"
PENDING_PATH = CONFIG_DIR / "oauth_pending.json"
ADC_CREDS_PATH = CONFIG_DIR / "adc_credentials.json"


def _load_client_config(custom_path: str | None = None) -> dict[str, Any]:
    if custom_path and Path(custom_path).is_file():
        return json.loads(Path(custom_path).read_text(encoding="utf-8"))
    default_path = Path.home() / ".colab-cli-oauth-config.json"
    if default_path.is_file():
        return json.loads(default_path.read_text(encoding="utf-8"))
    resource = resources.files("colab_cli").joinpath("oauth_config.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def _write_secret_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def cmd_init(args: argparse.Namespace) -> int:
    client_config = _load_client_config(args.client_oauth_config)
    flow = InstalledAppFlow.from_client_config(client_config, list(PUBLIC_SCOPES))
    flow.redirect_uri = REMOTE_REDIRECT_URI
    auth_url, state = flow.authorization_url(prompt="consent", token_usage="remote")

    pending = {
        "code_verifier": getattr(flow, "code_verifier", None),
        "state": state,
        "redirect_uri": REMOTE_REDIRECT_URI,
    }
    _write_secret_json(PENDING_PATH, pending)
    print(auth_url)
    return 0


def cmd_exchange(args: argparse.Namespace) -> int:
    code = os.environ.get("COLAB_AUTH_CODE", "").strip()
    if not code:
        print(
            "Error: COLAB_AUTH_CODE environment variable is missing or empty.",
            file=sys.stderr,
        )
        return 1

    if not PENDING_PATH.is_file():
        print(
            f"Error: pending OAuth state not found at {PENDING_PATH}. Run `init` first.",
            file=sys.stderr,
        )
        return 1

    pending = json.loads(PENDING_PATH.read_text(encoding="utf-8"))
    client_config = _load_client_config(args.client_oauth_config)
    flow = InstalledAppFlow.from_client_config(client_config, list(PUBLIC_SCOPES))
    flow.redirect_uri = pending.get("redirect_uri", REMOTE_REDIRECT_URI)
    if pending.get("code_verifier"):
        flow.code_verifier = pending["code_verifier"]

    flow.oauth2session.scope = None
    token = flow.fetch_token(code=code)
    flow.oauth2session.scope = token.get("scope")

    creds_data = json.loads(flow.credentials.to_json())
    # google.auth.default() requires `"type": "authorized_user"` in ADC JSON files.
    creds_data["type"] = "authorized_user"

    out_path = Path(args.output) if args.output else ADC_CREDS_PATH
    _write_secret_json(out_path, creds_data)

    try:
        PENDING_PATH.unlink()
    except FileNotFoundError:
        pass

    print(f"Saved ADC credentials to {out_path} (chmod 0600).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab OAuth2 -> ADC helper")
    parser.add_argument(
        "--client-oauth-config",
        default=None,
        help="Optional path to OAuth client JSON config",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Generate OAuth URL and persist PKCE state")
    p_init.set_defaults(func=cmd_init)

    p_ex = sub.add_parser("exchange", help="Exchange COLAB_AUTH_CODE for ADC JSON")
    p_ex.add_argument(
        "--output",
        default=str(ADC_CREDS_PATH),
        help="Output path for authorized_user JSON",
    )
    p_ex.set_defaults(func=cmd_exchange)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
