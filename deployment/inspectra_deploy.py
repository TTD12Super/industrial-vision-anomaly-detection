"""Fixed host entrypoint for the restricted Inspectra SSM document."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

ROOT = Path("/opt/inspectra/releases/task4-9-training-safe-shutdown")
ENV_FILE = Path("/etc/inspectra/compose.env")
ACCESS_FILE = Path("/etc/inspectra/access-readiness.curl")
APPROVED_PAIRS = Path("/etc/inspectra/approved-release-pairs.json")
HELPER_SHA256 = "4b2820cbfde36b426c634ee345891b8b89c2df514725d1da33653222ecf83d12"
# Qualification only. The installed host still requires HELPER_SHA256.
QUALIFICATION_HELPER_SHA256 = "4021b053a84dada029807724f3bd07adfb13e58e0c62a3e00267aa6604665c95"


def protected_file(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError("invalid protected configuration")


def verify_host_helper(path: Path) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != HELPER_SHA256:
        raise ValueError("installed safe-stop helper differs from accepted host hotfix")


def validate(args: list[str], access_file: Path = ACCESS_FILE, helper: Path | None = None,
             approved_pairs: Path = APPROVED_PAIRS) -> list[str]:
    if len(args) != 3 or not re.fullmatch(r"[a-f0-9]{40}", args[0]):
        raise ValueError("invalid source revision")
    if any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in args[1:]):
        raise ValueError("invalid image digest")
    protected_file(access_file)
    protected_file(approved_pairs)
    approved = json.loads(approved_pairs.read_text(encoding="utf-8"))
    if not isinstance(approved, dict) or approved.get(args[0]) != {"backend": args[1], "caddy": args[2]}:
        raise ValueError("release pair is not approved on this host")
    lines = [line.strip() for line in access_file.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    headers = []
    for line in lines:
        match = re.fullmatch(r'header\s*=\s*"(CF-Access-Client-(?:Id|Secret)):[ -~]+"', line)
        if not match:
            raise ValueError("readiness requires service credentials")
        headers.append(match.group(1))
    if sorted(headers) != ["CF-Access-Client-Id", "CF-Access-Client-Secret"]:
        raise ValueError("readiness requires both service credentials")
    if helper is not None:
        verify_host_helper(helper)
    return [
        "/bin/bash", "deployment/release.sh", "deploy",
        f"ghcr.io/ttd12super/inspectra-backend@sha256:{args[1]}",
        f"ghcr.io/ttd12super/inspectra-caddy@sha256:{args[2]}",
        str(ENV_FILE), "/mnt/inspectra", "1d6ae6a8-a402-4ce7-b90b-6d8c732fe976",
        "https://lamkhang.site", str(access_file),
    ]


def main() -> int:
    if os.geteuid() != 0:
        print("Inspectra deployment requires root.", file=sys.stderr)
        return 77
    try:
        args = sys.argv[1:]
        command = validate(args, helper=ROOT / "deployment/systemd/inspectra_safe_stop.py")
        env = os.environ.copy()
        env["INSPECTRA_EXPECTED_IMAGE_REVISION"] = args[0]
        env["INSPECTRA_REQUIRE_MACHINE_READINESS"] = "1"
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    except (OSError, UnicodeError, ValueError):
        print("Inspectra deployment configuration or parameters were rejected.", file=sys.stderr)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
