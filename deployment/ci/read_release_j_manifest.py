"""Read and verify public GHCR metadata for the exact Release J source tag."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


SHA = "ad14b06d37cc694fac3c875e47d3459665edc6b0"
SOURCE = "https://github.com/TTD12Super/industrial-vision-anomaly-detection"
MEDIA_TYPES = {"application/vnd.docker.distribution.manifest.v2+json", "application/vnd.oci.image.manifest.v1+json"}
LIMIT = 2 * 1024 * 1024


class ManifestAbsent(ValueError):
    pass


def read(url: str, headers: dict) -> tuple[bytes, str | None]:
    with urlopen(Request(url, headers=headers), timeout=10) as response:
        data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("registry metadata exceeded its size limit")
        return data, response.headers.get("Docker-Content-Digest")


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def inspect(component: str) -> tuple[str, str]:
    if component not in {"backend", "caddy"}:
        raise ValueError("unknown Release J image")
    repository = f"ttd12super/inspectra-{component}"
    root = f"https://ghcr.io/v2/{repository}"
    query = urlencode({"service": "ghcr.io", "scope": f"repository:{repository}:pull"})
    token, _ = read(f"https://ghcr.io/token?{query}", {})
    headers = {"Authorization": "Bearer " + json.loads(token)["token"], "Accept": ", ".join(sorted(MEDIA_TYPES))}
    try:
        raw, registry_digest = read(f"{root}/manifests/sha-{SHA}", headers)
    except HTTPError as exc:
        if exc.code == 404 and any(error.get("code") == "MANIFEST_UNKNOWN"
                                  for error in json.loads(exc.read(LIMIT)).get("errors", [])):
            raise ManifestAbsent(component) from exc
        raise
    manifest = json.loads(raw)
    if registry_digest != digest(raw) or manifest.get("mediaType") not in MEDIA_TYPES:
        raise ValueError("tag did not return a verified single-image manifest")
    immutable, _ = read(f"{root}/manifests/{registry_digest}", headers)
    if immutable != raw:
        raise ValueError("the immutable reference does not match the source tag")
    cfg_digest = manifest["config"]["digest"]
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", cfg_digest):
        raise ValueError("invalid config digest")
    cfg_raw, _ = read(f"{root}/blobs/{cfg_digest}", headers)
    if digest(cfg_raw) != cfg_digest:
        raise ValueError("image configuration digest differs from the manifest")
    cfg = json.loads(cfg_raw)
    config = cfg["config"]
    labels = config["Labels"]
    if (cfg.get("os") != "linux" or cfg.get("architecture") != "amd64" or config.get("User") != "10001:10001"
            or labels.get("org.opencontainers.image.revision") != SHA
            or labels.get("org.opencontainers.image.source") != SOURCE):
        raise ValueError("image identity differs from the qualified Release J source")
    return registry_digest, cfg_digest


if __name__ == "__main__":
    try:
        print(*inspect(sys.argv[1]))
    except ManifestAbsent:
        raise SystemExit(3)
    except Exception as exc:
        print(f"Registry verification failed ({type(exc).__name__})", file=sys.stderr)
        raise SystemExit(1)
