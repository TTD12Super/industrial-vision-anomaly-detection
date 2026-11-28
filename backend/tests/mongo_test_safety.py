"""Opt-in and isolation checks for destructive MongoDB integration tests."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import os
from urllib.parse import urlsplit
import uuid


ENABLE_VARIABLE = "INSPECTRA_ENABLE_DESTRUCTIVE_MONGO_TESTS"
URI_VARIABLE = "INSPECTRA_TEST_MONGODB_URI"
DISPOSABLE_VARIABLE = "INSPECTRA_TEST_MONGODB_DISPOSABLE"
REMOTE_VARIABLE = "INSPECTRA_ALLOW_REMOTE_TEST_MONGODB"
DISPOSABLE_ACK = "I_CONFIRM_THIS_MONGODB_TARGET_IS_DISPOSABLE"


@dataclass(frozen=True)
class MongoTestTarget:
    uri: str
    database_name: str
    host: str


class UnsafeMongoTestConfiguration(ValueError):
    """The destructive DB test lacks an explicit, isolated target."""


def resolve_mongo_test_target(environ: dict[str, str] | None = None) -> MongoTestTarget:
    """Require a test-only URI, opt-in, disposable-target acknowledgement and unique DB."""
    env = os.environ if environ is None else environ
    if env.get(ENABLE_VARIABLE) != "1":
        raise UnsafeMongoTestConfiguration(
            f"skipped: set {ENABLE_VARIABLE}=1 only for an explicitly approved disposable MongoDB test target"
        )
    if env.get(DISPOSABLE_VARIABLE) != DISPOSABLE_ACK:
        raise UnsafeMongoTestConfiguration(
            f"skipped: {DISPOSABLE_VARIABLE} must explicitly acknowledge a disposable target"
        )
    uri = env.get(URI_VARIABLE, "").strip()
    if not uri:
        raise UnsafeMongoTestConfiguration(f"skipped: {URI_VARIABLE} must name the test-only MongoDB endpoint")
    try:
        parsed = urlsplit(uri)
        host = parsed.hostname
        valid_scheme = parsed.scheme in {"mongodb", "mongodb+srv"}
        valid_port = parsed.port is None or 1 <= parsed.port <= 65535
    except ValueError:
        host = None
        valid_scheme = valid_port = False
    if not valid_scheme or not host or not valid_port:
        raise UnsafeMongoTestConfiguration(f"skipped: {URI_VARIABLE} is not a valid MongoDB URI")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback and env.get(REMOTE_VARIABLE) != "1":
        raise UnsafeMongoTestConfiguration(
            f"skipped: remote MongoDB test target requires explicit {REMOTE_VARIABLE}=1"
        )
    return MongoTestTarget(
        uri=uri,
        database_name="inspectra_test_" + uuid.uuid4().hex,
        host=host,
    )
