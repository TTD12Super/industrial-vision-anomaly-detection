from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest

from deployment import recovery_readiness as recovery


@contextmanager
def serve(handler, *, tls=None):
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        if tls is not None:
            server.socket = tls.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=5)


class CandidateHealth(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        authorized = self.headers.get("Cf-Access-Jwt-Assertion") == "synthetic-candidate-claim"
        status = 200 if authorized and self.path == "/api/health" else 401
        self.send_response(status)
        self.end_headers()
        if status == 200:
            self.wfile.write(json.dumps({"status": "ok", "database": "connected", "ai": {
                "ready": True, "deployment_authorized": True, "integrity_verified": True}}).encode())


class ColdReadinessTests(unittest.TestCase):
    def test_cold_service_contract_has_no_application_dependency(self):
        deploy = Path(__file__).resolve().parents[1]
        ordinary = (deploy / "systemd/inspectra-cloudflared.service.d/app-order.conf").read_text()
        script = (deploy / "release.sh").read_text()
        app = (deploy / "systemd/inspectra_app.py").read_text()
        self.assertIn("Requires=inspectra-app.service", ordinary)
        self.assertIn("unresolved release transaction requires operator reconciliation", app)
        activate = script[script.index("apply_pair() {"):script.index("# A production release requires")]
        self.assertLess(activate.index("wait_health"), activate.index("systemd-run"))
        self.assertIn("RuntimeMaxSec=300s", activate)
        self.assertIn("KillMode=control-group", activate)
        self.assertNotIn("systemctl start", activate)
        self.assertIn('systemctl stop "$recovery_unit"', script)
        config = recovery.connector_config("https://recovery.example.test", "a1234567-abcd-ffff-aaaa-bbbbbbbbbbbb",
                                           Path("/protected/creds.json"), 23001)
        self.assertIn("path: '^/api/health$'", config)
        self.assertIn("http_status:404", config)

    def test_interrupt_terminates_and_reaps_the_connector_process(self):
        with self.assertRaises(KeyboardInterrupt):
            with recovery.connector_process([sys.executable, "-c", "import time; time.sleep(120)"]) as proc:
                self.assertIsNone(proc.poll())
                raise KeyboardInterrupt()
        self.assertIsNotNone(proc.poll())

    def test_cold_https_proof_uses_candidate_response_and_refuses_other_operations(self):
        # Real HTTPS and HTTP sockets. The synthetic origin models the Access
        # boundary without requiring a Cloudflare account in CI.
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = Path(tmp) / "cert.pem", Path(tmp) / "key.pem"
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                            "-keyout", str(key), "-out", str(cert), "-days", "1",
                            "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"],
                           check=True, timeout=12, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(cert, key)
            trusted = ssl.create_default_context(cafile=str(cert))
            curl_config = Path(tmp) / "curl.conf"
            curl_config.write_text(f'cacert = "{cert}"\nheader = "Cf-Access-Jwt-Assertion: synthetic-candidate-claim"\n')
            with serve(CandidateHealth) as candidate, serve(recovery.handler(candidate, "proof"), tls=tls) as edge:
                origin = f"https://localhost:{edge}"
                self.assertTrue(recovery.edge_proof(origin, curl_config, "proof"))
                self.assertFalse(recovery.edge_proof(origin, curl_config, "other-proof"))
                for method, path, status in (("GET", "/api/categories", 404), ("GET", "/api/health", 401),
                                             ("POST", "/api/health", 501), ("GET", "/api/health?extra=1", 404)):
                    with self.subTest(method=method, path=path):
                        client = http.client.HTTPSConnection("localhost", edge, context=trusted, timeout=5)
                        try:
                            client.request(method, path)
                            self.assertEqual(client.getresponse().status, status)
                        finally:
                            client.close()
                curl_config.write_text(f'cacert = "{cert}"\nheader = "Cf-Access-Jwt-Assertion: denied"\n')
                self.assertFalse(recovery.edge_proof(origin, curl_config, "proof"))
