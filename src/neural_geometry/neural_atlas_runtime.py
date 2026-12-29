from __future__ import annotations

import hashlib
import threading
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

from neural_geometry.artifact_io import load_json_object
from neural_geometry.neural_atlas_bundle import (
    PACKAGE_FILE_SET as BUNDLE_PACKAGE_FILE_SET,
    load_neural_atlas_bundle,
)

PROBE_SCHEMA_VERSION = "sno.neural_atlas_loopback_runtime_probe.v1"
CREATED_AT = "2026-08-08T00:00:00Z"
HTML_FILES = {
    "index.html",
    "evidence_cockpit.html",
    "frame_shadow.html",
    "atlas_tomology.html",
    "reconstruction_playback.html",
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _content_type(file_name: str) -> str:
    if file_name.endswith(".html"):
        return "text/html; charset=utf-8"
    if file_name.endswith(".json"):
        return "application/json; charset=utf-8"
    return "application/octet-stream"


def _request_handler(
    *, bundle_dir: Path, response_headers: dict[str, str]
) -> type[BaseHTTPRequestHandler]:
    allowed = set(BUNDLE_PACKAGE_FILE_SET)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_headers(
            self, *, status: HTTPStatus, content_type: str, content_length: int
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(content_length))
            for name, value in response_headers.items():
                self.send_header(name, value)
            self.end_headers()

        def _serve(self, *, include_body: bool) -> None:
            path = unquote(urlsplit(self.path).path)
            file_name = "index.html" if path == "/" else path.removeprefix("/")
            if "/" in file_name or file_name not in allowed:
                body = b"not found\n"
                self._send_headers(
                    status=HTTPStatus.NOT_FOUND,
                    content_type="text/plain; charset=utf-8",
                    content_length=len(body),
                )
                if include_body:
                    self.wfile.write(body)
                return
            body = (bundle_dir / file_name).read_bytes()
            self._send_headers(
                status=HTTPStatus.OK,
                content_type=_content_type(file_name),
                content_length=len(body),
            )
            if include_body:
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._serve(include_body=True)

        def do_HEAD(self) -> None:  # noqa: N802
            self._serve(include_body=False)

        def do_POST(self) -> None:  # noqa: N802
            body = b"method not allowed\n"
            self._send_headers(
                status=HTTPStatus.METHOD_NOT_ALLOWED,
                content_type="text/plain; charset=utf-8",
                content_length=len(body),
            )
            self.wfile.write(body)

    return Handler


@contextmanager
def serve_neural_atlas_bundle(
    *,
    repo_root: Path,
    bundle_dir: Path,
    release_contract: dict[str, Any],
    bind_host: str = "127.0.0.1",
    port: int = 0,
) -> Iterator[str]:
    runtime = release_contract.get("loopback_runtime")
    if not isinstance(runtime, dict):
        raise ValueError("release contract loopback runtime policy missing")
    allowed_hosts = runtime.get("allowed_bind_hosts")
    if not isinstance(allowed_hosts, list) or bind_host not in allowed_hosts:
        raise ValueError("Neural Atlas runtime is restricted to declared loopback hosts")
    headers = runtime.get("required_response_headers")
    if not isinstance(headers, dict) or not all(
        isinstance(name, str) and isinstance(value, str)
        for name, value in headers.items()
    ):
        raise ValueError("release contract response-header policy invalid")
    load_neural_atlas_bundle(repo_root=repo_root, bundle_dir=bundle_dir)
    handler = _request_handler(bundle_dir=bundle_dir, response_headers=headers)
    server = ThreadingHTTPServer((bind_host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, assigned_port = server.server_address[:2]
    base_url = f"http://{host}:{assigned_port}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _http_error_status(request: Request) -> tuple[int, dict[str, str]]:
    try:
        with urlopen(request, timeout=5) as response:  # noqa: S310
            return int(response.status), dict(response.headers.items())
    except HTTPError as exc:
        return int(exc.code), dict(exc.headers.items())


def run_neural_atlas_runtime_probe(
    *, repo_root: Path, bundle_dir: Path, release_contract: dict[str, Any]
) -> dict[str, Any]:
    manifest = load_neural_atlas_bundle(repo_root=repo_root, bundle_dir=bundle_dir)
    required_headers = release_contract["loopback_runtime"][
        "required_response_headers"
    ]
    route_results: list[dict[str, Any]] = []
    with serve_neural_atlas_bundle(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
        release_contract=release_contract,
    ) as base_url:
        for route in manifest["routes"]:
            file_name = str(route["href"]).split("#", 1)[0]
            request = Request(f"{base_url}/{file_name}", method="GET")
            with urlopen(request, timeout=5) as response:  # noqa: S310
                body = response.read()
                headers = dict(response.headers.items())
                route_results.append(
                    {
                        "route_id": route["route_id"],
                        "screen": route["screen"],
                        "path": f"/{file_name}",
                        "status": int(response.status),
                        "content_type": headers.get("Content-Type"),
                        "content_length": len(body),
                        "body_sha256": _sha256_bytes(body),
                        "required_headers": {
                            name: headers.get(name) for name in required_headers
                        },
                    }
                )
        not_found_status, not_found_headers = _http_error_status(
            Request(f"{base_url}/not-allowlisted", method="GET")
        )
        post_status, post_headers = _http_error_status(
            Request(f"{base_url}/index.html", data=b"", method="POST")
        )
    return {
        "schema_version": PROBE_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "runtime_class": "loopback_pre_release_probe_not_hosted_environment_evidence",
        "bundle_id": manifest["bundle_id"],
        "route_results": route_results,
        "negative_checks": {
            "non_allowlisted_path": {
                "status": not_found_status,
                "required_headers": {
                    name: not_found_headers.get(name) for name in required_headers
                },
            },
            "post_method": {
                "status": post_status,
                "required_headers": {
                    name: post_headers.get(name) for name in required_headers
                },
            },
        },
        "hosted_environment_validated": False,
        "tls_validated": False,
        "scientific_claim_ready": False,
        "release_authorized": False,
    }


def validate_neural_atlas_runtime_probe(
    *, probe: dict[str, Any], bundle_manifest: dict[str, Any], release_contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    if probe.get("schema_version") != PROBE_SCHEMA_VERSION:
        errors.append("runtime_probe_schema_version_mismatch")
    if probe.get("bundle_id") != bundle_manifest.get("bundle_id"):
        errors.append("runtime_probe_bundle_id_mismatch")
    if (
        probe.get("hosted_environment_validated") is not False
        or probe.get("tls_validated") is not False
        or probe.get("scientific_claim_ready") is not False
        or probe.get("release_authorized") is not False
    ):
        errors.append("runtime_probe_authority_boundary_drift")
    rows = probe.get("route_results")
    routes = bundle_manifest.get("routes")
    if not isinstance(rows, list) or not isinstance(routes, list) or len(rows) != len(routes):
        errors.append("runtime_probe_route_coverage_mismatch")
        rows = []
        routes = []
    expected_headers = release_contract["loopback_runtime"][
        "required_response_headers"
    ]
    html_hashes = bundle_manifest.get("html_sha256")
    for row, route in zip(rows, routes, strict=False):
        file_name = str(route["href"]).split("#", 1)[0]
        if (
            not isinstance(row, dict)
            or row.get("route_id") != route.get("route_id")
            or row.get("screen") != route.get("screen")
            or row.get("path") != f"/{file_name}"
            or row.get("status") != 200
            or not isinstance(html_hashes, dict)
            or row.get("body_sha256") != html_hashes.get(file_name)
            or row.get("required_headers") != expected_headers
        ):
            errors.append(f"runtime_probe_route_invalid:{route.get('route_id')}")
        if file_name in HTML_FILES and row.get("content_type") != "text/html; charset=utf-8":
            errors.append(f"runtime_probe_content_type_invalid:{route.get('route_id')}")
    negative = probe.get("negative_checks")
    required_negative = release_contract["loopback_runtime"][
        "required_negative_checks"
    ]
    expected_negative = {
        "non_allowlisted_path": required_negative["non_allowlisted_path_status"],
        "post_method": required_negative["post_method_status"],
    }
    if not isinstance(negative, dict):
        errors.append("runtime_probe_negative_checks_missing")
    else:
        for check_id, expected_status in expected_negative.items():
            result = negative.get(check_id)
            if (
                not isinstance(result, dict)
                or result.get("status") != expected_status
                or result.get("required_headers") != expected_headers
            ):
                errors.append(f"runtime_probe_negative_check_invalid:{check_id}")
    return {
        "valid": not errors,
        "errors": sorted(set(errors)),
        "route_count": len(rows),
        "runtime_class": probe.get("runtime_class"),
        "hosted_environment_validated": False,
        "tls_validated": False,
        "release_authorized": False,
    }
