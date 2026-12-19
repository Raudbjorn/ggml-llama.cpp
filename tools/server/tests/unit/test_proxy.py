from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import quote

import pytest
import requests

from utils import ServerPreset

pytestmark = pytest.mark.reuse_server

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def test_mcp_no_proxy():
    global server
    server.ui_mcp_proxy = False
    server.start()

    res = server.make_request("GET", "/cors-proxy")
    assert res.status_code == 403


def test_mcp_proxy():
    global server
    server.ui_mcp_proxy = True
    server.start()

    url = f"http://{server.server_host}:{server.server_port}/cors-proxy?url=http://example.com"
    res = requests.get(url)
    assert res.status_code == 200
    assert "Example Domain" in res.text


@pytest.mark.parametrize("allow_private", [False, True])
def test_mcp_proxy_custom_port(allow_private: bool):
    global server
    server.ui_mcp_proxy = True
    if allow_private:
        server.ui_mcp_proxy_allow_private_urls = True
    else:
        server.ui_mcp_proxy_allow = [server.server_host]
    server.start()

    # try getting the server's models API via the proxy
    res = server.make_request("GET", f"/cors-proxy?url=http://{server.server_host}:{server.server_port}/models")
    assert res.status_code == 200
    assert "data" in res.body


@pytest.mark.parametrize("target", [
    "http://user@example.com/",
    "http://user:password@example.com/",
    "http://10.0.0.1:1/",
    "http://127.0.0.1:1/",
    "http://169.254.169.254/",
    "http://[::1]:1/",
    "http://[::ffff:127.0.0.1]:1/",
    "http://metadata.google.internal/",
    "http://metadata.goog./",
])
def test_mcp_proxy_rejects_disallowed_direct_targets(target: str):
    global server
    server.ui_mcp_proxy = True
    server.start()

    res = server.make_request("GET", f"/cors-proxy?url={quote(target, safe='')}")
    assert res.status_code == 400
    assert isinstance(res.body, dict)
    assert "error" in res.body


@pytest.mark.parametrize("target", [
    "not-a-url",
    "ftp://example.com/",
    "http://@example.com/",
    "http://example.com:not-a-port/",
    "http://example.com:65536/",
    "http://[::1",
    "http://[::1]suffix/",
    "http://example.com?query",
])
def test_mcp_proxy_rejects_malformed_url_as_client_error(target: str):
    global server
    server.ui_mcp_proxy = True
    server.start()

    res = server.make_request("GET", f"/cors-proxy?url={quote(target, safe='')}")
    assert res.status_code == 400
    assert isinstance(res.body, dict)
    assert "error" in res.body


def test_mcp_proxy_allow_is_exact_not_near_match():
    global server
    server.ui_mcp_proxy = True
    server.ui_mcp_proxy_allow = ["127.0.0.10"]
    server.start()

    target = f"http://{server.server_host}:{server.server_port}/models"
    res = server.make_request("GET", f"/cors-proxy?url={quote(target, safe='')}")
    assert res.status_code == 400


def test_mcp_proxy_allow_normalizes_exact_host():
    global server
    server.ui_mcp_proxy = True
    server.ui_mcp_proxy_allow = [f"{server.server_host.upper()}."]
    server.start()

    target = f"http://{server.server_host}:{server.server_port}/models"
    res = server.make_request("GET", f"/cors-proxy?url={quote(target, safe='')}")
    assert res.status_code == 200
    assert "data" in res.body


@pytest.mark.fresh_server
def test_mcp_proxy_allow_cli_replaces_environment(monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_ARG_UI_MCP_PROXY_ALLOW", server.server_host)
    server.ui_mcp_proxy = True
    server.ui_mcp_proxy_allow = ["127.0.0.10"]
    server.start()

    target = f"http://{server.server_host}:{server.server_port}/models"
    res = server.make_request("GET", f"/cors-proxy?url={quote(target, safe='')}")
    assert res.status_code == 400


@pytest.mark.parametrize("target", [
    "http://127.0.0.1:1/",
    "http://169.254.169.254/",
    "http://[::1]:1/",
    "http://[::ffff:127.0.0.1]:1/",
    "http://metadata.google.internal/",
    "http://metadata.goog/",
])
def test_mcp_proxy_allow_does_not_disable_default_policy(target: str):
    global server
    server.ui_mcp_proxy = True
    server.ui_mcp_proxy_allow = ["192.0.2.1"]
    server.start()

    res = server.make_request("GET", f"/cors-proxy?url={quote(target, safe='')}")
    assert res.status_code == 400


def test_mcp_proxy_no_content():
    # note: see issue #26598
    class NoContentHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(204)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), NoContentHandler)
    target_thread = threading.Thread(target=target.serve_forever, daemon=True)
    target_thread.start()

    try:
        global server
        server.ui_mcp_proxy = True
        server.ui_mcp_proxy_allow = ["127.0.0.1"]
        server.start()

        res = server.make_request("POST", f"/cors-proxy?url=http://127.0.0.1:{target.server_port}/", data={})
        assert res.status_code == 204
        assert res.body in (None, b"", "")
    finally:
        target.shutdown()
        target.server_close()


@pytest.mark.parametrize("target", [
    "http://127.0.0.1:{port}/models",
    "http://localhost:{port}/models",
    "http://[::1]:{port}/models",
    "http://[::ffff:127.0.0.1]:{port}/models",
    "http://10.0.0.1/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://100.64.0.1/",
    "http://169.254.169.254/latest/meta-data/", # cloud metadata
    "http://0.0.0.0:{port}/models",
])
def test_mcp_proxy_refuses_non_public_targets(target: str):
    global server
    server.ui_mcp_proxy = True
    server.start()
    target = target.format(port=server.server_port)
    res = server.make_request("GET", f"/cors-proxy?url={target}")
    assert res.status_code == 400


def test_mcp_proxy_redirect_goes_through_proxy():
    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", "/next")
                self.end_headers()
            elif self.path == "/outside":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/next")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"final")

        def log_message(self, format, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    target_thread = threading.Thread(target=target.serve_forever, daemon=True)
    target_thread.start()

    try:
        global server
        server.ui_mcp_proxy = True
        server.ui_mcp_proxy_allow = ["127.0.0.1"]
        server.start()

        url = server.make_url(f"/cors-proxy?url=http://127.0.0.1:{target.server_port}/start")
        # redirect points back to the proxy
        res = requests.get(url, allow_redirects=False)
        assert res.status_code == 302
        assert res.headers["Location"] == f"?url=http%3A%2F%2F127.0.0.1%3A{target.server_port}%2Fnext"
        res = requests.get(url)
        assert res.status_code == 200
        assert res.text == "final"

        # A redirect cannot extend the initial host's allowlist exception to another host.
        blocked = requests.get(server.make_url(f"/cors-proxy?url=http://127.0.0.1:{target.server_port}/outside"))
        assert blocked.status_code == 400
    finally:
        target.shutdown()
        target.server_close()
