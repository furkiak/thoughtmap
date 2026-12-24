import http.client
import json
import threading
import unittest

from thoughtmap.server import serve


class ForeignRequestTests(unittest.TestCase):
    """A web page the user visits must not be able to start runs or read them."""

    def setUp(self):
        self.httpd, self.hub = serve("127.0.0.1", 0)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body, headers)
            return conn.getresponse().status
        finally:
            conn.close()

    def test_cross_site_post_is_refused(self):
        body = json.dumps({"provider": "demo", "prompt": "x"})
        self.assertEqual(self.request("POST", "/api/ask", body, Origin="https://evil.example"), 403)
        self.assertEqual(self.request("POST", "/api/ask", body, Origin="null"), 403)
        self.assertEqual(self.hub.runs, {})

    def test_dns_rebinding_is_refused(self):
        self.assertEqual(self.request("GET", "/api/state", Host=f"evil.example:{self.port}"), 403)

    def test_own_page_and_scripts_are_served(self):
        body = json.dumps({"provider": "demo", "prompt": "x"})
        for name in ("127.0.0.1", "localhost"):
            host = f"{name}:{self.port}"
            self.assertEqual(self.request("GET", "/", Host=host), 200)
            self.assertEqual(self.request("POST", "/api/ask", body, Host=host, Origin="http://" + host), 200)
        self.assertEqual(self.request("POST", "/api/ask", body), 200)


if __name__ == "__main__":
    unittest.main()
