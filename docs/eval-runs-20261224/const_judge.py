"""恒定 0.5 假裁判: 任何 POST 回 content="0.5" — 裁判选型表的「无信息裁判」臂。"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ConstJudge(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        out = json.dumps(
            {"choices": [{"message": {"content": "0.5"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


port = int(sys.argv[1])
srv = ThreadingHTTPServer(("127.0.0.1", port), ConstJudge)
print(f"const-judge on {port}", flush=True)
srv.serve_forever()
