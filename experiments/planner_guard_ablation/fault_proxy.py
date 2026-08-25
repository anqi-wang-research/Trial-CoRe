from __future__ import annotations

import argparse
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def selected(body: bytes, seed: int, rate: float, tag: str) -> bool:
    digest = hashlib.sha256(str(seed).encode() + b"|" + tag.encode() + b"|" + body).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def mutate_text(text: str, profile: str) -> str:
    if profile == "truncate_05":
        return text[: max(1, len(text) // 2)]
    if profile == "invalid_json_10":
        return text.rstrip()[:-1] if text.rstrip().endswith(("}", "]")) else text + "{"
    start = 0
    end = len(text)
    candidate = text
    try:
        payload = json.loads(candidate)
    except Exception:
        matches = list(re.finditer(r"\{.*\}", text, flags=re.DOTALL))
        if not matches:
            return text
        match = matches[-1]
        start, end = match.span()
        candidate = match.group(0)
        try:
            payload = json.loads(candidate)
        except Exception:
            return text
    if not isinstance(payload, dict):
        return text
    if profile == "delete_required_field":
        for key in ("label", "classification", "conditions", "summary", "score"):
            if key in payload:
                del payload[key]
                break
    elif profile == "unknown_label":
        for key in ("label", "classification"):
            if key in payload:
                payload[key] = "UNSUPPORTED_LABEL"
    elif profile == "bad_evidence_id":
        payload["evidence_sentence_ids"] = [999999]
    mutated = json.dumps(payload, ensure_ascii=False)
    return text[:start] + mutated + text[end:]


class ProxyHandler(BaseHTTPRequestHandler):
    upstream: str
    profile: str
    seed: int

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        upstream_url = self.upstream.rstrip("/") + self.path
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "content-length", "connection"}
        }
        try:
            with urlopen(Request(upstream_url, data=body or None, headers=headers, method=self.command), timeout=900) as response:
                status = response.status
                response_body = response.read()
                response_headers = dict(response.headers)
        except HTTPError as exc:
            status = exc.code
            response_body = exc.read()
            response_headers = dict(exc.headers)

        rates = {
            "truncate_05": 0.05,
            "invalid_json_10": 0.10,
            "delete_required_field": 0.10,
            "unknown_label": 0.10,
            "bad_evidence_id": 0.10,
        }
        rate = rates.get(self.profile, 0.10)
        if (
            self.command == "POST"
            and self.path.endswith("/chat/completions")
            and self.profile != "clean"
            and selected(body, self.seed, rate, self.profile)
        ):
            try:
                envelope = json.loads(response_body)
                message = envelope["choices"][0]["message"]
                if isinstance(message.get("content"), str):
                    message["content"] = mutate_text(message["content"], self.profile)
                    response_body = json.dumps(envelope, ensure_ascii=False).encode()
                    response_headers["Content-Type"] = "application/json"
            except Exception:
                pass

        self.send_response(status)
        for key, value in response_headers.items():
            if key.lower() not in {"content-length", "transfer-encoding", "connection"}:
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    do_GET = _forward
    do_POST = _forward

    def log_message(self, fmt: str, *args) -> None:
        print(f"[fault-proxy] {self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-port", type=int, default=8002)
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--profile",
        choices=["clean", "truncate_05", "invalid_json_10", "delete_required_field", "unknown_label", "bad_evidence_id"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    handler = type(
        "ConfiguredProxyHandler",
        (ProxyHandler,),
        {"upstream": args.upstream, "profile": args.profile, "seed": args.seed},
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.listen_port), handler)
    print(json.dumps(vars(args), flush=True)
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
