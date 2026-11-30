"""Run the verified local card inference package on the loopback interface."""

import argparse
import hashlib
from itertools import chain
import sys
import types
from http.server import HTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "data" / "work-state" / "card-feedback-phase2-20261029"
PACKAGE = PHASE / "five-class-serving-preparation" / "package-v1"
BOUNDARY = PHASE / "five-class-http-boundary" / "executed-source" / "http_boundary.py"
BOUNDARY_SHA = "0d3f2500a2cc98fa4b3b6fcdb701f0f5836ec983a830252248b13afe78f51ffc"
FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


class CardInference:
    timeout = 10

    def __init__(self, boundary, scorer, validate):
        self.boundary = boundary
        self.scorer = scorer
        self.validate = validate
        self.failed = False

    def health(self):
        return {
            "phase": "failed" if self.failed else "ready",
            "manifestSha256": self.scorer.manifest_sha,
            "forwardCalls": self.scorer.runner.forward_calls,
            "processedRows": self.scorer.runner.processed_rows,
            "deploymentReady": False,
        }

    def score(self, body):
        if self.failed:
            raise RuntimeError("Card model is unavailable")
        try:
            request = self.validate(body)
            for row in chain((request["transaction"],), request["history"]):
                if any(float(row[key] or 0) > FLOAT32_MAX for key in ("할부가능개월수", "카드이용한도금액")):
                    raise ValueError("Card numeric field exceeds the model input range")
        except (ValueError, UnicodeError) as error:
            raise self.boundary.InputRejected() from error
        try:
            response = self.scorer.respond(body)
            self.scorer.runner.assert_unchanged()
        except Exception:
            self.failed = True
            raise
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")

    source = BOUNDARY.read_bytes()
    if hashlib.sha256(source).hexdigest() != BOUNDARY_SHA:
        raise RuntimeError("Card HTTP boundary does not match its verified source")
    boundary = types.ModuleType("verified_card_http_boundary")
    boundary.__file__ = str(BOUNDARY)
    sys.modules[boundary.__name__] = boundary
    exec(compile(source, boundary.__file__, "exec"), boundary.__dict__)
    if any(path.exists() for path in boundary.STOP):
        raise RuntimeError("Card inference is stopped")
    scorer, validate = boundary.load_scorer(PACKAGE, boundary.MANIFEST_SHA)
    with HTTPServer(("127.0.0.1", args.port), boundary.Handler) as server:
        server.owner = CardInference(boundary, scorer, validate)
        server.timeout = 0.5
        while not server.owner.failed and not any(path.exists() for path in boundary.STOP):
            server.handle_request()
    return 1 if server.owner.failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
