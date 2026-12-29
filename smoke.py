"""Exercise the running container from the host using only the standard library."""

import json
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def verify(port):
    def request(path, body=None):
        req = Request(
            f"http://127.0.0.1:{port}" + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        with urlopen(req, timeout=15) as response:
            if response.headers.get_content_type() == "application/json":
                return json.load(response)
            return response.read()

    deadline = time.monotonic() + 600
    while True:
        try:
            report = request("/report")
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
    assert b"<html" in request("/").lower()
    assert len(request("/plotly.js")) > 100000
    assert sum(g["clients"] for g in report["sql"]) == 30000
    assert sum(g["n"] for g in report["groups"].values()) == 6000
    row = dict(
        limit=100000,
        latest=2,
        late_months=3,
        utilization=0.5,
        mean_bill=50000,
        mean_payment=2000,
    )
    score = request("/predict", row)
    assert 0 <= score["score"] <= 1 and set(score["change"]) == set(row)
    invalid = dict(row, late_months=0)
    print("Credit report, holdout and scoring verified", report["test"]["auc"])
    try:
        request("/predict", invalid)
    except HTTPError as err:
        assert err.code == 422
    else:
        raise AssertionError("Invalid score request was accepted")
    print("Dashboard, Plotly and rejection of invalid input verified")


if __name__ == "__main__":
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
