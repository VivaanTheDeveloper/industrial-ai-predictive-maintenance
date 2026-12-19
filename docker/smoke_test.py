"""Check that the running API and dashboard answer: ``python docker/smoke_test.py``.

Uses only the standard library, so it runs anywhere. The signal is noise with impacts at the
inner-race frequency. The model was not trained on it, so the diagnosis itself is not checked.
"""

import json
import math
import random
import sys
import urllib.error
import urllib.request

API, DASHBOARD = "http://127.0.0.1:8000", "http://127.0.0.1:8501"
FS, RPM, SECONDS, BPFI = 12_000, 1750, 2, 5.4152


def get(url: str, body: dict | None = None) -> tuple[int, bytes]:
    """Status and content of a response, including error responses."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main() -> int:
    """Run the checks and return 1 if any failed."""
    rng = random.Random(0)
    signal = []
    for n in range(SECONDS * FS):
        since_impact = (n / FS) % (60 / RPM / BPFI)
        ringing = math.exp(-1200 * since_impact) * math.sin(2 * math.pi * 3000 * since_impact)
        signal.append(rng.gauss(0, 0.05) + ringing)

    status, content = get(f"{API}/predict", {"signal": signal, "fs": FS, "rpm": RPM})
    result = json.loads(content)
    peaks = {item["defect"]: item["strength"] for item in result.get("evidence", [])}
    checks = {
        "API is healthy": get(f"{API}/health")[0] == 200,
        "API describes its model": get(f"{API}/model/info")[0] == 200,
        "API diagnoses a signal": status == 200 and len(result["windows"]) == 5,
        "strongest envelope peak is at BPFI": max(peaks, key=peaks.get, default=None) == "BPFI",
        "API refuses a short signal": get(
            f"{API}/predict", {"signal": [0.1, 0.2], "fs": FS, "rpm": RPM}
        )[0]
        == 422,
        "dashboard is healthy": get(f"{DASHBOARD}/_stcore/health")[0] == 200,
    }
    for name, passed in checks.items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
