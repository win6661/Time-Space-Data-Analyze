"""Resumable downloader (HTTP Range) with retries.

Usage: python download_resume.py <url> <outfile> [expected_size]
Handles flaky TLS by resuming from the current byte offset.
"""
import os
import sys
import time
import urllib.request
import urllib.error

UA = {"User-Agent": "Mozilla/5.0"}


def total_size(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("content-length") or 0)


def download(url, out, expected=None, max_rounds=400):
    expected = expected or total_size(url)
    print(f"expected size: {expected}", flush=True)
    rounds = 0
    while rounds < max_rounds:
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if have >= expected:
            print(f"COMPLETE {out} {have}", flush=True)
            return True
        headers = dict(UA)
        headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                status = getattr(r, "status", None)
                if have and status != 206:
                    # The server ignored Range; appending would duplicate data.
                    print("server ignored Range; restarting from byte 0", flush=True)
                    have = 0
                with open(out, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as e:  # noqa: BLE001
            print(f"drop at {os.path.getsize(out) if os.path.exists(out) else 0}: "
                  f"{type(e).__name__} {str(e)[:60]}", flush=True)
            time.sleep(1.0)
        rounds += 1
        if rounds % 5 == 0:
            print(f"  progress {os.path.getsize(out)}/{expected}", flush=True)
    return os.path.getsize(out) >= expected


if __name__ == "__main__":
    url, out = sys.argv[1], sys.argv[2]
    exp = int(sys.argv[3]) if len(sys.argv) > 3 else None
    ok = download(url, out, exp)
    print("OK" if ok else "INCOMPLETE", os.path.getsize(out))
    sys.exit(0 if ok else 1)
