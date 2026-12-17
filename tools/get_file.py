"""Download a file with resume + multiple mirrors + long retry window.

The sandbox network to foreign hosts flaps (TLS EOF). This script keeps
retrying different mirrors until the file is complete, so it can run as a
background job while other work continues.
"""
import os
import sys
import time
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "download.log"),
              "a", encoding="utf-8") as f:
        f.write(line + "\n")


def size_of(url, timeout=20):
    req = urllib.request.Request(url, headers=dict(UA))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers.get("content-length") or 0)


def main():
    out = sys.argv[1]
    expected = int(sys.argv[2])
    urls = sys.argv[3:]
    deadline = time.time() + 60 * 40
    have = os.path.getsize(out) if os.path.exists(out) else 0
    if have > expected:
        log(f"{out}: existing {have} > expected {expected}, truncating")
        os.truncate(out, 0)
        have = 0
    log(f"start {out} have={have} expected={expected} urls={len(urls)}")
    i = 0
    while time.time() < deadline and have < expected:
        before = have
        url = urls[i % len(urls)]
        headers = dict(UA)
        headers["Range"] = f"bytes={have}-"
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as r:
                status = getattr(r, "status", None)
                if have and status != 206:
                    # A server that ignores Range would make us append a
                    # second full copy.  Restart cleanly instead.
                    log("server ignored Range; restarting from byte 0")
                    have = 0
                with open(out, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - t0 > 600:
                            break
        except Exception as e:  # noqa: BLE001
            log(f"drop at {have} ({type(e).__name__}: {str(e)[:50]}) via {url.split('/')[2]}")
        got = os.path.getsize(out) if os.path.exists(out) else 0
        have = got
        if have >= expected:
            break
        # always rotate mirror after any failed/aborted attempt
        if got <= before:
            i += 1
        time.sleep(0.5)
    log(f"end {out} size={os.path.getsize(out) if os.path.exists(out) else 0}/{expected}")
    return 0 if (os.path.exists(out) and os.path.getsize(out) >= expected) else 1


if __name__ == "__main__":
    sys.exit(main())
