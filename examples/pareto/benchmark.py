"""Measure only compression and independently check each round trip."""

import json
import statistics
import sys
import time
import zlib

payload = b"".join(f"sensor={i % 37} value={i % 113}\n".encode() for i in range(5000))
level = json.loads(sys.argv[1])["level"]
elapsed = []
for _ in range(5):
    start = time.perf_counter_ns()
    encoded = zlib.compress(payload, level)
    elapsed.append(time.perf_counter_ns() - start)
    if zlib.decompress(encoded) != payload:
        print(json.dumps({"status": "CORRECTNESS_FAIL"}))
        sys.exit()
print(json.dumps({"objectives": {"bytes": len(encoded), "time_ns": statistics.median(elapsed)}}))
