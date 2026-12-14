"""EP6 local decisions. Only a positive, measured chunk size can replace native."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

SCHEMA = "b1-ep6-v1"
SCHEDULER = "prefill.scheduler.AsyncPrefillScheduler"
CHUNKS = {"short": (96, 80), "long": (512, 256)}
TARGET_US = 100_000
MIN_GAIN_US = 3_000
SHORT_EXTRA_US = 50_000
MIN_TRAIN = 12
MIN_CHECK = 8
MAX_AGE_S = 24 * 3600


def shape(total, offset):
    if total in (127, 128) and offset == 0:
        return "short"
    if total > 2048 and total - offset >= 1024:
        return "long"
    return None


def bin_end(decoders):
    return 1 << (decoders - 1).bit_length() if decoders else 0


def choose(table, key, slack):
    """Check both contiguous time blocks. Never invent costs for smaller chunks."""
    cells = table.get(key, {})
    full = cells.get(0)
    if full is None:
        return None, "missing_full"
    if max(r["peak_us"] for r in full) <= slack:
        return None, "full_fits"
    for cap in CHUNKS[key[0]]:
        pair = cells.get(cap)
        if not pair:
            continue
        if all(part["peak_us"] <= slack
               and part["peak_us"] + MIN_GAIN_US <= base["peak_us"]
               and (key[0] != "short" or
                    part["service_us"] <= base["service_us"] + SHORT_EXTRA_US)
               for part, base in zip(pair, full)):
            return cap, "deadline"
    # Do not defer, shrink again or impose a 64-token emergency budget.
    return None, "no_safe_chunk"


def read_table(path, profile, rank, visible):
    if not path:
        raise ValueError("missing_costs")
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    if (obj["schema"] != SCHEMA or obj["profile"] != profile
            or obj["devices"][str(rank)] != visible):
        raise ValueError("cost_profile_mismatch")
    created = obj["created_s"]
    if type(created) is not int or not 0 <= int(time.time()) - created <= MAX_AGE_S:
        raise ValueError("expired_costs")
    table = {}
    for item in obj["cells"]:
        kind, dec, cap = item["kind"], item["decode_max"], item["cap"]
        if (type(dec) is not int or dec not in (1, 2, 4, 8, 16, 32, 64)
                or type(cap) is not int or cap not in (0, *CHUNKS[kind])):
            raise ValueError("invalid_shape")
        parts = (item["train"], item["check"])
        for part, minimum in zip(parts, (MIN_TRAIN, MIN_CHECK)):
            if any(type(part[k]) is not int or part[k] <= 0
                   for k in ("n", "peak_us", "service_us")) or part["n"] < minimum:
                raise ValueError("invalid_cost")
        bucket = table.setdefault((kind, dec), {})
        if cap in bucket:
            raise ValueError("duplicate_cost")
        bucket[cap] = parts
    if not any(0 in cells and len(cells) > 1 for cells in table.values()):
        raise ValueError("no_comparable_cells")
    return table, hashlib.sha256(raw).hexdigest()
