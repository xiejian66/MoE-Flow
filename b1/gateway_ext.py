"""Attach the routing guard to the shared loopback gateway. The baseline bypasses this entry."""
import argparse
import json
import sys
import time
from pathlib import Path

from aiohttp import web
from design import case, route_id
from routing import Guard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"gateway"))
import serve as extended


def build_guard(config, session, now):
    """Check the development table at startup, outside the per-request path."""
    mode = config["mode"]
    table = config.get("table")
    if mode in ("active", "shadow"):
        if not session or not table or not 0 <= now - config["created"] <= 86400:
            raise ValueError("missing session or stale development table")
        cfg = case("M+J+R", "long", live=True)
        if table["identity"] != route_id(session, cfg, "pp2") or table["schema"] != 2:
            raise ValueError("expected calibration for the current M+J session")
        if (table["split_s"], table["min_train"], table["min_val"]) != (180, 20, 20):
            raise ValueError("expected the extended probe")
        if mode == "active" and not table["usable"]:
            raise ValueError("no supported routing cells")
    return Guard(mode, table, config.get("mapping"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--session", help="local calibration session for M+J")
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    guard = build_guard(c, a.session, time.time())
    mode = "b1-" + guard.mode
    args = argparse.Namespace(replica=c["replicas"], calibration=None, policy=mode,
                              log=a.log, guard=guard)
    web.run_app(extended.make_app(args), host="127.0.0.1", port=c["port"], access_log=None,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
