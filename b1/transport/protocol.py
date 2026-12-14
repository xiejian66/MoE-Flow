"""Pure host decisions for a PP2 forward edge. No CUDA imports."""
import json
import secrets
import zlib

WIDTH = 2048
ROW_BYTES = WIDTH * 2 * 2
KEYS = ("hidden_states", "residual")
MAX_ROWS = 1024
# The sender announces its decision *before* sending native packet 3.
# The receiver reads the decision *after* receiving native packet 3.
NATIVE_STEPS = 3


class Negotiation:
    """No additional collective, barrier, or wait for an unmodified peer.

    A fresh sender and receiver nonce bind the result to both processes.
    Store operations only occur during startup. Even when a peer joins late,
    observing the same third native packet orders the final switch.
    """
    active = False
    reason = "negotiating"
    key = None

    def __init__(self, store, ranks, mode, capacity, sender):
        self.store = store
        self.prefix = f"b1-pp-v1/{tuple(ranks)}/{mode}/{capacity}/"
        self.local = secrets.token_hex(16)
        if sender:
            self.store.set(self.prefix + "offer", self.local)
            self.key = self.prefix + self.local

    def read(self, key):
        if self.store.check([key]):
            return self.store.get(key).decode()
        return None

    def before_send(self, step):
        if step == NATIVE_STEPS:
            reply = self.read(self.key + "/reply")
            if reply:
                self.store.set(self.key + "/" + reply, "commit")
                self.active = True
            self.reason = "negotiated" if self.active else "no_peer_reply"

    def after_recv(self, step):
        if step == 1:
            remote = self.read(self.prefix + "offer")
            if remote:
                self.key = self.prefix + remote
                self.store.set(self.key + "/reply", self.local)
        if step == NATIVE_STEPS:
            self.active = bool(self.key and self.read(
                self.key + "/" + self.local) == "commit")
            self.reason = "negotiated" if self.active else "no_peer_commit"


def pack(step, rows=0, sent=0, checksum=0):
    """8 bytes. Zero/zero requests the original dict protocol for this step."""
    if not (0 < sent <= rows <= MAX_ROWS or rows == sent == 0):
        raise ValueError("bad packet dimensions")
    if not 0 <= checksum <= 0xFFFFFFFF or (rows == sent and checksum):
        raise ValueError("bad fingerprint")
    # 9 bits sequence, 11 each physical/live, 32 CRC. Positive int64.
    return ((step & 511) << 54) | (rows << 43) | (sent << 32) | checksum


def unpack(code, step, capacity, mode):
    rows, sent = (code >> 43) & 2047, (code >> 32) & 2047
    crc = code & 0xFFFFFFFF
    if code != pack(step, rows, sent, crc) or rows > capacity:
        raise ValueError("PP header sequence/capacity mismatch")
    if rows > sent and mode != "valid":
        raise ValueError("unexpected trimmed packet")
    return rows, sent, crc


def decode_prefix(batch, rows):
    """Return live prefix and ordered-request fingerprint, only for pure decode."""
    if getattr(batch, "has_prefill", True) or getattr(batch, "num_draft_tokens", 1):
        return None
    live = int(batch.num_tokens)
    if not (0 < live < rows and int(batch.num_tokens_after_padding) == rows
            and int(batch.num_reqs) == live == len(batch.req_ids)
            and all(isinstance(x, str) for x in batch.req_ids)):
        return None
    if (batch.num_scheduled_tokens.tolist() != [1] * live
            or batch.query_start_loc_np[:live + 1].tolist() != list(range(live + 1))):
        return None
    crc = zlib.crc32(json.dumps(list(batch.req_ids), separators=(",", ":")).encode())
    return live, crc


def choose(tensors, batch, capacity, mode, bf16, device):
    """Return physical rows, wire rows, CRC, native fallback reason."""
    if len(tensors) != 2 or not all(k in tensors for k in KEYS):
        return 0, 0, 0, "keys"
    h, r = (tensors[k] for k in KEYS)
    if not all(getattr(t, "dtype", None) == bf16 and t.device == device
               and t.ndim == 2 and t.is_contiguous() for t in (h, r)):
        return 0, 0, 0, "layout"
    rows = h.shape[0]
    if h.shape != r.shape or h.shape[1] != WIDTH or not 0 < rows <= capacity:
        return 0, 0, 0, "shape"
    if getattr(batch, "num_tokens_after_padding", None) != rows:
        return 0, 0, 0, "batch"
    if mode == "valid":
        trim = decode_prefix(batch, rows)
        if trim is not None:
            return rows, *trim, None
    return rows, rows, 0, None


def check_batch(batch, packet):
    rows, sent, crc = packet
    if int(batch.num_tokens_after_padding) != rows:
        raise RuntimeError("PP consumer physical rows disagree")
    if rows > sent and decode_prefix(batch, rows) != (sent, crc):
        raise RuntimeError("PP consumer decode prefix or request order disagrees")
