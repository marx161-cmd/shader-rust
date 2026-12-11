"""Python peer for pywire interop tests. Uses only stdlib multiprocessing.connection + numpy.

usage: peer.py MODE [PORT]
  server-plan   Listener on an ephemeral port (prints PORT n), plan exchange
  client-plan   Client to PORT, plan exchange
  server-badkey Listener(authkey=b"pilot"); expects AuthenticationError on accept
  client-badkey Client(authkey=b"wrong") to PORT; expects AuthenticationError
  server-large  Listener, >1 MB messages
  server-md5    two connections: modern '{md5}' challenge, then legacy 20-byte challenge
  client-legacy Client to PORT acting as a <=3.11 client (raw HMAC-MD5 reply)
Prints OK / AUTHFAIL and exits 0 on success.
"""
import hmac
import os
import struct
import sys
import traceback
from multiprocessing import connection
from multiprocessing.connection import Client, Listener, AuthenticationError

import numpy as np

KEY = b"pilot"


def plan():
    return {
        "t0": 1.25,
        "b0": np.float64(3.5),
        "path": {
            "t": np.linspace(0, 8, 33),
            "tau": np.linspace(0, 1, 33) ** 2,
            "pos": np.arange(99, dtype=np.float64).reshape(33, 3) * 0.1,
            "look": np.cos(np.arange(99.0)).reshape(33, 3),
            "roll": np.sin(np.arange(33.0)),
            "clock_knots": np.arange(25.0).reshape(5, 5) / 7.0,
            "rate0": 1.0,
        },
        "score": 0.5,
        "source": "lean",
        "hits": 3,
        "landings": [(1, 4, 0.5), (2, 7, 1.25)],
        "ms": {"total": 12.0},
        "steady": None,
        "f32": np.zeros(4, np.float32),
        "flag": True,
        "empty": np.zeros((0, 3)),
        "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        "i": np.int64(7),
        "big": 2**40,
        # extras
        "neg_big": -(2**62),
        "f16": np.array([0.5, -2.0, 65504.0], np.float16),
        "i32": np.array([[-1, 2], [3, -4]], np.int32),
        "u8": np.arange(5, dtype=np.uint8),
        "bools": np.array([True, False, True]),
        "zero_d": np.array(2.5),
        "f32s": np.float32(0.25),
        "npbool": np.bool_(True),
        "permuted": np.arange(24.0).reshape(2, 3, 4).transpose(2, 0, 1),
        "strided": np.arange(10.0)[::3],
        "dt": np.dtype("<f4"),
        "unicode": "é中\U0001F600",
        "raw": b"\x00\x01\xff",
        "ba": bytearray(b"xy"),
        "nested": [[1, [2, (3, {"k": None})]], ()],
        "shared": None,  # filled below: the same ndarray object twice (memo BINGET)
        "inf": float("inf"),
        "tuple4": (1, 2, 3, 4),
        5: "int key",
    }


def with_shared(d):
    arr = np.arange(3.0)
    d["shared"] = [arr, arr]
    return d


def strict_eq(a, b, path="$"):
    """Exact equality: same Python type, numpy dtype, shape, bytes."""
    if type(a) is not type(b):
        # a bytearray comes back as bytes, a Fortran array comes back C-ordered: both fine
        if not (isinstance(a, bytearray) and type(b) is bytes):
            raise AssertionError(f"{path}: type {type(a).__name__} != {type(b).__name__}")
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{path}: shape {a.shape} != {b.shape}"
        assert a.tobytes() == b.tobytes(), f"{path}: data differs"
        return
    if isinstance(a, np.generic):
        assert a.dtype == b.dtype, f"{path}: scalar dtype {a.dtype} != {b.dtype}"
        assert a.tobytes() == b.tobytes(), f"{path}: scalar value {a!r} != {b!r}"
        return
    if isinstance(a, np.dtype):
        assert a == b and a.str == b.str, f"{path}: {a} != {b}"
        return
    if isinstance(a, dict):
        assert list(a.keys()) == list(b.keys()), f"{path}: keys {list(a)} != {list(b)}"
        for k in a:
            strict_eq(a[k], b[k], f"{path}[{k!r}]")
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            strict_eq(x, y, f"{path}[{i}]")
        return
    if isinstance(a, float):
        assert struct.pack("<d", a) == struct.pack("<d", b), f"{path}: {a!r} != {b!r}"
        return
    assert a == b, f"{path}: {a!r} != {b!r}"


def request():
    return {
        "cmd": "plan",
        "seq": 42,
        "t_now": 12.5,
        "pose": np.array([1.0, 2.0, 3.0]),
        "quat": np.array([0.0, 0.0, 0.0, 1.0], np.float32),
        "beats": np.linspace(0, 2, 5),
        "song": "Tricot - potage",
        "flags": (True, False),
        "none": None,
        "rate": np.float64(1.125),
    }


def expected_reply():
    # must match what the Rust side builds in tests/interop.rs::build_reply
    return {
        "ok": True,
        "seq": 42,
        "pose_sum": 6.0,
        "path": {"t": np.linspace(0.0, 1.0, 5), "pos": np.arange(6.0).reshape(2, 3)},
        "f32": np.array([1.5, -2.25], np.float32),
        "scalar": np.float64(2.5),
        "count": np.int64(-3),
        "yes": np.bool_(True),
        "big": -(2**40),
        "pair": (1, "two"),
        "empty": np.zeros((0, 4)),
        "zero_d": np.array(7.0),
        "dt": np.dtype("<i8"),
        "bytes": b"\x00rust",
        "list": [1.0, None, "x"],
    }


def exchange(conn):
    p = with_shared(plan())
    conn.send(p)
    conn.send("pong")
    echoed = conn.recv()
    strict_eq(p, echoed)
    assert echoed["fortran"].flags.c_contiguous
    assert echoed["path"]["pos"].flags.writeable, "echoed arrays should be writable"
    assert conn.recv() == "pong"
    conn.send(request())
    reply = conn.recv()
    strict_eq(expected_reply(), reply)
    # poll semantics: nothing pending now
    assert not conn.poll(0)
    conn.send("bye")


def large(conn):
    rng = np.random.default_rng(1)
    msg = {
        "big": rng.standard_normal(400_000),
        "blob": os.urandom(1_500_000),
        "f32": rng.standard_normal((1000, 300)).astype(np.float32),
    }
    conn.send(msg)
    back = conn.recv()
    strict_eq(msg, back)
    rust = conn.recv()  # 300k f64 built in Rust: i * 0.5
    exp = np.arange(300_000, dtype=np.float64) * 0.5
    strict_eq(exp, rust)
    conn.send("bye")


def main():
    mode = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    addr = ("127.0.0.1", port)
    try:
        if mode.startswith("server-"):
            authkey = None if mode == "server-md5" else KEY
            lst = Listener(addr, family="AF_INET", authkey=authkey)
            print("PORT", lst.address[1], flush=True)
            if mode == "server-plan":
                exchange(lst.accept())
            elif mode == "server-large":
                large(lst.accept())
            elif mode == "server-badkey":
                try:
                    lst.accept()
                except AuthenticationError as e:
                    print("AUTHFAIL", e, flush=True)
                    return 0
                print("UNEXPECTED: auth succeeded", flush=True)
                return 1
            elif mode == "server-md5":
                c = lst.accept()  # modern protocol, but md5 digest chosen by the server
                connection.deliver_challenge(c, KEY, digest_name="md5")
                connection.answer_challenge(c, KEY)
                c.send("md5-ok")
                assert c.recv() == "md5-ok"
                c = lst.accept()  # legacy <= 3.11 server: 20-byte unprefixed challenge
                msg = os.urandom(20)
                c.send_bytes(b"#CHALLENGE#" + msg)
                resp = c.recv_bytes(256)
                good = resp == hmac.new(KEY, msg, "md5").digest()
                c.send_bytes(b"#WELCOME#" if good else b"#FAILURE#")
                assert good, f"legacy response {resp!r}"
                connection.answer_challenge(c, KEY)
                c.send("legacy-ok")
                assert c.recv() == "legacy-ok"
        elif mode == "client-plan":
            exchange(Client(addr, family="AF_INET", authkey=KEY))
        elif mode == "client-badkey":
            try:
                Client(addr, family="AF_INET", authkey=b"wrong")
            except AuthenticationError as e:
                print("AUTHFAIL", e, flush=True)
                return 0
            print("UNEXPECTED: auth succeeded", flush=True)
            return 1
        elif mode == "client-legacy":
            c = Client(addr, family="AF_INET")  # no authkey: do the legacy handshake by hand
            m = c.recv_bytes(256)
            assert m.startswith(b"#CHALLENGE#")
            c.send_bytes(hmac.new(KEY, m[len(b"#CHALLENGE#"):], "md5").digest())  # raw 16 bytes
            assert c.recv_bytes(256) == b"#WELCOME#"
            msg = os.urandom(20)
            c.send_bytes(b"#CHALLENGE#" + msg)
            ok = c.recv_bytes(256) == hmac.new(KEY, msg, "md5").digest()
            c.send_bytes(b"#WELCOME#" if ok else b"#FAILURE#")
            assert ok
            c.send({"legacy": np.float64(1.0)})
            assert c.recv() == "legacy-ok"
        else:
            print("unknown mode", mode)
            return 2
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
        return 1
    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
