#!/usr/bin/env python3
"""genre_export.py -- the music hub's GENRE SIDE FILES (2026-11-25; reader: crates/music-hub/src/genre.rs).

For every v2 pack (~/.local/share/shader-backdrop/features_v2/<stem>.npz) whose song has a genre run
(~/stems-work/derived/<song_id>/genre.npz, analysis/derive/derive_genre.py) write
    ~/.local/share/shader-backdrop/genre_v1/<stem>.gnr      the strongest K=12 styles per time step
    ~/.local/share/shader-backdrop/genre_v1/labels.json     the 400 style names, once ({"classes": [...]})
so the hub reads a song's genre reading without numpy.

PACK <-> GENRE LINK: the pack's provenance_json "song_id" (= sha1(realpath(original file))[:16], the derive id;
checked 2026-11-25: equal to id_of(provenance "source") on every sampled pack).
TIMELINE: the genre run is on the ORIGINAL MIX (original-file seconds); every pack time is original-file seconds too
(l4/pack.py: stem layers are shifted by -late_s there, mix layers are not). So offset_s = 0; late_s plays no part.
Checked 2026-11-25 on 12 songs (6 with late_s 25 ms): genre novelty vs the pack's loud60_shortterm change, pooled best
lag -0.05 s (genre grid ~1 s); patch count x hop matches the pack duration within 1 s.

FORMAT (little-endian), version 1:
   0  "GNR1"
   4  u16 version (1)          6  u16 K (12)
   8  u32 n time steps        12  f32 hop_s (0.992)      16  f32 patch_s (2.048)
  20  f32 offset_s: step k covers pack seconds [offset_s + k*hop_s, offset_s + k*hop_s + patch_s] (0 here)
  24  u16 n_labels (400)      26  u16 flags (bit 0 = body zlib-compressed)
  28  u32 body bytes as stored
  32  body (after inflating): style index u16[n*K], then score u8[n*K]; row k = step k, strongest first.
      score = the tagger's style probability x255 (as in genre.npz probs_u8); index into labels.json "classes".

SAFE TO RE-RUN: only new / changed songs are written (index file genre_v1/.index.json: pack stem -> pack mtime+size,
song_id, genre.npz mtime). Files are written to a temp name and renamed. Never deletes anything.
    python3 genre_export.py [--workers 4] [--limit N] [--stems FILE] [--out DIR] [--check N]
Run it niced and scoped (the hub README has the line)."""
import argparse, json, os, struct, sys, time, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

PACKS = os.path.expanduser("~/.local/share/shader-backdrop/features_v2")
DERIVED = os.path.expanduser("~/stems-work/derived")
LABELS = os.path.expanduser("~/stems-work/genre_labels.json")
OUT = os.path.expanduser("~/.local/share/shader-backdrop/genre_v1")
K = 12
VER = 1


def member(path, name):
    with zipfile.ZipFile(path) as z:
        with z.open(name + ".npy") as fh:
            return np.lib.format.read_array(fh)


def song_id(pack):
    p = json.loads(bytes(member(pack, "provenance_json")).decode())
    return p.get("song_id")


def encode(probs_u8, hop_s, patch_s, offset_s=0.0):
    p = np.asarray(probs_u8, dtype=np.uint8)
    n, nl = p.shape
    k = min(K, nl)
    # strongest first; ties broken by the lower index (stable)
    idx = np.argsort(-p.astype(np.int16), axis=1, kind="stable")[:, :k].astype("<u2")
    sc = np.take_along_axis(p, idx.astype(np.int64), axis=1).astype(np.uint8)
    body = idx.tobytes() + sc.tobytes()
    z = zlib.compress(body, 9)
    flags, stored = (1, z) if len(z) < len(body) else (0, body)
    hdr = b"GNR1" + struct.pack("<HHIfffHHI", VER, k, n, hop_s, patch_s, offset_s, nl, flags, len(stored))
    assert len(hdr) == 32
    return hdr + stored


def decode(b):
    """(hop_s, patch_s, offset_s, idx (n,K), score (n,K)) -- the same reading the hub does"""
    assert b[:4] == b"GNR1"
    ver, k, n, hop, ps, off, nl, flags, blen = struct.unpack("<HHIfffHHI", b[4:32])
    body = b[32:32 + blen]
    if flags & 1:
        body = zlib.decompress(body)
    idx = np.frombuffer(body[:n * k * 2], dtype="<u2").reshape(n, k)
    sc = np.frombuffer(body[n * k * 2:n * k * 3], dtype=np.uint8).reshape(n, k)
    return hop, ps, off, idx, sc


def one(job):
    stem, sid, gpath, out = job
    try:
        g = np.load(gpath)
        if str(g["timeline"]) != "mix":
            return stem, None, "genre.npz timeline is not 'mix'"
        b = encode(g["probs_u8"], float(g["hop_s"]), float(g["patch_s"]), 0.0)
        dst = os.path.join(out, stem + ".gnr")
        tmp = os.path.join(out, ".%s.tmp%d" % (stem, os.getpid()))
        with open(tmp, "wb") as f:
            f.write(b)
        os.replace(tmp, dst)
        return stem, len(b), None
    except Exception as e:                       # one bad file never stops the run
        return stem, None, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stems", help="file with pack stems (one per line) to consider; default all packs")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", type=int, default=0, help="after writing, re-read N side files and compare to genre.npz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    # labels once
    classes = json.load(open(LABELS))["classes"]
    lab = os.path.join(a.out, "labels.json")
    want = {"classes": classes, "about": "style names of the genre side files (*.gnr); index = position. "
            "Source: Essentia genre_discogs400-discogs-effnet-1 ('Genre---Style'). Reader: music-hub genre.rs."}
    if not os.path.exists(lab) or json.load(open(lab)).get("classes") != classes:
        tmp = lab + ".tmp"
        json.dump(want, open(tmp, "w"), indent=0)
        os.replace(tmp, lab)
    idx_path = os.path.join(a.out, ".index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    if a.stems:
        stems = [l.strip() for l in open(a.stems) if l.strip()]
    else:
        stems = sorted(f[:-4] for f in os.listdir(PACKS) if f.endswith(".npz"))
    jobs, no_id, no_genre, fresh = [], 0, 0, 0
    for st in stems:
        pk = os.path.join(PACKS, st + ".npz")
        try:
            ps = os.stat(pk)
        except OSError:
            continue
        e = index.get(st)
        if not e or e.get("pack_mtime") != ps.st_mtime or e.get("pack_size") != ps.st_size:
            try:
                sid = song_id(pk)
            except Exception:
                sid = None
            e = {"pack_mtime": ps.st_mtime, "pack_size": ps.st_size, "song_id": sid}
            index[st] = e
        sid = e.get("song_id")
        if not sid:
            no_id += 1
            continue
        gp = os.path.join(DERIVED, sid, "genre.npz")
        try:
            gm = os.stat(gp).st_mtime
        except OSError:
            no_genre += 1
            continue
        if e.get("genre_mtime") == gm and e.get("ver") == VER and os.path.exists(os.path.join(a.out, st + ".gnr")):
            fresh += 1
            continue
        e["_gm"] = gm
        jobs.append((st, sid, gp, a.out))
        if a.limit and len(jobs) >= a.limit:
            break
    print(f"{len(stems)} packs: {fresh} up to date, {len(jobs)} to write, {no_genre} without genre.npz yet, {no_id} without song_id "
          f"({time.time() - t0:.1f} s)", flush=True)
    wrote, bad, size = 0, 0, 0
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, 4))) as ex:
        for k, (st, n, errm) in enumerate(ex.map(one, jobs, chunksize=16)):
            e = index[st]
            gm = e.pop("_gm", None)
            if errm:
                bad += 1
                print(f"FAIL {st}: {errm}", flush=True)
                continue
            e["genre_mtime"], e["ver"] = gm, VER
            wrote += 1
            size += n
            if wrote % 1000 == 0:
                print(f"  {wrote} written", flush=True)
                json.dump(index, open(idx_path + ".tmp", "w"))
                os.replace(idx_path + ".tmp", idx_path)
    for e in index.values():
        e.pop("_gm", None)
    json.dump(index, open(idx_path + ".tmp", "w"))
    os.replace(idx_path + ".tmp", idx_path)
    total = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.endswith(".gnr"))
    count = sum(1 for f in os.listdir(a.out) if f.endswith(".gnr"))
    print(f"wrote {wrote} ({size / 1e6:.1f} MB), failed {bad}; side files now {count}, {total / 1e6:.1f} MB "
          f"({time.time() - t0:.0f} s)", flush=True)
    if a.check:
        import random
        have = [s for s in stems if os.path.exists(os.path.join(a.out, s + ".gnr"))]
        random.seed(0)
        for st in random.sample(have, min(a.check, len(have))):
            hop, ps, off, idx, sc = decode(open(os.path.join(a.out, st + ".gnr"), "rb").read())
            g = np.load(os.path.join(DERIVED, index[st]["song_id"], "genre.npz"))["probs_u8"]
            ok = np.array_equal(np.take_along_axis(g, idx.astype(np.int64), 1), sc) and \
                 np.array_equal(np.sort(g, 1)[:, ::-1][:, :K], sc)
            print(f"check {st[:50]}: {'OK' if ok else 'MISMATCH'} n={len(sc)} hop={hop:.3f}")


if __name__ == "__main__":
    sys.exit(main())
