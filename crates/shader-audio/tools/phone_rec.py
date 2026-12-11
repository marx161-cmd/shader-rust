import mmap, os, re, struct, subprocess, sys, time, json, numpy as np
def session():
    o = subprocess.run(["dumpsys", "media_session"], capture_output=True, text=True).stdout
    best = None
    for blk in re.split(r"\n(?=    \S+ com\.)", o):
        m = re.search(r"state=PlaybackState \{state=PLAYING\(3\), position=(\d+).*?speed=([\d.]+), updated=(\d+)", blk); d = re.search(r"description=(.*)", blk)
        if m and d: best = dict(pos_ms=int(m[1]), speed=float(m[2]), updated_ms=int(m[3]), desc=d[1].strip(), boot_ms=time.clock_gettime(time.CLOCK_BOOTTIME) * 1000)
    return best
dur = float(sys.argv[1]); s0 = session()
p="/data/data/com.termux.jdsp/files/bands.bin"; fd=os.open(p,os.O_RDONLY); n=os.fstat(fd).st_size; mm=mmap.mmap(fd,n,prot=mmap.PROT_READ)
u=lambda o: struct.unpack_from("<I",mm,o)[0]; ring=u(444); RO=464; out=[]; last=u(440); t0=time.monotonic(); lost=0
while time.monotonic()-t0<dur:
    seq=u(440)
    if seq-last>ring-2: lost+=seq-last-(ring-2); last=seq-(ring-2)
    for k in range(last+1,seq+1):
        out.append(np.concatenate([[k,time.clock_gettime(time.CLOCK_BOOTTIME)],np.frombuffer(mm[RO+(k%ring)*432:RO+(k%ring)*432+432],"<f4")]))
    last=seq; time.sleep(0.004)
a=np.array(out); np.save(os.path.expanduser("~/bands_rec.npy"),a)
s0["song_pos_at_first_frame_s"] = (s0["pos_ms"] + (a[0,1]*1000 - s0["updated_ms"]) * s0["speed"]) / 1000 if s0 else None
s0 = s0 or {}; s0.update(frames=len(a), lost=lost); print(json.dumps(s0))
