"""make_rows.py <out dir> -- MDB-Drums band rows (shader-backdrop livefallback data, ~/stems-work/livefallback/rows),
108 bands, thinned to 60 rows per second (the latest row of each slot), as raw little-endian f32 files."""
import glob, os, sys
import numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for p in sorted(glob.glob(os.path.expanduser("~/stems-work/livefallback/rows/*.npz"))):
    z = np.load(p); rows = z["rows"][:, :108]; rate = float(z["rate"])
    n = int(len(rows) / rate * 60.0); ed = (np.arange(n + 1) * rate / 60.0).astype(int)
    rows[np.minimum(ed[1:] - 1, len(rows) - 1)].astype("<f4").tofile(os.path.join(out, os.path.basename(p)[:-4] + ".f32"))
