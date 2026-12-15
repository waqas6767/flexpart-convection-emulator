#!/usr/bin/env python3
"""Download only the GFS fields FLEXPART reads, using the archive's .idx index.

Usage:  python3 gfs_subset_download.py <file URL> <output file>

The fields are those matched in FLEXPART 11's readwind_gfs (windfields_mod.f90):
  on pressure levels >= 1 hPa : TMP UGRD VGRD VVEL RH CLMR (CLWMR before the late-2022 GFS upgrade)
  above ground (all heights)  : TMP RH UGRD VGRD  (FLEXPART reads the last one)
  0.995 sigma level           : TMP UGRD VGRD
  surface                     : PRES HGT WEASD HPBL PRATE CPRAT LAND (+TMP, cheap)
  mean sea level              : PRMSL
Each GRIB message is self-contained, so the selected byte ranges are simply
concatenated. The file is written as <output>.part and renamed when complete.
"""
import re, sys, time, os, urllib.request

KEEP = [
    r"^(TMP|UGRD|VGRD|VVEL|RH|CLMR|CLWMR):[1-9][0-9]* mb$",   # integer hPa levels only (drops 0.01-0.7 mb)
    r"^(TMP|UGRD|VGRD|RH):[0-9]+ m above ground$",     # all heights: FLEXPART does not check the height
    r"^(TMP|UGRD|VGRD):[0-9.]+ sigma level$",
    r"^(PRES|HGT|WEASD|HPBL|PRATE|CPRAT|LAND|TMP):surface$",
    r"^PRMSL:mean sea level$",
]
KEEP = [re.compile(k) for k in KEEP]


def fetch(url, start=None, end=None, tries=5, timeout=60):
    """GET url (optionally bytes start..end inclusive) with retries."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url)
            if start is not None:
                req.add_header("Range", f"bytes={start}-{'' if end is None else end}")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"    retry {k + 1} ({e.__class__.__name__})", flush=True)
            time.sleep(10 * (k + 1))


def select(idx_text):
    """Return merged (start, end) byte ranges (end None = to EOF), and counts."""
    rows = []
    for line in idx_text.strip().splitlines():
        p = line.split(":")
        if len(p) < 6:
            continue
        rows.append((int(p[1]), f"{p[3]}:{p[4]}"))
    sel = []
    for i, (off, key) in enumerate(rows):
        if any(k.match(key) for k in KEEP):
            end = rows[i + 1][0] - 1 if i + 1 < len(rows) else None
            sel.append([off, end])
    merged = []
    for s, e in sel:                       # join neighbouring messages into one request
        if merged and merged[-1][1] is not None and merged[-1][1] + 1 == s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged, len(sel), len(rows)


def main():
    url, out = sys.argv[1], sys.argv[2]
    idx = fetch(url + ".idx").decode()
    ranges, nsel, nall = select(idx)
    if nsel == 0:
        sys.exit("No fields matched - index format unexpected")
    part = out + ".part"
    nbytes = 0
    with open(part, "wb") as f:
        for s, e in ranges:
            data = fetch(url, s, e)
            if e is not None and len(data) != e - s + 1:
                sys.exit(f"Short read for bytes {s}-{e}")
            f.write(data)
            nbytes += len(data)
    os.replace(part, out)
    print(f"    {os.path.basename(out)}: {nsel}/{nall} fields, {nbytes / 1e6:.1f} MB "
          f"in {len(ranges)} requests", flush=True)


if __name__ == "__main__":
    main()
