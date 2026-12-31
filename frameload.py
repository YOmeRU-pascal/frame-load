"""Compare frame times at equal scene load instead of by average FPS.

  python frameload.py extract game.log -o data/s1.csv
  python frameload.py fit data/s1.csv --svg docs/s1.svg
  python frameload.py compare data/s1.csv data/s2.csv
"""
import argparse
import csv
import glob
import re
import sys
from datetime import datetime

import numpy as np

LINE = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z.*? fps, ([\d.]+) ms/frame.*?, ([\d.]+) draws/frame")
ANSI = re.compile(r"\x1b\[[\d;]*m")
MIN_PER_BIN = 8  # fewer samples than this say little about a median


def extract(lines):
    """Log lines -> rows of (seconds since the first sample, draws, frame ms)."""
    rows, start = [], None
    for line in lines:
        m = LINE.search(ANSI.sub("", line))
        if not m:
            continue
        t = datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S.%f")
        start = start or t
        rows.append(((t - start).total_seconds(), float(m[3]), float(m[2])))
    return np.array(rows).reshape(-1, 3)


def load(path, min_draws):
    """Rows of a CSV. Samples under min_draws are menus and loading screens."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, usecols=(0, 1, 2))
    if (np.diff(a[:, 0]) <= 0).any():
        sys.exit(f"{path}: t_s must increase from row to row")
    return a[np.isfinite(a).all(axis=1) & (a[:, 1] >= min_draws) & (a[:, 2] > 0)]


def fit(a):
    """Least squares frame_ms = base + slope * draws. Returns base, slope, R2."""
    slope, fixed = np.polyfit(a[:, 1], a[:, 2], 1)
    left = a[:, 2] - (fixed + slope * a[:, 1])
    spread = a[:, 2].var()
    return fixed, slope, 1 - left.var() / spread if spread else np.nan


def fps(a):
    """Rows cover equal stretches of time, so frames / time is the plain mean of their FPS."""
    return (1000 / a[:, 2]).mean()


def medians(a, edges):
    bins = np.digitize(a[:, 1], edges)
    return {b: (np.median(a[bins == b, 2]), int((bins == b).sum())) for b in np.unique(bins)}


def whole_blocks(a, block):
    """Starts of blocks without a pause inside."""
    step = np.diff(a[:, 0])
    pauses = np.concatenate([[0], np.cumsum(step > 2 * np.median(step))])
    return np.flatnonzero(pauses[block - 1:] == pauses[: len(a) - block + 1])


def resample(a, block, rng):
    """Moving-block bootstrap: neighbouring samples are correlated, so keep them together."""
    starts = rng.choice(whole_blocks(a, block), size=-(-len(a) // block))
    return a[(starts[:, None] + np.arange(block)).ravel()[: len(a)]]


def compare(a, b, width=1000, block=12, rounds=2000, seed=0):
    """Median difference B - A in ms, averaged over the load bins both runs cover."""
    edges = np.arange(0, max(a[:, 1].max(), b[:, 1].max()) + width, width)
    ma, mb = medians(a, edges), medians(b, edges)
    shared = [k for k in ma if k in mb and min(ma[k][1], mb[k][1]) >= MIN_PER_BIN]
    if not shared:
        return None

    def gap(x, y):
        mx, my = medians(x, edges), medians(y, edges)
        both = [k for k in shared if k in mx and k in my]
        return np.mean([my[k][0] - mx[k][0] for k in both]) if len(both) == len(shared) else np.nan

    rng = np.random.default_rng(seed)
    lost = 1
    if all(len(x) >= 5 * block and len(whole_blocks(x, block)) >= 5 * block for x in (a, b)):  # few long blocks repeat the same data and look too certain
        draws = np.array([gap(resample(a, block, rng), resample(b, block, rng)) for _ in range(rounds)])
        lost = np.isnan(draws).mean()
    in_shared = lambda x: np.isin(np.digitize(x[:, 1], edges), shared).mean()
    return {
        "bins": [(int(edges[k - 1]), ma[k], mb[k]) for k in shared],
        "gap_ms": gap(a, b),
        "ci": tuple(np.nanpercentile(draws, [2.5, 97.5])) if lost < 0.1 else None,
        "covered": (in_shared(a), in_shared(b)),
    }


def svg(a, path, title):
    """Scatter plot with the fitted line, written by hand to avoid a plotting dependency."""
    fixed, slope, r2 = fit(a)
    w, h, left, bottom = 720, 400, 60, 50
    xmax, ymax = a[:, 1].max() * 1.05, np.percentile(a[:, 2], 99.5) * 1.15
    x = lambda v: left + v / xmax * (w - left - 20)
    y = lambda v: h - bottom - v / ymax * (h - bottom - 40)
    shown = a[a[:, 2] <= ymax]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="12">',
           f'<rect width="{w}" height="{h}" fill="#fff"/><text x="{left}" y="24" font-size="15">{title}</text>']
    for v in range(0, int(ymax), 10):
        out.append(f'<path d="M{left} {y(v):.1f}H{w - 20}" stroke="#e4e4e4"/><text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#555">{v}</text>')
    for v in range(0, int(xmax), 2000):
        out.append(f'<text x="{x(v):.1f}" y="{h - bottom + 18}" text-anchor="middle" fill="#555">{v}</text>')
    out += [f'<circle cx="{x(d):.1f}" cy="{y(ms):.1f}" r="2.5" fill="#2a6fbb" fill-opacity=".45"/>' for _, d, ms in shown]
    lo, hi = a[:, 1].min(), a[:, 1].max()
    out.append(f'<path d="M{x(lo):.1f} {y(fixed + slope * lo):.1f}L{x(hi):.1f} {y(fixed + slope * hi):.1f}" stroke="#c0392b" stroke-width="2"/>')
    out.append(f'<text x="{w - 24}" y="{h - bottom - 12}" text-anchor="end" fill="#c0392b">ms = {fixed:.1f} + {slope * 1000:.2f} per 1000 draws, R² = {r2:.2f}, n = {len(a)}, {len(a) - len(shown)} above the frame</text>')
    out.append(f'<text x="{w / 2}" y="{h - 10}" text-anchor="middle">draws per frame</text><text transform="translate(16 {h / 2}) rotate(-90)" text-anchor="middle">frame time (ms)</text></svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("extract"); e.add_argument("log"); e.add_argument("-o", required=True)
    f = s.add_parser("fit"); f.add_argument("csv", nargs="+"); f.add_argument("--svg")
    c = s.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    c.add_argument("--width", type=int, default=1000, help="load bin width in draws")
    c.add_argument("--block", type=int, default=12, help="bootstrap block length in samples")
    for q in (f, c):
        q.add_argument("--min-draws", type=float, default=1000, help="drop menus and loading screens")
    o = p.parse_args()

    if o.cmd == "compare" and (o.width < 1 or o.block < 2):
        p.error("--width must be at least 1 and --block at least 2")
    if o.cmd == "fit" and o.svg and len(o.csv) > 1:
        p.error("--svg takes one session")

    if o.cmd == "extract":
        with open(o.log, encoding="utf-8", errors="replace") as f:
            rows = extract(f)
        if not len(rows):
            sys.exit("no frame-time lines found")
        with open(o.o, "w", newline="") as f:
            csv.writer(f).writerows([("t_s", "draws", "frame_ms"), *((round(t, 1), d, ms) for t, d, ms in rows)])
        print(len(rows), "samples")
    elif o.cmd == "fit":
        print(f"{'session':<14}{'n':>6}{'avg FPS':>9}{'median draws':>14}{'ms at 0':>10}{'us/draw':>9}{'R2':>6}")
        for path in [p for pattern in o.csv for p in sorted(glob.glob(pattern)) or [pattern]]:  # cmd.exe does not expand *
            a = load(path, o.min_draws)
            if len(a) < 3 or np.ptp(a[:, 1]) == 0:
                sys.exit(f"{path}: not enough samples to fit a line")
            k, m, r = fit(a)
            print(f"{path.replace(chr(92), '/').split('/')[-1]:<14}{len(a):>6}{fps(a):>9.1f}{np.median(a[:, 1]):>14.0f}{k:>10.1f}{m * 1000:>9.2f}{r:>6.2f}")
            if o.svg:
                svg(a, o.svg, "Frame time against scene load, one session")
    else:
        a, b = load(o.a, o.min_draws), load(o.b, o.min_draws)
        if not len(a) or not len(b):
            sys.exit("a run has no samples above --min-draws")
        r = compare(a, b, o.width, o.block)
        for name, f in [("average FPS", fps), ("median frame ms", lambda x: np.median(x[:, 2])), ("median draws", lambda x: np.median(x[:, 1]))]:
            print(f"{name}: A {f(a):.1f}, B {f(b):.1f} (B - A = {f(b) - f(a):+.1f})")
        if not r:
            sys.exit(f"no load bin has {MIN_PER_BIN} samples from both runs, so they cannot be compared")
        for lo, (x, nx), (y, ny) in r["bins"]:
            print(f"  {lo:>6}-{lo + o.width:<6} draws: A {x:6.1f} ms (n={nx}), B {y:6.1f} ms (n={ny}), B - A {y - x:+.1f}")
        ci = "not reliable, too little data for this block length" if r["ci"] is None else "{:+.1f} to {:+.1f}".format(*r["ci"])
        print(f"at equal load: B - A = {r['gap_ms']:+.1f} ms (95% block bootstrap: {ci})")
        print("samples inside the shared bins: A {:.0%}, B {:.0%}".format(*r["covered"]))


if __name__ == "__main__":
    main()
