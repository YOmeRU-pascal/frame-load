# frame-load

**Two runs of the same program: 26.0 FPS and 22.1 FPS. Did it get slower?** The second run also had about 50% more to draw. Compared at the same draw counts, most of the gap is gone.

This is a small Python tool (NumPy only) that compares frame times at *equal scene load*, plus the 18 measured sessions behind it.

*Türkçe: İki oturumu ortalama FPS yerine eşit sahne yükünde karşılaştıran küçük bir Python aracı ve gerçek ölçümler. Örnekte ortalama FPS "yavaşladı" diyor; aynı çizim sayısında bakınca farkın çoğu kayboluyor.*

## The example

```sh
python frameload.py compare data/s06.csv data/s07.csv
```

| | A (`s06`) | B (`s07`) | B − A |
|---|---:|---:|---:|
| Average FPS | 26.0 | 22.1 | −3.9 |
| Median draws per frame | 4340 | 6440 | +2100 |
| Median frame time, all samples | 37.8 ms | 46.1 ms | **+8.3 ms** |
| **At equal load** (mean of the median gaps per bin) | | | **+1.3 ms** (95% interval −0.1 to +2.2) |

The shared bins cover 98% of A and 89% of B.

What remains is small, and its interval reaches zero: overall, these two runs cannot be told apart with confidence. The heaviest bin differs more (+4.5 ms at 8000–9000 draws), so it is the place to look next.

It works the other way too. `s04` and `s05` average 19.3 and 27.1 FPS. Their load also differs, but B is still 7.8 ms faster at equal load (−9.4 to −6.3), so draw count does not explain that gap.

These two pairs were chosen because they show both outcomes. All 18 sessions with at least 100 usable samples are in `data/`, so you can try any pair.

![Frame time against draws per frame in session s07](docs/s07.svg)

## Method

1. Drop samples under 1000 draws (menus, loading screens).
2. Sort both runs into the same 1000-draw bins. Keep bins where both have at least 8 samples, and report how much data that covers.
3. Take the median frame time in each bin, then average the differences. Medians keep single stalls from deciding the result.
4. Get the interval from a moving-block bootstrap. Neighbouring samples are correlated, and resampling them one by one makes the interval too narrow; a synthetic test shows an example. Blocks do not cross pauses, and no interval is given when there is too little data.

Rows cover equal stretches of time, so average FPS is the plain mean of their FPS. If your rows are single frames instead, use `1000 / mean(ms)`.

Settings matter a little. For the example, bins of 500 draws give +1.5 ms (0.0 to +2.1). Blocks of 6 samples give an interval of +0.3 to +2.2, and blocks of 24 give −0.6 to +2.1. The estimate stays small; whether it differs from zero depends on the choice.

## What the data does and does not say

- **One line does not fit every session.** `python frameload.py fit data/*.csv` gives R² from 0.10 to 0.86 and 2.2 to 5.7 µs per draw. Frame time goes with draw count, but not only with draw count.
- **These are observations, not a controlled experiment.** Software and settings changed between sessions, and scenes were not repeated. The tool shows how much of a gap goes with load; it does not say what caused the rest.
- Equal draw count is not an equal scene. Draws can differ in cost, and load can still differ a little inside a bin.
- The interval covers variation inside the two sessions, not between sessions.
- Medians hide stutter. Look at that separately.
- One machine: GTX 1080, Ryzen 5 5600, 16 GB RAM, Windows 10. The program is a D3D12 title running through a compatibility layer. Each row is that layer's own average over about 5 seconds.

## Use your own data

A CSV with `t_s,draws,frame_ms` is enough: in time order, one row per equal stretch of time. `extract` reads the log format of my setup; change the `LINE` pattern for yours.

```sh
pip install numpy
python frameload.py fit data/s07.csv --svg plot.svg
python -m unittest        # synthetic runs with known differences
```

## How it was made

I ran the sessions on my own computer and needed a fair way to judge changes. Most of the code and text was written by AI models under my direction. Every number here comes from running this script on the files in `data/`.

MIT licence.
