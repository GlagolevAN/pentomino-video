# pentomino-video

Recreate a black-and-white video as **white pentomino figures on black**, with
visible space between the figures and a frame-to-frame behaviour where most
figures stay put and only the ones the picture moved are rearranged.

Built for one clip — *Bad Apple!!* (640×480, 30 fps, 3:39) — but the pipeline is
generic: any grayscale video works.

The source video is not committed and its link is not stored in this repo.
`scripts/download.sh` fetches it, but you have to supply the page yourself:

```bash
URL='...' ./scripts/download.sh
```

## Results

Output is 1280×960 (2× the source), 30 fps, 6573 frames, exactly matching the
source frame count.

| variant | grid | pieces/frame | moved/frame | moved p95 | IoU | size |
|---|---|---|---|---|---|---|
| **`keep` seam 3, tilt 85%, audio** (default) | 80×60 | 413.2 | 7.5% | 14.4% | 0.906 | 41.2 MB |
| `keep` seam 3, tilt 40%, audio | 64×48 | 264.1 | 7.4% | 14.3% | 0.897 | 27.1 MB |
| `keep` seam 3, no tilt | 64×48 | 264.1 | 7.4% | 14.3% | 0.897 | 15.0 MB |
| `auto` seam 3 | 40×30 | 54.5 | 8.4% | 18.2% | 0.838 | 11.7 MB |
| `keep` seam 3 | 40×30 | 101.1 | 7.2% | 13.4% | 0.870 | 16.8 MB |
| `auto` seam 10 | 40×30 | 54.5 | 8.4% | 18.2% | 0.838 | 4.3 MB |
| `keep` seam 10 | 40×30 | 101.1 | 7.2% | 13.4% | 0.870 | 4.9 MB |

* **`moved`** is the share of figures that existed in the previous frame and had
  to leave in this one. That is the number the "most figures stay put"
  requirement is about, so it is measured directly rather than assumed.
* The default muxes the source's own audio track (`--audio source`). For the
  64×48 variant that same render is 21.7 MB silent and 27.1 MB with audio
  (AAC 192 kbps).
* Tilt does not change the layout at all: the two 64×48 rows with and without
  tilt have identical piece counts, churn and IoU, and differ only in the render
  (27.1 MB vs 15.0 MB, because tilted edges cost more bits). The 80×60 rows are a
  finer grid, not just a tilt change.
* `seam` changes only the render as well, so the two seam variants of the same
  polarity are pixel-identical in coverage.

`auto` and `keep` are the two readings of the source, explained under
[Polarity](#6-polarity). Look at `out/compare_*.mp4` (source left, render right)
and `out/sheet_*.png` (12 frames tiled).

## Install

```bash
python3 -m pip install -r requirements.txt     # numpy, opencv-python-headless
```

`ffmpeg` must be on `PATH`. Note that **this repo does not use OpenCV's video
I/O**: the build on the target box is compiled with `FFMPEG: NO`, so
`cv2.VideoCapture` cannot open anything. `pentomino/video.py` drives the
`ffmpeg` binary over pipes instead; cv2 is only used for `resize`, `erode`,
`warpAffine` and `connectedComponents`.

## Usage

```bash
./scripts/download.sh                                   # -> data/source.mp4

python3 -m pentomino.cli analyze --src data/source.mp4
python3 -m pentomino.cli preview --src data/source.mp4 \
    --frames 60,300,900,1800,3000,4200,5400 \
    --seam 3,10 --polarity keep,auto --out out/preview

python3 -m pentomino.cli render --src data/source.mp4 \
    --out out/badapple.mp4 --seam 3 --polarity keep \
    --metrics out/metrics.csv --report out/report.json
```

Defaults are the chosen look: `--cell 16`, `--seam 3`, `--polarity keep`,
`--budget 1000`, `--rot 0.85 --rot-range 20`, `--audio source`. A full render
takes ~145 s.

`--audio` takes `source` (mux the input's own track, the default and a no-op if
the input is silent), `none`, or a path to any audio file. The audio is encoded
to AAC 192 kbps and cut with `-shortest`, because the raw-video pipe and the
audio track can disagree by a few milliseconds.

`render` accepts `--start` / `--end` (frame numbers, `--end 0` means "to the
end") for excerpts. `preview` solves each requested frame independently, so it
shows the look without needing the temporal pass.

## How it works

### 1. Demand field

Each frame is downsampled to a coarse grid (80×60 cells at 16 px per cell).
Cell `(y, x)` of the demand field `D` says how much white ink belongs there, in
`[0, 1]`. Everything downstream only ever sees this grid, which is what makes
the search cheap and — more importantly — makes it stable: sub-cell jitter in
the source cannot move a piece. A per-frame percentile stretch and a gamma of
1.4 push the field toward binary; an EMA (`alpha 0.6`) smooths it in time.

### 2. Gain of a piece is exact, and it protects dark contours

Minimising `0.5 * sum (D - C)^2` where `C` is coverage (1 or 0, cells covered at
most once). Adding a piece flips five cells from 0 to 1, so the change is exactly

```latex
\Delta = 2.5 - \sum_{c \in P} D(c)
```

and the gain is `sum(D) - 2.5`. No hand-tuned dark penalty is needed: a piece
must average better than half-white over its cells, so a piece straddling a thin
black contour scores negative and is never placed. That is what keeps faces and
hair — the entire visual vocabulary of this clip — from being eaten.

### 3. Anchor-first placement, not global-max

Global-max matching pursuit was the obvious choice and it was wrong. On a dense
region every placement ties at the same score, so the order degenerates into
random sequential adsorption, which saturates near 60% and leaves a third of the
white area as single-cell static (measured IoU 0.80). Ties also made `argmax`
pick one orientation every time — 147 of 163 pieces were the same `F`.

Instead, take the **topmost-leftmost bright cell that is still uncovered** and
choose the best piece *that covers that cell*. No coverable cell is skipped, so
dense regions stay dense, and the choice among the candidates anchored there is
still free, so all twelve shapes appear. A deterministic `1e-3` jitter breaks
exact ties without ever overriding a real difference in gain.

### 4. The gap is a render property

The layout tiles tightly — pieces may share a cell border and never overlap. The
visible gap comes from eroding each piece's rasterised union by `seam` pixels
before stamping it down. Eroding the union (not the individual cells) keeps
interior cell boundaries merged while every boundary between two *different*
pieces opens by `2 * seam` px, and the seam is a single number.

Gotcha worth recording: `cv2.erode` uses `morphologyDefaultBorderValue()`, i.e.
`+inf`, so **an object touching the image border is not eroded at all**. Pieces
fill their bounding box, so without padding first the seam silently does not
exist and neighbouring pieces merge. `render.py` pads by `seam` before eroding
and crops afterwards.

### 5. Tilt

Most figures are rendered at a small angle (`--rot 0.85`, `--rot-range 20`). Two
details make this work:

**The angle comes from a hash of the piece's identity and position, not from an
RNG.** A piece that is dropped and re-created in the same place therefore gets
the same angle, so the churn budget cannot make the mosaic flicker. Only newly
placed pieces are decorated; survivors keep the angle they were born with.

**The rotated raster is clipped to the piece's own cells, inset by 2 px.** This
is the only cheap thing that actually guarantees separation, because every other
piece is at least `seam` px inside its own cells and cell sets are disjoint.

Two obvious alternatives are wrong, and both were measured:

* Fitting the rotated bitmap inside its axis-aligned bounding box is not enough —
  adjacent pieces interlock through the notches *inside* each other's bboxes, so
  a bbox-safe tilt still closes gaps the unrotated layout left open: 480 pieces
  rendered as 364 blobs.
* Shrinking the rotated shape until it fits inside its *eroded* footprint costs
  ~90% of the area (mean scale 0.28): the eroded skeleton of a pentomino is far
  too thin to contain a rotated copy of itself.

Clipping costs ~16% of the area on average at ±20°, which reads as "some figures
are a bit smaller and tilted". Verified on a real frame: axis-aligned edge energy
drops from 0.85 (no tilt) to 0.72, with the difference appearing in the diagonal
bins.

### 6. Temporal behaviour: a token bucket, not a percentage

Every existing piece is scored by how white its own five cells still are; pieces
below `keep_fit` may leave, but only as fast as a change budget allows. The
budget refills at `churn * budget` per frame and accumulates up to one full
set's worth, so `moved` stays around 7% per frame regardless of how violent the
source is. When survival collapses (under 45% of pieces still fit), the refill
rate jumps to `burst` so a scene change resolves in a few frames instead of half
a second.

The budget is tied to the *piece budget*, not the current piece count. A
percentage of the current count starves small sets: with one piece on screen
`round(0.06 * 1)` is 1, so every frame dropped the only piece and re-added one,
and the set could never grow. An absolute count is just as wrong in the other
direction — with 13 pieces and a 12-token budget the set entered a 2-frame limit
cycle (13 → 1 → 13). The fractional carry is what makes it scale.

### 7. Polarity

Roughly 41% of Bad Apple's frames are majority-white, and the clip deliberately
flips between white-on-black and black-on-white. Both readings are implemented:

* **`keep`** (default) tiles the bright regions literally. On an inverted scene
  you get a wall of white pieces with a silhouette-shaped hole in it. Higher
  coverage, and it preserves the clip's own polarity rhythm.
* **`auto`** inverts majority-bright frames, so the figures are always the
  minority (silhouette) region and the result is always white-on-black. Fewer
  pieces per frame, closer to a literal reading of the brief, but it renders the
  clip's 99%-white flashes as near-black.

Inversion is decided with a ±0.04 deadband so a 50/50 frame cannot flicker
polarity; a flip resets the temporal EMA.

### 8. No cut detector, on purpose

The usual approach is to reset the state on a scene cut. Here the median
frame-to-frame difference over the whole clip is 0.10 and 49.5% of frames exceed
that, because the video is built out of fast motion, flashes and strobes — any
sane threshold fires on half the frames. The fit test is a better signal: it
asks "did this piece still belong there", which is what actually matters. So
there is no cut detector, and the churn budget provides the dissolve.

## Verification

Measured, not assumed. `--check-every 15` on the vertical slice, `--check-every
30` on full renders:

| check | result |
|---|---|
| Output frame count vs source | 6573 vs 6573, duration 219.100 s |
| Every sampled frame is strictly `{0, 255}` before encoding | 0 failures |
| `connectedComponents(frame) == len(pieces)` | 0 failures — empirical proof that figures never touch, including tilted ones |
| `moved` on dense frames | 7.5% mean, 14.4% p95 at 80×60 |
| Mid-band pixels in the delivered H.264 | 0.24% at 80×60 (edge ringing only) |
| Tilt actually present | axis-aligned edge energy 0.85 (no tilt) → 0.72 (40%) → 0.51 (85%) |
| Audio track present and complete | 6573 frames video 219.100 s, AAC 44.1 kHz stereo 219.103 s |
| Audio in sync with source | best cross-correlation lag 0 samples over 20 s, r = 0.9990 |
| Audio not silent / not clipped | mean −9.2 dB vs source −8.5 dB, max 0.0 dB |

The component check is the one that matters for the brief: if two figures
touched, the blob count would drop below the piece count and the check would
fail. It never did, including with 40% of the pieces tilted.

## Knobs

| flag | effect |
|---|---|
| `--cell` | output px per grid cell; smaller = smaller figures, more pieces (default 20) |
| `--out-width` | output width (grid height follows the source aspect) |
| `--seam` | px each piece is shrunk; the visible gap is `2 * seam` |
| `--budget` | max simultaneous pieces (default 1000 at 80×60; the grid caps out near 960) |
| `--tau` | minimum gain to place a piece (higher = stricter, cleaner silhouettes) |
| `--rot` | share of newly placed pieces that get a tilt (0 disables it) |
| `--rot-range` | max tilt in degrees, both ways |
| `--seed` | changes which pieces get tilted and by how much |
| `--gamma`, `--no-stretch` | how hard the demand field is pushed to binary |
| `--keep-fit` | how white a piece's cells must stay for it to survive |
| `--churn` | share of the set allowed to move per frame |
| `--burst`, `--burst-frac` | faster refill when a scene change collapses survival |
| `--alpha` | temporal EMA weight of the new frame |
| `--audio` | `source`, `none`, or a path to an audio file to mux |

## Limitations

* A 99%-white flash is rendered as near-black under `auto`, because the
  silhouette really is a 0.7% minority there. `keep` (the default) does not do
  this.
* Mid-gray frames become halftone dither (each cell independently decided), so
  IoU understates how they look. That is inherent to solid binary pieces.
* Tilted figures lose ~16% of their area to the clip at ±20°, and the cut is
  axis-aligned, so a tilted piece can show a straight shaved edge. Raising
  `--rot-range` past ~25° makes this obvious.
* No compensation for camera motion — not needed here, but a panning source
  would need the frozen set translated by the global flow first.
* Features smaller than one cell cannot be represented. In the fade-in at the
  start, a few isolated bright cells produce frames with zero pieces.
