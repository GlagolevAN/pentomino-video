"""Command line entry points: ``analyze``, ``preview``, ``render``."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .demand import PolarityTracker, Smoothed, to_grid
from .pack import decorate, occupancy, solve
from .render import Renderer
from .tiler import Tiler
from .video import FrameReader, FrameWriter, has_audio, probe


def grid_size(src_w, src_h, out_width, cell):
    gw = max(8, out_width // cell)
    gh = max(8, int(round(gw * src_h / src_w)))
    return gw, gh, gw * cell, gh * cell


def _prepare(gray, gw, gh, args, polarity_state=None):
    raw = to_grid(gray, gw, gh, args.gamma, not args.no_stretch)
    if polarity_state is None:
        inverted = args.polarity == "invert"
        if args.polarity == "auto":
            inverted = float(raw.mean()) > 0.5 + args.deadband
        return (1.0 - raw if inverted else raw), inverted
    field, flipped = polarity_state.update(raw)
    return field, flipped


def _sheet(rows, row_labels, col_labels, path, thumb_w=384):
    thumbs = []
    for row in rows:
        out_row = []
        for p in row:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(p)
            h = int(round(im.shape[0] * thumb_w / im.shape[1]))
            out_row.append(cv2.resize(im, (thumb_w, h), interpolation=cv2.INTER_AREA))
        thumbs.append(out_row)
    th, tw = thumbs[0][0].shape
    pad, left, top = 8, 96, 30
    width = left + len(thumbs[0]) * (tw + pad) + pad
    height = top + len(thumbs) * (th + pad) + pad
    sheet = np.full((height, width), 30, np.uint8)
    for j, label in enumerate(col_labels):
        cv2.putText(sheet, label, (left + j * (tw + pad) + 4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, 200, 1, cv2.LINE_AA)
    for i, label in enumerate(row_labels):
        y0 = top + i * (th + pad)
        cv2.putText(sheet, label, (6, y0 + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 200, 1, cv2.LINE_AA)
        for j, im in enumerate(thumbs[i]):
            x0 = left + j * (tw + pad)
            sheet[y0:y0 + th, x0:x0 + tw] = im
    cv2.imwrite(str(path), sheet)
    return path


def cmd_analyze(args):
    info = probe(args.src)
    gw, gh, _, _ = grid_size(info.width, info.height, args.out_width, args.cell)
    print(f"source  {args.src}")
    print(f"        {info}")
    print(f"grid    {gw} x {gh} cells, cell {args.cell} px, "
          f"output {gw * args.cell} x {gh * args.cell}")

    means, bright, diffs = [], [], []
    prev = None
    frames = 0
    with FrameReader(args.src, info) as reader:
        for idx, gray in enumerate(reader):
            if idx % args.every:
                continue
            d = to_grid(gray, gw, gh, args.gamma, not args.no_stretch)
            means.append(float(d.mean()))
            bright.append(float((d > 0.5).mean()))
            if prev is not None:
                diffs.append(float(np.abs(d - prev).mean()))
            prev = d
            frames = idx
    frames += 1

    means = np.array(means)
    bright = np.array(bright)
    diffs = np.array(diffs)
    print(f"sampled {len(means)} of {frames} frames (every {args.every})")
    print(f"mean demand    min {means.min():.3f}  med {np.median(means):.3f}  "
          f"max {means.max():.3f}")
    print(f"bright fraction min {bright.min():.3f} med {np.median(bright):.3f}  "
          f"max {bright.max():.3f}")
    print(f"majority-bright frames: {(bright > 0.5).mean():.1%} "
          f"(polarity 'auto' will invert these)")
    if len(diffs):
        print(f"frame diff     med {np.median(diffs):.4f}  "
              f"p90 {np.percentile(diffs, 90):.4f}  max {diffs.max():.4f}")
        for t in (0.10, 0.20, 0.30, 0.40):
            print(f"  diff > {t:.2f}: {(diffs > t).mean():.1%} of sampled frames")


def cmd_preview(args):
    info = probe(args.src)
    gw, gh, width, height = grid_size(
        info.width, info.height, args.out_width, args.cell
    )
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    frames = sorted({int(v) for v in args.frames.split(",")})
    seams = [int(v) for v in args.seam.split(",")]
    pols = [v.strip() for v in args.polarity.split(",")]

    renderers = {s: Renderer(gw, gh, args.cell, s, args.rot_step) for s in seams}
    print(f"grid {gw}x{gh}, output {width}x{height}, frames {frames}")

    table = {}
    wanted = set(frames)
    last = max(frames)
    with FrameReader(args.src, info) as reader:
        for idx, gray in enumerate(reader):
            if idx not in wanted:
                if idx > last:
                    break
                continue
            for pol in pols:
                local = vars(args).copy()
                local["polarity"] = pol
                ns = argparse.Namespace(**local)
                d, _ = _prepare(gray, gw, gh, ns)
                pieces = decorate(solve(d, budget=args.budget, tau=args.tau),
                                  args.seed, args.rot, -args.rot_range,
                                  args.rot_range, args.rot_step)
                covered = occupancy(pieces, gh, gw)
                target = d > 0.5
                union = np.logical_or(covered, target).sum()
                iou = float(np.logical_and(covered, target).sum() / union) if union else 1.0
                for s in seams:
                    img = renderers[s].frame(pieces)
                    path = outdir / f"f{idx:05d}_seam{s}_{pol}.png"
                    cv2.imwrite(str(path), img)
                    table[(idx, s, pol)] = (len(pieces), iou, path)
            print(f"  frame {idx}: solved")

    rows, labels = [], []
    for pol in pols:
        for s in seams:
            rows.append([table[(f, s, pol)][2] for f in frames])
            labels.append(f"seam {s}")
        sheet = _sheet(rows[-len(seams):], labels[-len(seams):],
                       [f"f{f}" for f in frames],
                       outdir / f"sheet_{pol}.png")
        print(f"contact sheet: {sheet}")

    print("\npiece counts (budget cap %d, tau %.2f):" % (args.budget, args.tau))
    for (idx, s, pol), (n, iou, _) in sorted(table.items()):
        print(f"  frame {idx:5d}  seam {s:2d}  {pol:6s}  {n:3d} pieces  iou {iou:.3f}")


def cmd_render(args):
    info = probe(args.src)
    gw, gh, width, height = grid_size(
        info.width, info.height, args.out_width, args.cell
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    renderer = Renderer(gw, gh, args.cell, args.seam, args.rot_step)
    tiler = Tiler(
        budget=args.budget,
        tau=args.tau,
        keep_fit=args.keep_fit,
        churn=args.churn,
        burst=args.burst,
        burst_frac=args.burst_frac,
        rot=args.rot,
        rot_range=args.rot_range,
        rot_step=args.rot_step,
        seed=args.seed,
    )
    smooth = Smoothed(args.alpha)
    polarity = PolarityTracker(args.polarity, args.deadband) if args.polarity != "keep" else None

    end = args.end if args.end else None
    total = (end - args.start) if end else (info.frames - args.start)
    audio = None
    if args.audio == "source":
        audio = args.src if has_audio(args.src) else None
    elif args.audio != "none":
        audio = args.audio
    print(f"grid {gw}x{gh} cell {args.cell}px -> {width}x{height}, "
          f"{total} frames, seam {args.seam}px, "
          f"audio {'none' if audio is None else audio}")

    rows = []
    summary = {"frames": 0, "churn": [], "iou": [], "pieces": [], "checks": 0,
               "component_failures": 0, "nonbinary_failures": 0}
    t0 = time.time()

    with FrameReader(args.src, info) as reader, \
            FrameWriter(out, width, height, info.fps, crf=args.crf,
                        audio=audio) as writer:
        for idx, gray in enumerate(reader):
            if idx < args.start:
                continue
            if end is not None and idx >= end:
                break

            raw = to_grid(gray, gw, gh, args.gamma, not args.no_stretch)
            if polarity is not None:
                field, flipped = polarity.update(raw)
                if flipped:
                    smooth.reset()
            else:
                field = raw
            d = smooth(field)

            pieces, step = tiler.step(d)
            canvas = renderer.frame(pieces)
            writer.write(canvas)

            covered = occupancy(pieces, gh, gw)
            target = d > 0.5
            union = np.logical_or(covered, target).sum()
            iou = float(np.logical_and(covered, target).sum() / union) if union else 1.0

            summary["frames"] += 1
            summary["churn"].append(step.churn)
            summary["iou"].append(iou)
            summary["pieces"].append(len(pieces))

            components = ok = None
            if idx % args.check_every == 0:
                components = renderer.count_components(canvas)
                ok = components == len(pieces)
                summary["checks"] += 1
                if not ok:
                    summary["component_failures"] += 1
                nonbinary = int(np.count_nonzero((canvas != 0) & (canvas != 255)))
                if nonbinary:
                    summary["nonbinary_failures"] += 1

            rows.append((idx, len(pieces), round(step.churn, 4), round(iou, 4),
                         components if components is not None else "",
                         "" if ok is None else int(ok)))

            done = summary["frames"]
            if done % 300 == 0:
                rate = done / (time.time() - t0)
                eta = (total - done) / rate if rate else 0
                print(f"  {done}/{total}  {rate:5.1f} fps  eta {eta:4.0f}s  "
                      f"pieces {len(pieces):3d}  moved {step.moved:.3f}  iou {iou:.3f}")

    if args.metrics:
        path = Path(args.metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "pieces", "churn", "iou", "components", "components_ok"])
            w.writerows(rows)

    churn = np.array(summary["churn"])
    iou = np.array(summary["iou"])
    pieces = np.array(summary["pieces"])
    dense = pieces >= 20
    report = {
        "frames": summary["frames"],
        "output": str(out),
        "grid": [gw, gh],
        "cell_px": args.cell,
        "seam_px": args.seam,
        "rot_share": args.rot,
        "rot_range": args.rot_range,
        "budget": args.budget,
        "moved_mean_dense": float(churn[dense].mean()) if dense.any() else None,
        "moved_p95_dense": float(np.percentile(churn[dense], 95)) if dense.any() else None,
        "churn_max": float(churn.max()),
        "dense_frames": int(dense.sum()),
        "thin_frames": int((~dense).sum()),
        "iou_mean": float(iou.mean()),
        "iou_min": float(iou.min()),
        "pieces_mean": float(pieces.mean()),
        "pieces_max": int(pieces.max()),
        "checks": summary["checks"],
        "component_failures": summary["component_failures"],
        "nonbinary_failures": summary["nonbinary_failures"],
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(report, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    return report


def build_parser():
    p = argparse.ArgumentParser(prog="pentomino", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--src", required=True)
    common.add_argument("--out-width", type=int, default=1280)
    common.add_argument("--cell", type=int, default=16)
    common.add_argument("--gamma", type=float, default=1.4)
    common.add_argument("--no-stretch", action="store_true")
    common.add_argument("--budget", type=int, default=1000)
    common.add_argument("--tau", type=float, default=0.75)
    common.add_argument("--polarity", default="keep",
                        help="keep | auto | invert (preview accepts a comma list)")
    common.add_argument("--deadband", type=float, default=0.04)
    common.add_argument("--rot", type=float, default=0.85,
                        help="share of newly placed pieces that get a tilt")
    common.add_argument("--rot-range", type=float, default=20.0,
                        help="max tilt in degrees, both ways")
    common.add_argument("--rot-step", type=float, default=5.0,
                        help="tilt quantisation in degrees")
    common.add_argument("--seed", type=int, default=0)

    a = sub.add_parser("analyze", parents=[common])
    a.add_argument("--every", type=int, default=6)
    a.set_defaults(func=cmd_analyze)

    v = sub.add_parser("preview", parents=[common])
    v.add_argument("--frames", default="60,300,900,1800,3600")
    v.add_argument("--seam", default="3,10")
    v.add_argument("--out", default="out/preview")
    v.set_defaults(func=cmd_preview)

    r = sub.add_parser("render", parents=[common])
    r.add_argument("--out", default="out/render.mp4")
    r.add_argument("--seam", type=int, default=3)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--end", type=int, default=0)
    r.add_argument("--keep-fit", type=float, default=0.5)
    r.add_argument("--churn", type=float, default=0.06)
    r.add_argument("--burst", type=float, default=0.35)
    r.add_argument("--burst-frac", type=float, default=0.55)
    r.add_argument("--alpha", type=float, default=0.6)
    r.add_argument("--crf", type=int, default=18)
    r.add_argument("--audio", default="source",
                   help="'source' to mux the input's audio track, 'none', or a path")
    r.add_argument("--check-every", type=int, default=30)
    r.add_argument("--metrics", default="")
    r.add_argument("--report", default="")
    r.set_defaults(func=cmd_render)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
