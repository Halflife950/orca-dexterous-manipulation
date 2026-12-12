"""Play one X-hold or Z-turn episode from the README, or run its released actor."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/visuals"))


def hold_frame(i, data, camera):
    from PIL import Image, ImageDraw
    from replays import FONT, render_view

    frame = Image.new("RGB", (490, 291), "white")
    view = render_view(camera, data["poses"][i], [.045, -.16, .527], 1220, (490, 250))
    frame.paste(view, (0, 0))
    draw = ImageDraw.Draw(frame)
    draw.text((108, 265), f"t = {i/60:.2f} s", font=FONT, fill="black", anchor="ma")
    draw.text((366, 265), f"ε = {data['error'][i]:.3f} rad", font=FONT, fill="black", anchor="ma")
    return frame


def recording(axis):
    import numpy as np

    with np.load(ROOT / f"evidence/replay_examples/{axis}.npz") as archive:
        if axis == "x":
            return dict(names=archive["names"], poses=archive["poses_dwell"],
                        error=archive["error_dwell"], dt=1/60)
        return dict(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=("x", "z"))
    parser.add_argument("--live", action="store_true", help="Run the checkpoint in one GPU PhysX environment")
    parser.add_argument("--output", type=Path, help="Output GIF path (default: a new temporary directory)")
    parser.add_argument("--no-open", action="store_true", help="Save the animation without opening a browser")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".gif":
        parser.error("--output must end in .gif")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if args.live:
        from single_episode import simulate
        data = simulate(args.axis)
    else:
        data = recording(args.axis)
    from replays import Camera, spin_frame, write_gif

    source = "Live" if args.live else "Recorded"
    count = len(data["poses"])
    if args.axis == "x":
        draw, stride, step = hold_frame, 5, float(data["dt"])
        print(f"{source} X | {count} samples | final error {data['error'][-1]:.4f} rad", flush=True)
    else:
        draw, stride, step = spin_frame, 4, float(data["dt"])/2.5
        print(f"{source} Z | {count} samples | final palm-relative twist {data['angle'][-1]:+.1f}°", flush=True)
    path = (args.output or Path(tempfile.mkdtemp(prefix="orca-")) / f"{args.axis}.gif").resolve()
    path.parent.mkdir(exist_ok=True, parents=True)
    camera = Camera(list(data["names"]), (.8, .51, .93))
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage) / "episode.gif"
        write_gif(temp, draw, data, camera, count, stride, step)
        temp.replace(path)
    print(path, flush=True)
    if not args.no_open and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY") or os.getenv("BROWSER")):
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
