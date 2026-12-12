"""Render the two recorded trials with their synchronized experimental variables."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mesh import Camera

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/readme"
FONT = ImageFont.truetype("DejaVuSans.ttf", 19)


def render_view(camera, pose, center, scale, size):
    width, height = size
    image = camera.render(pose, np.array(center, dtype="f"), scale*2, (width*2, height*2))
    return image.resize(size, Image.LANCZOS)


def hold_frame(i, data, camera):
    frame = Image.new("RGB", (740, 291), "white")
    draw = ImageDraw.Draw(frame)
    for left, arm in ((0, "reset"), (370, "dwell")):
        view = render_view(camera, data["poses_" + arm][i], [.045,-.16,.527], 1220, (366, 250))
        frame.paste(view, (left, 0))
        draw.text((left+180, 265), f"ε = {data['error_'+arm][i]:.3f} rad",
                  font=FONT, fill="black", anchor="ma")
    draw.text((370, 265), f"t = {i/60:.2f} s", font=FONT, fill="black", anchor="ma")
    return frame


def spin_frame(i, data, camera):
    frame = Image.new("RGB", (490, 291), "white")
    view = render_view(camera, data["poses"][i], [.045,-.16,.532], 1080, (490, 250))
    frame.paste(view, (0, 0))
    draw = ImageDraw.Draw(frame)
    draw.text((108, 265), f"t = {i*float(data['dt']):.2f} s", font=FONT, fill="black", anchor="ma")
    draw.text((366, 265), f"θ = {data['angle'][i]:+.1f}°", font=FONT, fill="black", anchor="ma")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=["x", "z"])
    parser.add_argument("--still", type=Path, help="Export one frame for layout review")
    args = parser.parse_args()
    with np.load(ROOT / f"evidence/replay_examples/{args.axis}.npz") as archive:
        data = dict(archive)
    camera = Camera(list(data["names"]), (.8,.51,.93))
    if args.axis == "x":
        draw, count, stride, step = hold_frame, len(data["error_dwell"]), 5, 1/60
    else:
        draw, count, stride, step = spin_frame, len(data["angle"]), 4, float(data["dt"])/2.5
    if args.still:
        draw(300, data, camera).save(args.still)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    write_gif(OUT / f"{args.axis}-replay.gif", draw, data, camera, count, stride, step)


def write_gif(path, draw, data, camera, count, stride, step):
    indexes = list(range(0, count-1, stride)) + [count-1]
    frames = [draw(i, data, camera) for i in indexes]
    width, height = frames[0].size
    samples = Image.new("RGB", (width, height*4))
    for k, j in enumerate([0, len(frames)//3, 2*len(frames)//3, -1]):
        samples.paste(frames[j], (0,k*height))
    palette = samples.quantize(colors=240, method=Image.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.NONE) for f in frames]
    clock = np.rint(np.array(indexes)*step*100).astype(int)
    delays = list(10*np.diff(clock)) + [900]
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=delays, loop=0, optimize=True, disposal=1)


if __name__ == "__main__":
    main()
