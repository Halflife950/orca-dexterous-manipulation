# Source records for the README visuals

The animations render the released visual meshes at recorded Isaac Gym rigid-body poses. Every numeric overlay uses the trace for the displayed policy and frame. The clocks start at the first recorded post-reset pose. A short pause on each last frame makes the endpoint readable.

| Example | Model and initial state | Records |
| --- | --- | --- |
| [X paired replay](x.npz) | Training seed 615101, confirmation bank 731407, zero-based slot 3, GPU PhysX | 600 pose and error samples per policy at 60 Hz. Both policies entered tolerance. Only the sustained-hold policy satisfied the last-five-second criterion. |
| [Z full turn](z.npz) | Slip-penalty training seed 990037, fresh bank 999223, zero-based slot 59 (pooled index 123), GPU PhysX | 500 pose and palm-relative twist samples at approximately 20 Hz. The first valid six-sample +360° window ended at index 396, about 19.8 s. At the final sample the twist was +498.3° and the trial met the 25 s retention criterion. |

For X, the two checkpoints were evaluated in the original 64-start bank, with a read-only recorder for the selected slot. Initial quaternions, error traces, and drop flags matched the archived confirmation arrays exactly for both policies. The full three-bank replay of the released sustained-hold checkpoint also matched the archived arrays. The shared initial-state SHA-256 for the example bank was `54c36f9083e7bde26dca0e0aea57e95ed0ac192aa0f594be627dd246f788823a`. The control checkpoint's SHA-256 was `84cb1e4a9b363a14d4c6b493c8cd3f3ca5031ed4068e91ee9e97103c1ef01db6`. The [released X checkpoint](../../policies/x.pth) supplies the sustained-hold policy.

For Z, the poses come from the released checkpoint's fresh 192-start replay. Starts, angles, and live masks matched the [archived series](../z_archived_contact_series.npz) exactly. The selected trial passed the supported full-turn and retention tests in both scorings. The angle readout is the unwrapped, signed twist measured relative to the palm. [Published evaluator](../../scripts/score_full_turn.py) · [Episode retention labels](../z_trials.csv)

In the arrays, the last dimension of each rigid pose contains XYZ in metres followed by an XYZW quaternion. Body order is stored in `names`. The X animation samples every fifth simulation frame and plays at real time. The Z animation samples every fourth frame and plays at 2.5×. Both include the final recorded frame.

## Checks on the preview machine

The published X, Y and Z replay entry points completed on an RTX 4070 Ti. The selected Z checkpoint reproduced 132/192 supported full turns with retention. Some contact-dependent labels changed. The selected Y policy had 109 final supported holds versus 110 archived (bank 977021, slot 47 changed). Both had 142 trials with any supported hold. For the selected Z checkpoint, the stricter 45° endpoint requiring retention and repeated active exchanges scored 130 versus 133 archived. The README compares the archived, matched evaluation groups.

## Rebuild the visuals

Run from the release root. The four figures use NumPy, Matplotlib and the shared [paper style](../../scripts/visuals/paper.mplstyle). Each figure is exported as editable SVG and font-embedded PDF. The GIF renderer uses NumPy, SciPy, Pillow, DejaVu Sans and a C++ compiler for depth-buffer rasterization. The renderer reads the bundled replay examples and hand meshes.

```sh
python3 scripts/visuals/figures.py
OPENBLAS_NUM_THREADS=1 python3 scripts/visuals/replays.py x
OPENBLAS_NUM_THREADS=1 python3 scripts/visuals/replays.py z
```

The X figure pairs outcomes by bank and slot in [the confirmation table](../x_confirmation.csv). The Z figure reads [the independent cost ablation](../z_drop_cost.csv), [matched loss and surviving trajectories](../z_late_loss_pairs.csv), and [retained full turns by seed](../z_fresh_endpoints.csv). Each center-panel point is one loss-minus-survivor difference measured at the same time, 0.5 s before the loss. A survivor may be used in more than one pair. The right-panel lines connect outcomes for seeds 990011 (0 to 89), 990023 (16 to 68), and 990037 (59 to 132).

The supplementary reversal figure uses unmodified archives for seeds 133013, 133021, 133031 and 133043 from the research workspace’s `experiments/reversal_failure/data/`. Their [release copies](../reversal_traces/) retain the original filenames. The supplementary Z figure uses the fresh 25 s rows in [the per-trial table](../z_trials.csv).
