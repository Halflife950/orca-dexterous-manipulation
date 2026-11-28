# Evidence index

| File group | Unit | Interpretation |
|---|---|---|
| reversal.json and reversal_trials.csv | Paired benchmark, then trial | Announced-sequence hybrid study and the harder final reversal direction |
| x_factorial.csv | Condition, training seed, backend and start bank | Initial target entry, first streak, any streak and drop after 2 × 2 PPO training |
| x_confirmation.csv | Backend, arm, bank and slot | One selected seed and its matched controls. The final 61 and 301 samples span 1 and 5 seconds |
| axis_specialists.csv | Specialist, seed, evaluation split | Fixed-axis goals and cross-axis transfer checks with broader initial orientations |
| forearm_trials.csv | Axis, mode, seed, bank and slot | `old` and `old_end` use orientation alone. `held` and `final16` add hand support and exclude housing within the window |
| forearm_mechanism.csv and forearm_outcomes.csv | Event-conditioned average or paired endpoint | Kinematic attribution and the original fixed/free comparison including drops |
| z_command_cost.csv and z_drop_cost.csv | Seed, cost and horizon | Separate reward ablations preceding the slip experiment |
| z_late_loss_pairs.csv | Matched loss, surviving control and lead time | Palm-relative displacement before late drops. A control may be reused |
| z_trials.csv | Cohort, arm, training seed, horizon, bank and slot | Main slip ablation. `joint` requires retained, supported45 and repeated in the same trial |
| z_gate_audit.csv | Cohort/arm and training seed | Gate activation, overlap with exchanges and warning before drop |
| z_archived_contact_series.npz and z_archived_exchanges.csv | Time series and detected events | Archived fresh-bank scoring evidence for the selected Z model |
| z_replay_check.csv | Bank, slot and horizon | Per-start comparison of the archived evaluation and two replays of the selected Z model |

Each Z arm has 192 unique starting poses per cohort. The same poses are evaluated by all three trained seeds. Cohorts labeled fresh in different *experiments* have different bank seeds. Counts of trials and counts of trained policies answer different questions.

## Scoring the fresh Z trials

The [per-seed table](z_fresh_endpoints.csv) compares the original reward (`baseline`) with the added outward-slip penalty (`slip`). Bank IDs 999211, 999223 and 999239 each contain 64 starts, evaluated in the same order for all six policies. The [original trial table](z_trials.csv) supplies the episode-end retention and finger-exchange labels. Filter to `cohort=fresh` and `horizon=25`. Each trial is identified by arm, training seed, bank and slot.

The angle is the unwrapped signed twist of the cube relative to the palm. The original evaluator required six consecutive samples at approximately 20 Hz at or above +45°, with detected hand support and off-axis swing of at most 20° throughout the window. A prior housing contact or a swing reaching 170° invalidates subsequent samples. For the retrospective full-turn analysis, the same test uses +360°. A qualifying window can occur before the episode ends. Pauses and reversals are possible. Retention is checked separately at 25 seconds using the original drop flag. Only the exchange endpoint requires at least two distinct active finger exchanges. [Original evaluator](../methods/experiments/inhand_z_spin/aero_transfer/metrics.py)

Run `python3 scripts/score_full_turn.py --check` from the repository root to regenerate and compare all rows with the per-seed table. The script checks that all six policies used identical initial poses and verifies the recorded 45° and exchange endpoints per trial. Five of the archived series are in [z_fresh_traces](z_fresh_traces/). The sixth, [slip seed 990037](z_archived_contact_series.npz), is also used for the checkpoint replay comparison. These are scored simulator traces containing angles, contact flags, live masks, starting poses and sample times. No simulator is needed to rescore them.
