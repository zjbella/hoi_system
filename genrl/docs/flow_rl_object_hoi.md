# Direct flow post-training

`scripts/train_direct_stationarity.py` keeps the pretrained flow frozen and
trains a deterministic residual velocity network on the object's xyz channels.
Each batch uses either two inverted reference clips interpolated at alpha 0.5,
or a real first frame with fresh Gaussian source noise. The two source types
are mixed equally; later reference frames are never targets. This includes
the real-prefix failure mode seen in `03_real.gif` and `04_real.gif`.

The default grid has 16 time nodes (15 Euler updates). Its loss is

`mean_t ||p_t-p_0|| / 0.25 + 2 * mean_t depth_t / 0.05 + 0.1 * mean(residual_xyz²)`.

Positions are evaluated at 50 Hz. `depth_t` is measured by the MJLab
object–ground contact sensor on the replayed motion, starting after the pinned
frame. The simulator is outside autograd. For active ground contacts, backward
uses the local approximation `∂depth/∂object_z ≈ -1`; for inactive contacts it
uses zero. The forward loss uses the actual sensor depth. This is pathwise
training through the flow sampler with a sensor-derived gradient surrogate,
not an exact gradient through the simulator.

With `--endpoint-feedback`, each Euler update also estimates the final object
position as `p_hat = p + remaining * (velocity + residual)_xyz`. In normalized
coordinates it adds `(dt / remaining) * correction` to the update, where
`correction = tanh(gain_xyz) * (p_first - p_hat)`. Three learned gains start
at zero and use `--gain-lr`. The anchor includes the mean squared endpoint
correction, in addition to the ordinary residual penalty. The feedback encodes
the pre-contact stillness assumption; a task involving object transport would
need a different target. Gradients pass through the frozen field's input and
through all Euler updates. The saved gains also apply in normal inference.

Compare policies using identical source draws (`--failure-sampling-fraction 0`
for a paired ablation), the unscaled linear latent interpolation, and the same
rotation anchors for replay and rendering. Track drift and depth for real and
interpolated prefixes independently; the two source types can respond differently.

`--init-policy-checkpoint` can initialize the residual from the previous
stillness-only run (`outputs/flow_direct_still_2000/best.pt`). The best
checkpoint is selected by the combined fixed-source loss. TensorBoard records
the objective, stillness, sensor penetration depth, residual penalty, and
gradient norm. The fixed evaluation uses six evenly spaced real prefixes with
noise seed 123 plus interpolated sources, replayed in batches of four.

`scripts/eval_generator_generalization.py` independently records the rendered
visual-mesh ground depth in `odometry.csv`. The collision sensor detects the
severe `03_real.gif` and `04_real.gif` failures and reports zero penetration
for their real seeds; visual and collision depth magnitudes differ because
their geometry and replay coordinates are different.

## Changing the reward

`trajectory_cost` in `scripts/train_direct_stationarity.py` defines the costs
for optimization and fixed-source model selection. A differentiable trajectory
reward should return one scalar per clip. Compute it from the attached
physical trajectory (`result * std + mean`) and subtract it from the cost.
Only the tensor passed to simulator replay is detached. For a black-box
measurement, provide and validate a local derivative, as in the penetration
term. A detached scalar alone supplies no pathwise gradient.

The residual acts directly on object translation. For transport, change or
disable the first-position feedback and replace the stillness objective.
Different per-sample goals also need to enter the policy at inference. For a
joint or rotation reward, check the gradient and the channels the policy can
control. Compare updates on matched sources against the frozen generator and
report the new reward in physical units for real and interpolated inputs.

## Reproduce the 3 cm clearance experiment

This diagnostic fits two fixed prefix/noise pairs (03 and 04). The reward uses
the visual mesh's minimum height, with equal weight on the mean and maximum
absolute frame error. Object stillness and residual magnitude are regularized.
The pinned first frame is excluded from the clearance loss. Results on these
training pairs do not measure generalization.

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src:scripts:/ssd/cv/hoi/object_hoi/src:/ssd/cv/hoi/active-adaptation \
/ssd/cv/hoi/active-adaptation/venv/mjlab/.venv/bin/python -u scripts/train_direct_stationarity.py \
  --checkpoint outputs/flow_matching-unet-geom/2026-10-19_11-45-33/checkpoints/last.pt \
  --all-features --clearance-target-m .03 --fit-real-indices 3 4 \
  --batch-size 2 --fixed-eval-count 6 --iterations 120 --eval-interval 30 \
  --save-dir outputs/clearance3_fit --log-dir logs/clearance3_fit
```

TensorBoard records the objective, stillness, residual and gradient norm, and
fixed-case clearance and sensor depth. Convert the run to SwanLab with

```bash
swanlab convert -t tensorboard -p genrl --mode online --tb-log-dir logs/clearance3_fit
```
