# HOI Learning

This package contains the HOI-specific PPO policy used for staged
teacher/student training with symmetry augmentation. The main implementation is
`ppo_symaug.py`, registered through the `hoi.ppo_*` Hydra configs.

## Current PPO Design

`PPOPolicy` is organized around three top-level observation groups:

- `policy`: proprioceptive state. This is always required and feeds the shared
  proprio encoder.
- `reference`: privileged motion/object reference. This is required for the
  teacher actor and the critic.
- `extero`: visual input for the student actor. This is optional for
  `stage: teacher`, but required for student stages.

The policy builds two actor modules that share the proprio encoder and final
action head:

- `actor_teacher`: encodes `policy + reference`.
- `actor_student`: encodes `policy + extero`.
- Each actor fuses the proprio feature with its context feature using `concat`
  or `film`.

The critic always uses `policy + reference`, independent of `extero`, so value
learning remains privileged even when the rollout actor is visual.

## Training Stages

The three-stage design avoids sending a randomly initialized visual policy into
states where the reference encoder has poor supervision:

- `teacher`: collect rollouts with `actor_teacher` and train PPO on the
  privileged `policy + reference` actor and critic.
- `student1`: collect rollouts with `actor_teacher`, then train only the visual
  encoder by matching `extero` features to detached `reference` features. This
  bootstraps perception on teacher-visited states.
- `student2`: planned DAgger stage. Rollouts are collected with
  `actor_student`; training can run both `train_adapt` and PPO so the visual
  actor learns on its own state distribution.

`train_adapt` labels each batch with the teacher reference encoder. The
reference feature is detached and used as an MSE target for the student visual
encoder feature. The loss is controlled by `student_feature_coef`.

## Visual Path

`extero` is expected to be an image tensor shaped `(C, H, W)`. The channel count
can be `3` for RGB or `1` for depth. The visual encoder uses stride-2
convolutions followed by adaptive pooling, so camera resolution can vary without
changing the final feature dimension.

Image normalization uses `VecNorm` with channel statistics shaped `(C, 1, 1)`,
which keeps normalization compatible with variable spatial resolution.

## Training Behavior

The PPO update loop is intentionally close to the upstream `ppo_symaug` flow:

- Rollout policy is `VecNorm -> actor`, optionally followed by the critic.
- Policy minibatches include `policy`, `reference`, actions, log-probs,
  advantages, returns, and optional `extero`.
- Adaptation minibatches include `policy`, `reference`, `extero`, and `is_init`.
- Symmetry augmentation mirrors `action`, `policy`, `reference`, and optional
  `extero` for PPO updates when `symaug` is enabled and all required transforms
  are available. Adaptation uses an observation-only symmetry path.
- The existing PPO loss, optional SPO loss, DDP setup, VecNorm synchronization,
  and diagnostics are preserved.

## Key Config Fields

- `stage`: `teacher`, `student1`, or `student2`.
- `fusion`: `concat` or `film`.
- `feature_dim`: shared latent feature width.
- `visual_channels`: convolution channel widths for the visual encoder.
- `student_feature_coef`: MSE weight for matching student visual features to
  detached teacher reference features.
- `symaug`: enables symmetry augmentation when the required observation and
  action transforms are available.

## Future Improvements

- Add concrete camera configs under `G1HoiObjVisual.yaml` once the camera body,
  backend, modality, and resolution are chosen.
- Finish and validate the full `student2` DAgger+RL stage after camera
  observations are enabled in the real task.
- Add policy-level distillation if the student should also match the teacher
  action distribution, not only the teacher reference feature.
- Consider temporal visual encoders for delayed observations, frame stacks, or
  recurrent student policies.
- Add explicit teacher/student checkpoint migration utilities if models need to
  be transferred between stages.
- Add end-to-end smoke tests that instantiate the real HOI task config for both
  teacher and student modes.
