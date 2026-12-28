# Score-guided flow post-training

`scripts/train_score_posttrain.py` trains a deterministic residual velocity
network on every generated feature. The original flow and the score network
are frozen. The first physical motion frame remains pinned at each of the 15
Euler updates. The terminal score is evaluated on the complete generated
trajectory, and its input gradient is propagated through all flow steps.
The loss is negative score plus a mean squared residual penalty.

The current experiment uses the frozen four-frame motion prior as a test score.
It samples random real prefixes and Gaussian sources. The fixed evaluation uses
different prefixes and noise from a separate seeded generator. The training
and evaluation prefixes come from the same reference dataset.

The score must return differentiable per-trajectory values in physical units.
For a new score, replace the `MotionPrior` call with a module of the same
contract, including any goal conditioning. The current policy does not accept
a separate goal, and its per-frame network does not explicitly receive the
first-frame condition. A goal-conditioned task needs those inputs at both
training and inference. A score trained on tracking outcomes also needs
independent simulator evaluation to detect exploitation of score errors.

This experiment does not use a learned critic, TD backup, or stochastic policy
gradient. It checks direct reward backpropagation before adding those methods.
