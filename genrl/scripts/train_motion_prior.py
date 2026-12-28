"""Train and validate the sliding-window prior on smalltable references."""
from pathlib import Path
import torch
from generator_eval_common import load_windows, reference_shim
from genrl.data.segments import OBJECT_POS, OBJECT_VEL, JOINT_POS
from genrl.rl.motion_prior import MotionPrior


def main():
    torch.manual_seed(123)
    root = reference_shim("remote_weave", "train", ["smalltable"], workdir="logs/motion_prior_data")
    raw, _, _, _, names = load_windows(root, "train", ["smalltable"])
    groups = sorted(set(names))
    held = {groups[i] for i in torch.randperm(len(groups))[:len(groups)//8].tolist()}
    mask = torch.tensor([n in held for n in names])
    model = MotionPrior(raw.shape[-1]).cuda()
    train = model.windows(raw[~mask].cuda()).flatten(0, 1)
    val = raw[mask].cuda()
    model.mean.copy_(train.mean((0, 1)))
    model.std.copy_(train.std((0, 1)).clamp_min(.01))
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    out = Path("outputs/reference_scorer_relative")
    out.mkdir(exist_ok=True, parents=True)
    for step in range(1, 6001):
        w = train[torch.randint(len(train), (128,), device="cuda")]
        loss = model.error(w, .02+.96*torch.rand_like(w[:, :1, :1]), torch.randn_like(w)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            with torch.no_grad():
                print(step, "heldout reward", model(val).mean().item(), flush=True)
    torch.save(model.state_dict(), out/"step_6000.pt")
    prior = MotionPrior.load(out/"step_6000.pt", "cuda")
    # Score isolated windows so perturbation amounts refer to one whole window.
    v = val.unfold(1, 4, 1).transpose(-1,-2).reshape(-1,4,raw.shape[-1])
    base = prior(v).detach()
    for channel, profile, name in [(OBJECT_POS.start,[0,1/3,2/3,1],"slide"),
                                   (OBJECT_VEL.start,[1]*4,"velocity"),
                                   (JOINT_POS,[0,1,-1,1],"jitter")]:
        for amount in (.05,.2):
            delta = torch.zeros_like(v)
            pattern = torch.tensor(profile,device="cuda") * amount
            delta[...,channel] = pattern[:,None] if isinstance(channel,slice) else pattern
            amplitude = torch.ones(len(v),1,1,device="cuda",requires_grad=True)
            reward = prior(v+delta*amplitude)
            grad, = torch.autograd.grad(reward.sum(),amplitude)
            print(name, amount, "penalty / ranked / corrective gradient",
                  (base-reward).mean().item(), (base>reward).float().mean().item(),
                  (grad<0).float().mean().item(), flush=True)


if __name__ == "__main__":
    main()
