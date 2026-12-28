"""Check installed datasets, generator, frozen controller and old recorded trials on CPU."""
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
import genrl.contact.geometry as geometry
from artifact_paths import artifact_path
from feedback_cycle import digest
from generate import load
from intent_replay import check

assert Path(geometry.__file__).resolve().is_relative_to(root / "genrl/src")
assets = root / "outputs/kd28/updated"
actor = (root / "outputs/history/bank/extend_bc_wrist/final.pt").resolve(strict=True)
assert digest(actor) == load(assets / "execution.pt")["actor_sha"]
for file in ("effects.pt", "response_flow.pt"):
    assert Path(load(assets / file)["actor"]).samefile(actor)
n = 0
for part in ("select28/train", "kd28/train", "kd28/test"):
    samples, labels = check(root / "outputs" / part)
    assert Path(str(samples["policy"])).samefile(actor)
    assert Path(str(labels["checkpoint"])).samefile(actor)
    n += len(samples["host"])
assert artifact_path("/tmp/other/hoi_bank/outputs/a") == Path("/tmp/other/hoi_bank/outputs/a")
with np.load(root / "data/smalltable_rollout.npz") as dataset:
    with np.load(root / "outputs/rollout4/inputs/bank.npz") as bank:
        np.testing.assert_array_equal(bank["motion_names"], dataset["motion_names"])
print(f"PASS GenRL, WEAVE bank, 3BC identity and {n} execution records")
