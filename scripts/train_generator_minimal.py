"""Run the unchanged framework trainer against this isolated e85 worktree."""

import runpy
import sys
from pathlib import Path

import active_adaptation as aa
from active_adaptation.project_loading import manifest, plugin, runtime

root = Path(__file__).resolve().parents[1]
projects = manifest.load_projects()
for group, package in (("environment", "hoi1"), ("learning", "hoi1_learning")):
    matches = [entry for entry in projects[group].values() if entry["value"] == package]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one registered {package} project")
    matches[0].update(path=str(root / "src" / package), enabled=True)
    if group == "environment":
        matches[0]["task_dir"] = str(root / "cfg" / "task")

# Redirect only this process. Other runs and the installed project stay untouched.
plugin.load_projects = lambda: projects
runtime.load_projects = lambda: projects
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(aa.SCRIPT_PATH))
import os

if os.environ.get("LOOP_EVAL") or os.environ.get("TEACHER_SAMPLER"):
    sys.path.insert(0, str(root / "scripts"))
if os.environ.get("LOOP_EVAL"):
    runpy.run_path(str(root / "scripts/loop_eval.py"), run_name="__main__")
    raise SystemExit(0)
if os.environ.get("TEACHER_SAMPLER"):
    runpy.run_path(str(root / "scripts/teacher_native_eval.py"), run_name="__main__")
    raise SystemExit(0)
runpy.run_path(str(aa.SCRIPT_PATH / "train_ppo.py"), run_name="__main__")
