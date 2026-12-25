from __future__ import annotations

from pathlib import Path
from typing import Literal

from active_adaptation.registry import Registry
from hoi1.commands.data import object_assets_dir

registry = Registry.instance()


def _find_object_file(object_name: str, suffixes: tuple[str, ...]) -> Path:
    """Resolve ``data/objects/<name>/<name>.ext`` or ``data/objects/**/<name>.ext``.

    Assets are downloaded from the HOI Hugging Face dataset into ``data/objects/``.
    """
    if not object_assets_dir.is_dir():
        raise FileNotFoundError(
            f"HOI object assets directory missing: {object_assets_dir}. "
            "Download the dataset (see aa-projects/object_hoi/README.md), e.g.\n"
            "  hf download leel2026/hoi-data-2026 --repo-type dataset --local-dir ./data"
        )
    candidates: list[Path] = []
    for suffix in suffixes:
        candidates.append(object_assets_dir / object_name / f"{object_name}{suffix}")
        candidates.extend(object_assets_dir.glob(f"**/{object_name}{suffix}"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"HOI object '{object_name}' not found under {object_assets_dir} "
        f"(tried suffixes {suffixes}). Re-download the HF dataset if needed."
    )


def _make_object_mj_spec(
    object_name: str,
    *,
    disable_gravity: bool = False,
):
    """Build a floating rigid-body MjSpec from XML or STL for ``object_name``."""
    import mujoco

    try:
        xml_path = _find_object_file(object_name, (".xml",))
    except FileNotFoundError:
        xml_path = None

    if xml_path is not None:
        spec = mujoco.MjSpec.from_file(str(xml_path))
    else:
        stl_path = _find_object_file(object_name, (".stl",))
        gravcomp = "1" if disable_gravity else "0"
        xml = f"""
<mujoco model="{object_name}">
  <compiler meshdir="{stl_path.parent}" angle="radian"/>
  <asset>
    <mesh name="{object_name}" file="{stl_path.name}"/>
  </asset>
  <worldbody>
    <body name="{object_name}" pos="0 0 0" gravcomp="{gravcomp}">
      <freejoint name="{object_name}_freejoint"/>
      <geom type="mesh" mesh="{object_name}" contype="0" conaffinity="0"
            group="1" density="0" rgba="0.55 0.55 0.55 1"/>
      <geom name="{object_name}_collision" type="mesh" mesh="{object_name}"
            contype="1" conaffinity="1" rgba="0.55 0.55 0.55 1"/>
    </body>
  </worldbody>
</mujoco>
"""
        spec = mujoco.MjSpec.from_string(xml)

    if disable_gravity:
        for body in spec.bodies:
            if body.name and body.name != "world":
                body.gravcomp = 1.0
                break
    return spec


def make_isaaclab_cfg(
    object_name: str,
    activate_contact_sensors: bool = True,
    physics: str = "legacy",
    disable_gravity: bool = False,
):
    from isaaclab.assets import RigidObjectCfg
    import isaaclab.sim as sim_utils

    usd_path = _find_object_file(object_name, (".usd", ".usda"))

    if physics not in ("legacy", "consistent", "weave"):
        raise ValueError(f"Unsupported physics profile {physics!r}")
    weave = physics == "weave"
    return RigidObjectCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path),
            mass_props=sim_utils.MassPropertiesCfg(density=200.0) if weave else None,
            activate_contact_sensors=activate_contact_sensors,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=disable_gravity,
                retain_accelerations=False,
                linear_damping=0.0 if weave else 0.001,
                angular_damping=0.0 if weave else 0.001,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.005 if weave else 0.02,
                rest_offset=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )


def make_mjlab_cfg(
    object_name: str,
    activate_contact_sensors: bool = True,
    disable_gravity: bool = False,
):
    """Floating non-articulated EntityCfg for the HOI object (XML / STL)."""
    del activate_contact_sensors  # robot contact sensor covers interactions
    from active_adaptation.assets.asset_cfg import EntityCfg
    from mjlab.utils.spec_config import CollisionCfg

    def spec_fn():
        return _make_object_mj_spec(object_name, disable_gravity=disable_gravity)

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spec_fn=spec_fn,
        articulation=None,
        collisions=(
            CollisionCfg(
                geom_names_expr=(".*_collision.*",),
                contype=1,
                conaffinity=1,
                condim=3,
                priority=0,
                solref=(0.02, 1),
                friction=(1.0, 5e-3, 5e-4),
            ),
        ),
    )


def hoi_object(
    backend: Literal["isaaclab", "isaac", "mjlab"],
    object_name: str,
    activate_contact_sensors: bool = True,
    physics: str = "legacy",
    disable_gravity: bool = False,
):
    """Registry factory for HOI scene objects (Isaac RigidObject / mjlab Entity).

    ``object_name`` selects files under ``data/objects/`` (e.g. ``smalltable``,
    ``smalltable_modified`` → ``**/smalltable_modified.{usd,xml}``).
    """
    if backend in ("isaaclab", "isaac"):
        return make_isaaclab_cfg(
            object_name=object_name,
            physics=physics,
            activate_contact_sensors=activate_contact_sensors,
            disable_gravity=disable_gravity,
        )
    if backend == "mjlab":
        return make_mjlab_cfg(
            object_name=object_name,
            activate_contact_sensors=activate_contact_sensors,
            disable_gravity=disable_gravity,
        )
    raise ValueError(f"Invalid backend: {backend}")


registry.register("asset", "hoi_object", hoi_object)
