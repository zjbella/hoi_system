from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import hoi1
from active_adaptation.registry import Registry
from active_adaptation.utils.symmetry import mirrored

registry = Registry.instance()

_SRC_DIR = Path(hoi1.__path__[0]).parent
ASSETS_DIR = _SRC_DIR / "assets" / "unitree_g1"
URDF_PATH = ASSETS_DIR / "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
MJCF_PATH = ASSETS_DIR / "g1_29dof_rev_1_0_with_inspire_hand_DFQ.xml"
MJCF_SIMPLIFIED_PATH = ASSETS_DIR / "g1_insipre_hand_capsule.xml"
USD_PATH = ASSETS_DIR / "g1_inspire_flattened.usd"

JOINT_NAMES_SIMULATION = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
    "L_index_proximal_joint", "L_middle_proximal_joint", "L_pinky_proximal_joint",
    "L_ring_proximal_joint", "L_thumb_proximal_yaw_joint",
    "R_index_proximal_joint", "R_middle_proximal_joint", "R_pinky_proximal_joint",
    "R_ring_proximal_joint", "R_thumb_proximal_yaw_joint",
    "L_index_intermediate_joint", "L_middle_intermediate_joint", "L_pinky_intermediate_joint",
    "L_ring_intermediate_joint", "L_thumb_proximal_pitch_joint",
    "R_index_intermediate_joint", "R_middle_intermediate_joint", "R_pinky_intermediate_joint",
    "R_ring_intermediate_joint", "R_thumb_proximal_pitch_joint",
    "L_thumb_intermediate_joint", "R_thumb_intermediate_joint",
    "L_thumb_distal_joint", "R_thumb_distal_joint",
]

BODY_NAMES_SIMULATION = [
    "pelvis", "pelvis_contour_link", "head_link", "logo_link",
    "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link",
    "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
    "L_hand_base_link", "R_hand_base_link",
    "L_index_proximal", "L_middle_proximal", "L_pinky_proximal", "L_ring_proximal",
    "L_thumb_proximal_base", "R_index_proximal", "R_middle_proximal", "R_pinky_proximal",
    "R_ring_proximal", "R_thumb_proximal_base",
    "L_index_intermediate", "L_middle_intermediate", "L_pinky_intermediate", "L_ring_intermediate",
    "L_thumb_proximal", "R_index_intermediate", "R_middle_intermediate", "R_pinky_intermediate",
    "R_ring_intermediate", "R_thumb_proximal",
    "L_thumb_intermediate", "R_thumb_intermediate", "L_thumb_distal", "R_thumb_distal",
]

_BILATERAL_JOINT_SYMMETRY = mirrored(
    {
        "left_hip_pitch_joint": (1, "right_hip_pitch_joint"),
        "left_hip_roll_joint": (-1, "right_hip_roll_joint"),
        "left_hip_yaw_joint": (-1, "right_hip_yaw_joint"),
        "left_knee_joint": (1, "right_knee_joint"),
        "left_shoulder_pitch_joint": (1, "right_shoulder_pitch_joint"),
        "left_ankle_pitch_joint": (1, "right_ankle_pitch_joint"),
        "left_shoulder_roll_joint": (-1, "right_shoulder_roll_joint"),
        "left_ankle_roll_joint": (-1, "right_ankle_roll_joint"),
        "left_shoulder_yaw_joint": (-1, "right_shoulder_yaw_joint"),
        "left_elbow_joint": (1, "right_elbow_joint"),
        "left_wrist_roll_joint": (-1, "right_wrist_roll_joint"),
        "left_wrist_pitch_joint": (1, "right_wrist_pitch_joint"),
        "left_wrist_yaw_joint": (-1, "right_wrist_yaw_joint"),
        "L_index_proximal_joint": (1, "R_index_proximal_joint"),
        "L_middle_proximal_joint": (1, "R_middle_proximal_joint"),
        "L_pinky_proximal_joint": (1, "R_pinky_proximal_joint"),
        "L_ring_proximal_joint": (1, "R_ring_proximal_joint"),
        "L_thumb_proximal_yaw_joint": (1, "R_thumb_proximal_yaw_joint"),
        "L_index_intermediate_joint": (1, "R_index_intermediate_joint"),
        "L_middle_intermediate_joint": (1, "R_middle_intermediate_joint"),
        "L_pinky_intermediate_joint": (1, "R_pinky_intermediate_joint"),
        "L_ring_intermediate_joint": (1, "R_ring_intermediate_joint"),
        "L_thumb_proximal_pitch_joint": (1, "R_thumb_proximal_pitch_joint"),
        "L_thumb_intermediate_joint": (1, "R_thumb_intermediate_joint"),
        "L_thumb_distal_joint": (1, "R_thumb_distal_joint"),
    }
)
_MIDLINE_JOINT_SYMMETRY = {
    "waist_yaw_joint": (-1, "waist_yaw_joint"),
    "waist_roll_joint": (-1, "waist_roll_joint"),
    "waist_pitch_joint": (1, "waist_pitch_joint"),
}
JOINT_SYMMETRY_MAPPING = {**_BILATERAL_JOINT_SYMMETRY, **_MIDLINE_JOINT_SYMMETRY}

_BILATERAL_SPATIAL_SYMMETRY = mirrored(
    {
        "left_hip_pitch_link": "right_hip_pitch_link",
        "left_hip_roll_link": "right_hip_roll_link",
        "left_hip_yaw_link": "right_hip_yaw_link",
        "left_knee_link": "right_knee_link",
        "left_shoulder_pitch_link": "right_shoulder_pitch_link",
        "left_ankle_pitch_link": "right_ankle_pitch_link",
        "left_shoulder_roll_link": "right_shoulder_roll_link",
        "left_ankle_roll_link": "right_ankle_roll_link",
        "left_shoulder_yaw_link": "right_shoulder_yaw_link",
        "left_elbow_link": "right_elbow_link",
        "left_wrist_roll_link": "right_wrist_roll_link",
        "left_wrist_pitch_link": "right_wrist_pitch_link",
        "left_wrist_yaw_link": "right_wrist_yaw_link",
        "L_hand_base_link": "R_hand_base_link",
        "L_index_proximal": "R_index_proximal",
        "L_middle_proximal": "R_middle_proximal",
        "L_pinky_proximal": "R_pinky_proximal",
        "L_ring_proximal": "R_ring_proximal",
        "L_thumb_proximal_base": "R_thumb_proximal_base",
        "L_index_intermediate": "R_index_intermediate",
        "L_middle_intermediate": "R_middle_intermediate",
        "L_pinky_intermediate": "R_pinky_intermediate",
        "L_ring_intermediate": "R_ring_intermediate",
        "L_thumb_proximal": "R_thumb_proximal",
        "L_thumb_intermediate": "R_thumb_intermediate",
        "L_thumb_distal": "R_thumb_distal",
    }
)
_MIDLINE_SPATIAL_SYMMETRY = {
    "pelvis": "pelvis",
    "pelvis_contour_link": "pelvis_contour_link",
    "head_link": "head_link",
    "logo_link": "logo_link",
    "waist_yaw_link": "waist_yaw_link",
    "waist_roll_link": "waist_roll_link",
    "torso_link": "torso_link",
}
SPATIAL_SYMMETRY_MAPPING = {**_BILATERAL_SPATIAL_SYMMETRY, **_MIDLINE_SPATIAL_SYMMETRY}

if not set(JOINT_NAMES_SIMULATION) == set(JOINT_SYMMETRY_MAPPING):
    raise ValueError(
        "Incomplete joint symmetry mapping: "
        f"{set(JOINT_NAMES_SIMULATION) - set(JOINT_SYMMETRY_MAPPING)}"
    )
if not set(BODY_NAMES_SIMULATION) == set(SPATIAL_SYMMETRY_MAPPING):
    raise ValueError(
        "Incomplete spatial symmetry mapping: "
        f"{set(BODY_NAMES_SIMULATION) - set(SPATIAL_SYMMETRY_MAPPING)}"
    )

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQ = 10 * 2.0 * math.pi
DAMPING_RATIO = 2.0
STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2
DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

INIT_POS = (0.0, 0.0, 0.76)
INIT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


def make_isaaclab_cfg(self_collisions: bool = False, simplified: bool = False):
    from isaaclab.sensors import ContactSensorCfg
    from active_adaptation.assets.asset_cfg import (
        AssetSpec,
        ArticulationCfg,
        ImplicitActuatorCfg,
        sim_utils,
    )

    asset_cfg = ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD_PATH),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.02,
                rest_offset=0.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=self_collisions,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=INIT_POS,
            joint_pos=INIT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        actuators={
            "g1": ImplicitActuatorCfg(
                joint_names_expr=[
                    ".*_hip_yaw_joint",
                    ".*_hip_roll_joint",
                    ".*_hip_pitch_joint",
                    ".*_knee_joint",
                    ".*_ankle_pitch_joint",
                    ".*_ankle_roll_joint",
                    "waist_roll_joint",
                    "waist_pitch_joint",
                    "waist_yaw_joint",
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_joint",
                    ".*_wrist_roll_joint",
                    ".*_wrist_pitch_joint",
                    ".*_wrist_yaw_joint",
                ],
                effort_limit_sim={
                    ".*_hip_yaw_joint": 88.0,
                    ".*_hip_roll_joint": 139.0,
                    ".*_hip_pitch_joint": 88.0,
                    ".*_knee_joint": 139.0,
                    ".*_ankle_pitch_joint": 50.0,
                    ".*_ankle_roll_joint": 50.0,
                    "waist_roll_joint": 50.0,
                    "waist_pitch_joint": 50.0,
                    "waist_yaw_joint": 88.0,
                    ".*_shoulder_pitch_joint": 25.0,
                    ".*_shoulder_roll_joint": 25.0,
                    ".*_shoulder_yaw_joint": 25.0,
                    ".*_elbow_joint": 25.0,
                    ".*_wrist_roll_joint": 25.0,
                    ".*_wrist_pitch_joint": 5.0,
                    ".*_wrist_yaw_joint": 5.0,
                },
                velocity_limit_sim={
                    ".*_hip_yaw_joint": 32.0,
                    ".*_hip_roll_joint": 20.0,
                    ".*_hip_pitch_joint": 32.0,
                    ".*_knee_joint": 20.0,
                    ".*_ankle_.*": 37.0,
                    "waist_.*": 37.0,
                    ".*_shoulder_.*": 37.0,
                    ".*_elbow_joint": 37.0,
                    ".*_wrist_roll_joint": 37.0,
                    ".*_wrist_pitch_joint": 22.0,
                    ".*_wrist_yaw_joint": 22.0,
                },
                stiffness={
                    ".*_hip_pitch_joint": STIFFNESS_7520_14,
                    ".*_hip_roll_joint": STIFFNESS_7520_22,
                    ".*_hip_yaw_joint": STIFFNESS_7520_14,
                    ".*_knee_joint": STIFFNESS_7520_22,
                    ".*_ankle_.*": 2.0 * STIFFNESS_5020,
                    "waist_roll_joint": 2.0 * STIFFNESS_5020,
                    "waist_pitch_joint": 2.0 * STIFFNESS_5020,
                    "waist_yaw_joint": STIFFNESS_7520_14,
                    ".*_shoulder_.*": STIFFNESS_5020,
                    ".*_elbow_joint": STIFFNESS_5020,
                    ".*_wrist_roll_joint": STIFFNESS_5020,
                    ".*_wrist_pitch_joint": STIFFNESS_4010,
                    ".*_wrist_yaw_joint": STIFFNESS_4010,
                },
                damping={
                    ".*_hip_pitch_joint": DAMPING_7520_14,
                    ".*_hip_roll_joint": DAMPING_7520_22,
                    ".*_hip_yaw_joint": DAMPING_7520_14,
                    ".*_knee_joint": DAMPING_7520_22,
                    ".*_ankle_.*": 2.0 * DAMPING_5020,
                    "waist_roll_joint": 2.0 * DAMPING_5020,
                    "waist_pitch_joint": 2.0 * DAMPING_5020,
                    "waist_yaw_joint": DAMPING_7520_14,
                    ".*_shoulder_.*": DAMPING_5020,
                    ".*_elbow_joint": DAMPING_5020,
                    ".*_wrist_roll_joint": DAMPING_5020,
                    ".*_wrist_pitch_joint": DAMPING_4010,
                    ".*_wrist_yaw_joint": DAMPING_4010,
                },
                armature={
                    ".*_hip_pitch_joint": ARMATURE_7520_14,
                    ".*_hip_roll_joint": ARMATURE_7520_22,
                    ".*_hip_yaw_joint": ARMATURE_7520_14,
                    ".*_knee_joint": ARMATURE_7520_22,
                    ".*_ankle_.*": 2.0 * ARMATURE_5020,
                    "waist_roll_joint": 2.0 * ARMATURE_5020,
                    "waist_pitch_joint": 2.0 * ARMATURE_5020,
                    "waist_yaw_joint": ARMATURE_7520_14,
                    ".*_shoulder_.*": ARMATURE_5020,
                    ".*_elbow_joint": ARMATURE_5020,
                    ".*_wrist_roll_joint": ARMATURE_5020,
                    ".*_wrist_pitch_joint": ARMATURE_4010,
                    ".*_wrist_yaw_joint": ARMATURE_4010,
                },
                friction=0.01,
            ),
            "hand": ImplicitActuatorCfg(
                # Driver joints only; mimic joints are passive in the URDF:
                # *_thumb_intermediate/distal, *_index/middle/ring/pinky_intermediate
                joint_names_expr=[
                    ".*_thumb_proximal_yaw_joint",
                    ".*_thumb_proximal_pitch_joint",
                    ".*_index_proximal_joint",
                    ".*_middle_proximal_joint",
                    ".*_ring_proximal_joint",
                    ".*_pinky_proximal_joint",
                ],
                effort_limit_sim=1.0,
                velocity_limit_sim={
                    ".*_thumb_proximal_pitch_joint": 1.7,
                    ".*_thumb_proximal_yaw_joint": 2.9,
                    ".*_(index|middle|ring|pinky)_proximal_joint": 4.3,
                },
                stiffness=5.0,
                damping=0.5,
                armature=0.001,
                friction=0.01,
            ),
            "hand_passive": ImplicitActuatorCfg(
                joint_names_expr=[
                    ".*_thumb_intermediate_joint",
                    ".*_thumb_distal_joint",
                    ".*_index_intermediate_joint",
                    ".*_middle_intermediate_joint",
                    ".*_ring_intermediate_joint",
                    ".*_pinky_intermediate_joint",
                ],
                effort_limit_sim=1.0,
                stiffness=0.0,
                damping=0.0,
                armature=0.001,
                friction=0.01,
            )
        },
        joint_symmetry_mapping=JOINT_SYMMETRY_MAPPING,
        spatial_symmetry_mapping=SPATIAL_SYMMETRY_MAPPING,
        joint_names_simulation=JOINT_NAMES_SIMULATION,
        body_names_simulation=BODY_NAMES_SIMULATION,
    )
    sensors = {
        "contact_forces": ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            track_air_time=True,
            history_length=3,
        )
    }
    return AssetSpec(config=asset_cfg, sensors=sensors)


def make_mjlab_cfg(simplified: bool = False):
    import mujoco
    from active_adaptation.assets.asset_cfg import AssetSpec, EntityCfg
    from mjlab.actuator import BuiltinPdActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.utils.spec_config import CollisionCfg

    def spec_fn():
        return mujoco.MjSpec.from_file(str(MJCF_SIMPLIFIED_PATH if simplified else MJCF_PATH))

    cfg = EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=INIT_POS,
            joint_pos=INIT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        spec_fn=spec_fn,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPdActuatorCfg(
                    target_names_expr=(".*_hip_yaw_joint", ".*_hip_pitch_joint", "waist_yaw_joint"),
                    effort_limit=88.0,
                    stiffness=STIFFNESS_7520_14,
                    damping=DAMPING_7520_14,
                    armature=ARMATURE_7520_14,
                    frictionloss=0.01,
                    viscous_damping=0.2,
                ),
                BuiltinPdActuatorCfg(
                    target_names_expr=(".*_hip_roll_joint", ".*_knee_joint"),
                    effort_limit=139.0,
                    stiffness=STIFFNESS_7520_22,
                    damping=DAMPING_7520_22,
                    armature=ARMATURE_7520_22,
                    frictionloss=0.01,
                    viscous_damping=0.2,
                ),
                BuiltinPdActuatorCfg(
                    target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint", "waist_roll_joint", "waist_pitch_joint"),
                    effort_limit=50.0,
                    stiffness=2.0 * STIFFNESS_5020,
                    damping=2.0 * DAMPING_5020,
                    armature=2.0 * ARMATURE_5020,
                    frictionloss=0.01,
                    viscous_damping=0.2,
                ),
                BuiltinPdActuatorCfg(
                    target_names_expr=(".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint", ".*_wrist_roll_joint"),
                    effort_limit=25.0,
                    stiffness=STIFFNESS_5020,
                    damping=DAMPING_5020,
                    armature=ARMATURE_5020,
                    frictionloss=0.01,
                    viscous_damping=0.2,
                ),
                BuiltinPdActuatorCfg(
                    target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
                    effort_limit=5.0,
                    stiffness=STIFFNESS_4010,
                    damping=DAMPING_4010,
                    armature=ARMATURE_4010,
                    frictionloss=0.01,
                    viscous_damping=0.2,
                ),
                # Drivers only; intermediate/distal fingers are coupled via MJCF
                # <equality> mimic constraints (see g1_*_inspire_hand_DFQ.xml).
                BuiltinPdActuatorCfg(
                    target_names_expr=(
                        ".*_thumb_proximal_yaw_joint",
                        ".*_thumb_proximal_pitch_joint",
                        ".*_index_proximal_joint",
                        ".*_middle_proximal_joint",
                        ".*_ring_proximal_joint",
                        ".*_pinky_proximal_joint",
                    ),
                    effort_limit=1.0,
                    stiffness=5.0,
                    damping=0.5,
                    armature=0.01,
                    frictionloss=0.01,
                    viscous_damping=0.2,
                ),
            )
        ),
        collisions=(
            CollisionCfg(
                geom_names_expr=(".*_collision.*",),
                contype=0,
                conaffinity=1,
                # Harden all collision geoms.
                solref=(0.01, 1),
                # Feet + hands need friction for locomotion / grasping.
                # Remaining body colliders stay frictionless (condim=1).
                condim={
                    ".*_foot_collision.*": 6,
                    ".*_(hand|thumb|index|middle|ring|pinky).*_collision.*": 6,
                    ".*_collision.*": 1,
                },
                priority={
                    ".*_foot_collision.*": 1,
                    ".*_(hand|thumb|index|middle|ring|pinky).*_collision.*": 1,
                    ".*": 0,
                },
                friction={
                    ".*_foot_collision.*": (1.0, 5e-3, 5e-4),
                    ".*_(hand|thumb|index|middle|ring|pinky).*_collision.*": (1.0, 5e-3, 5e-4),
                },
            ),
        ),
        joint_symmetry_mapping=JOINT_SYMMETRY_MAPPING,
        spatial_symmetry_mapping=SPATIAL_SYMMETRY_MAPPING,
        joint_names_simulation=JOINT_NAMES_SIMULATION,
        body_names_simulation=BODY_NAMES_SIMULATION,
    )
    sensors = (
        ContactSensorCfg(
            name="contact_forces",
            primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
            # No secondary filter: include terrain and object contacts (Isaac
            # net_forces_w aggregates all contacts the same way).
            secondary=None,
            fields=("found", "force"),
            reduce="maxforce",
            num_slots=1,
            track_air_time=True,
            history_length=3,
        ),
    )
    return AssetSpec(config=cfg, sensors=sensors)


def make_cfg(
    backend: Literal["isaaclab", "isaac", "mjlab"],
    simplified: bool = False,
):
    if backend in ("isaaclab", "isaac"):
        return make_isaaclab_cfg(simplified=simplified)
    if backend == "mjlab":
        return make_mjlab_cfg(simplified=simplified)
    raise ValueError(f"Invalid backend: {backend}")


registry.register("asset", "g1_inspire_hand_urdf", make_cfg)
