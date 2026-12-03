"""Dataset-specific settings for the two environments in this reproduction."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dataset_name: str
    checkpoint: str
    h5_path: str
    embeddings_path: str
    action_dim: int
    descriptor_key: str
    descriptor_dim: int
    candidates: int
    env_name: str
    cache_keys: list[str]
    context_key: str | None = None
    callables: list[dict] = field(default_factory=list)
    world_kwargs: dict = field(default_factory=dict)
    goal_offset: int = 25
    action_block: int = 5
    horizon: int = 5

    @property
    def plan_len(self) -> int:
        return self.horizon * self.action_block

    @property
    def proposal_action_dim(self) -> int:
        return self.action_dim * self.action_block


SPECS: dict[str, DatasetSpec] = {
    "tworoom": DatasetSpec(
        name="tworoom",
        dataset_name="tworoom",
        checkpoint="/root/.stable-wm/checkpoints/tworoom/lewm",
        h5_path="/root/.stable-wm/datasets/tworoom.h5",
        embeddings_path="/zr/YCB/GCIDM/embeddings/tworoom.npz",
        action_dim=2,
        descriptor_key="proprio",
        descriptor_dim=2,
        candidates=4,
        env_name="swm/TwoRoom-v1",
        context_key="proprio",
        cache_keys=["action", "proprio"],
        callables=[
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
    ),
    "cube": DatasetSpec(
        name="cube",
        dataset_name="ogbench/cube_single_expert",
        checkpoint="/root/.stable-wm/checkpoints/ogb_cube/lewm",
        h5_path="/root/.stable-wm/datasets/cube_single_expert.h5",
        embeddings_path="/zr/YCB/GCIDM/embeddings/cube.npz",
        action_dim=5,
        descriptor_key="privileged_block_0_pos",
        descriptor_dim=3,
        candidates=1,
        env_name="swm/OGBCube-v0",
        context_key="observation",
        cache_keys=["action"],
        callables=[
            {"method": "set_state", "args": {
                "qpos": {"value": "qpos"}, "qvel": {"value": "qvel"},
            }},
            {"method": "set_target_pos", "args": {
                "cube_id": {"value": 0, "in_dataset": False},
                "target_pos": {"value": "goal_privileged_block_0_pos"},
                "target_quat": {"value": "goal_privileged_block_0_quat"},
            }},
        ],
        world_kwargs={
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
        },
    ),
}


def get_spec(name: str) -> DatasetSpec:
    try:
        return SPECS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dataset: {name}") from exc
