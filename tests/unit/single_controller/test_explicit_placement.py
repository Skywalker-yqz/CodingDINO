"""Disjoint full-node placement for a 64-learner / 192-rollout allocation."""

from unittest.mock import MagicMock

import pytest

from nemo_rl.algorithms.single_controller_utils import setup as sc_setup_mod
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from tests.unit.single_controller.test_ppo_setup import _make_master_config


def placement_config():
    config = _make_master_config()
    addresses = [f"10.0.0.{i}" for i in range(1, 33)]
    config.cluster = ClusterConfig(
        num_nodes=32,
        gpus_per_node=8,
        train_node_addresses=addresses[:8],
        inference_node_addresses=addresses[8:],
    )
    config.policy["generation"]["colocated"] = {
        "enabled": False,
        "resources": {"num_nodes": 24, "gpus_per_node": 8},
    }
    live = [
        {
            "Alive": True,
            "NodeID": str(i),
            "Resources": {f"node:{address}": 1.0, "GPU": 8},
        }
        for i, address in enumerate(addresses)
    ]
    return config, live


def test_assigns_exact_disjoint_64_and_192_gpus(monkeypatch):
    config, live = placement_config()
    factory = MagicMock()
    monkeypatch.setattr(sc_setup_mod.ray, "nodes", lambda: live)
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", factory)
    sc_setup_mod._build_clusters(config)
    training, inference = [call.kwargs for call in factory.call_args_list]
    assert training["bundle_ct_per_node_list"] == [8] * 8
    assert inference["bundle_ct_per_node_list"] == [8] * 24
    assert training["node_resource_constraints"] == [
        {f"node:10.0.0.{i}": 0.001} for i in range(1, 9)
    ]
    assert inference["node_resource_constraints"] == [
        {f"node:10.0.0.{i}": 0.001} for i in range(9, 33)
    ]


@pytest.mark.parametrize(
    "bad",
    ["overlap", "missing", "alias", "capacity", "colocated", "partial", "segment"],
)
def test_invalid_explicit_placement_allocates_nothing(monkeypatch, bad):
    config, live = placement_config()
    if bad == "overlap":
        config.cluster.inference_node_addresses[0] = (
            config.cluster.train_node_addresses[0]
        )
    elif bad == "missing":
        live.pop()
    elif bad == "alias":
        live[1]["NodeID"] = live[0]["NodeID"]
    elif bad == "capacity":
        live[0]["Resources"]["GPU"] = 4
    elif bad == "colocated":
        config.policy["generation"]["colocated"]["enabled"] = True
    elif bad == "partial":
        config.cluster.inference_node_addresses = None
    elif bad == "segment":
        config.cluster.segment_size = 1
    factory = MagicMock()
    monkeypatch.setattr(sc_setup_mod.ray, "nodes", lambda: live)
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", factory)
    with pytest.raises(ValueError, match="[Ee]xplicit"):
        sc_setup_mod._build_clusters(config)
    factory.assert_not_called()
