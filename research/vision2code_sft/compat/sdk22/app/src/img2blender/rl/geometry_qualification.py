"""Verify terminal geometry evidence without exposing truth to the policy."""

from pathlib import Path

from img2blender.evaluation.geometry_contract import SCORER_VERSIONS, aggregate
from img2blender.storage import digest, file_hash, read_json


def verify_terminal_geometry(root, identity, read, evidence):
    cfg = identity["environment_config"]["evaluation"]["geometry"]
    private = identity["geometry_ground_truth"]
    if file_hash(Path(private["path"])) != private["sha256"]:
        raise ValueError("Qualification GT manifest changed")
    truth = {r["task_id"]: r for r in read_json(Path(private["path"]))["tasks"]}
    count = 0
    for path in sorted((root / "environment/episodes").glob("*/state.json")):
        state = read(path)
        if state.get("status") != "terminal":
            raise ValueError("Incomplete episode cannot qualify")
        value = state["evaluation"]
        if value.get("version") != SCORER_VERSIONS[cfg.get('scorer', 'structure_v1')] or value.get("quality_feedback_to_policy") is not False:
            raise ValueError("Wrong reward or policy-feedback contract")
        selected = state.get("selected")
        if not selected:
            if value["score"] != 0 or value["asset_valid"]:
                raise ValueError("Missing candidate must receive zero geometry reward")
            continue
        folder = path.parent / "actions" / selected
        if read(folder / "geometry_reward.json") != value:
            raise ValueError("Geometry receipt differs from terminal reward")
        spec = value["spec"]
        gt = truth[spec["task_id"]]
        checks = {
            "source": folder / "source.py",
            "scene": folder / "scene.blend",
            "reference": path.parent / "reference.png",
        }
        if (
            any(file_hash(p) != spec[k] for k, p in checks.items())
            or digest(spec) != value["identity"]
        ):
            raise ValueError("Selected geometry/input changed")
        if (
            gt["geometry_sha256"] != spec["gt"]
            or file_hash(Path(gt["geometry_path"])) != spec["gt"]
        ):
            raise ValueError("Reward uses a different GT")
        if value["evaluator_identity"]["gt_manifest_sha256"] != private["sha256"]:
            raise ValueError("Scorer GT registry differs")
        if file_hash(folder / "technical.json") != value["technical_sha256"]:
            raise ValueError("Technical receipt changed")
        expected = aggregate(
            value["asset_valid"],
            value["metrics"],
            value["costs"],
            {},
            value["termination_reason"],
            threshold=cfg["threshold"],
            scorer=cfg.get('scorer', 'structure_v1'),
        )
        for key in expected:
            if value[key] != expected[key]:
                raise ValueError("Geometry reward mismatch: " + key)
        if value["asset_valid"]:
            scored = read(folder / "geometry_evaluation/score/result.json")
            metrics = value["metrics"]
            if (
                scored["score"] != metrics["geometry_score"]
                or scored["components"] != metrics["components"]
            ):
                raise ValueError("Geometry score receipt mismatch")
            geom = folder / "geometry_evaluation/export/geometry.npz"
            if file_hash(geom) != metrics["candidate_geometry_sha256"]:
                raise ValueError("Exported candidate geometry changed")
            checks["geometry"] = geom
            count += 1
        for p in checks.values():
            evidence[str(p.relative_to(root))] = file_hash(p)
    if not count:
        raise ValueError("No valid terminal geometry inference was qualified")
    return count
