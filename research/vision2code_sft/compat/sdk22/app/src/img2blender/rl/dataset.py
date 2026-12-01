"""Small frozen manifest loader; no HF download/build cache is necessary."""

import json
from pathlib import Path

from datasets import Dataset
from nemo_rl.data.datasets.raw_dataset import RawDataset
from nemo_rl.data.interfaces import NemoGymSourceIdentity

from img2blender.storage import file_hash


class BlenderManifestDataset(RawDataset):
    def __init__(self, data_path: str, repeat: int = 1, **kwargs):
        if repeat != 1:
            raise ValueError("Padding is explicit; dataset repetition is forbidden")
        path = Path(data_path).resolve()
        self.task_name = "blender_reconstruction"
        before = path.stat()
        lines = path.read_text().splitlines()
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if len(lines) != manifest["rows"] or file_hash(path) != manifest["train_sha256"]:
            raise ValueError("Frozen epoch rows or manifest hash differ")
        self.agent_name_sources = frozenset({NemoGymSourceIdentity.from_stat(str(path), before)})
        if not next(iter(self.agent_name_sources)).matches(path.stat()):
            raise ValueError("Manifest changed while loading")
        self.dataset = Dataset.from_dict(
            {"extra_env_info": lines, "task_name": [self.task_name] * len(lines)}
        )
