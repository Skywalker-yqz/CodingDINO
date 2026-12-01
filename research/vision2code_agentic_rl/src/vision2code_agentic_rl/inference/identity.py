# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check the loaded model advertised by the agent's actual serving backends."""

from pathlib import Path


def validate_model_identity(identity: dict, expected_path: Path) -> None:
    """Require every configured backend to serve the requested local weights."""
    model = identity.get("model")
    backends = identity.get("backends")
    if not model or not isinstance(backends, list) or not backends:
        raise ValueError("Missing active model backend identity")
    urls = set()
    for backend in backends:
        url = backend.get("base_url")
        cards = backend.get("models", [])
        selected = [card for card in cards if card.get("id") == model]
        if not url or url in urls or len(selected) != 1:
            raise ValueError("Incomplete or ambiguous active model backend identity")
        urls.add(url)
        root = selected[0].get("root")
        if (
            not root
            or not Path(root).is_absolute()
            or Path(root).resolve() != expected_path.resolve()
        ):
            raise ValueError(
                "The agent backend did not load the requested model weights"
            )
