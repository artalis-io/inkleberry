# SPDX-License-Identifier: Apache-2.0
"""Build the private Small validator's immutable file list from the reference pin."""
import json
from pathlib import Path
import re

pin = json.loads(Path(__file__).with_name("inkling2_small_reference.json").read_text())
shards = [f"model-{i:05}-of-00024.safetensors" for i in range(1, 25)]
metadata = {"config.json": 2767, "model.safetensors.index.json": 153240, "tokenizer.json": 26178678}
hashes = pin["sha256"]
if set(pin["shard_sizes"]) != set(shards) or set(hashes) != set(shards) | set(metadata):
    raise ValueError("Unexpected Small manifest")
# The text oracle consumes raw IDs. Pin the deployment template separately.
metadata["chat_template.jinja"] = 6868
hashes["chat_template.jinja"] = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
for name in [*metadata, *shards]:
    size = metadata.get(name) or pin["shard_sizes"][name]
    if type(size) is not int or not 0 < size < 2**63 or not re.fullmatch("[a-f0-9]{64}", hashes[name]):
        raise ValueError("Invalid Small pin")
    print(f'{{"{name}", UINT64_C({size}), "{hashes[name]}", {int(name in shards)}}},')
