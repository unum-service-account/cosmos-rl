# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import tempfile
import time
import unittest

import torch

from cosmos_rl.utils.cache import DiskCache


class TestDiskCache(unittest.TestCase):
    def test_disk_cache(self):
        cache_dir = tempfile.mkdtemp()
        cache = DiskCache(cache_dir)
        cache.set(0, "test")
        time.sleep(1)
        assert cache.get(0) == "test"

        cache.clear()
        assert not os.path.exists(cache_dir)

    def test_disk_cache_supports_tensors(self):
        cache_dir = tempfile.mkdtemp()
        cache = DiskCache(cache_dir)
        tensor_payload = {
            "token_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
            "label_ids": [1, 2, 3],
        }
        cache.set(5, tensor_payload)
        time.sleep(1)

        restored = cache.get(5)
        assert isinstance(restored["token_ids"], torch.Tensor)
        assert torch.equal(restored["token_ids"], tensor_payload["token_ids"])
        assert restored["label_ids"] == tensor_payload["label_ids"]

        cache.clear()


if __name__ == "__main__":
    unittest.main()
