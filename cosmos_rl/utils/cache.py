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

import json
import os
import shutil
from typing import Optional, Any
from concurrent.futures import ThreadPoolExecutor

import torch

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

from cosmos_rl.utils.logging import logger


_TYPE_FIELD = "__cosmos_cache_type__"
_TENSOR_TYPE = "torch_tensor"
_TUPLE_TYPE = "tuple"
_TORCH_SIZE_TYPE = "torch_size"
_NUMPY_ARRAY_TYPE = "numpy_array"


def _tensor_dtype_from_str(dtype_str: str) -> torch.dtype:
    dtype_name = dtype_str.split(".", maxsplit=1)[-1]
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise ValueError(f"Unsupported tensor dtype: {dtype_str}")
    return dtype


def _encode_cache_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            _TYPE_FIELD: _TENSOR_TYPE,
            "dtype": str(value.dtype),
            "data": value.cpu().tolist(),
        }
    if isinstance(value, torch.Size):
        return {_TYPE_FIELD: _TORCH_SIZE_TYPE, "data": list(value)}
    if isinstance(value, tuple):
        return {_TYPE_FIELD: _TUPLE_TYPE, "data": [_encode_cache_value(v) for v in value]}
    if np is not None:
        if isinstance(value, np.ndarray):
            return {
                _TYPE_FIELD: _NUMPY_ARRAY_TYPE,
                "dtype": str(value.dtype),
                "data": value.tolist(),
            }
        if isinstance(value, np.generic):
            return value.item()
    if isinstance(value, list):
        return [_encode_cache_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode_cache_value(v) for k, v in value.items()}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    raise TypeError(f"Unsupported cache value type: {type(value)}")


def _decode_cache_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode_cache_value(v) for v in value]
    if isinstance(value, dict):
        value_type = value.get(_TYPE_FIELD)
        if value_type == _TENSOR_TYPE:
            dtype = _tensor_dtype_from_str(value["dtype"])
            return torch.tensor(value["data"], dtype=dtype)
        if value_type == _TORCH_SIZE_TYPE:
            return torch.Size(value["data"])
        if value_type == _TUPLE_TYPE:
            return tuple(_decode_cache_value(v) for v in value["data"])
        if value_type == _NUMPY_ARRAY_TYPE:
            if np is None:
                raise ValueError("NumPy is required to rebuild cached ndarray values.")
            array = np.array(value["data"], dtype=value["dtype"])
            return array
        return {k: _decode_cache_value(v) for k, v in value.items()}
    return value


class DiskCache:
    """use disk cache datasets's preprocess data"""

    def __init__(self, cache_path: str):
        self.cache_path = cache_path
        os.makedirs(self.cache_path, exist_ok=True)

        self.max_concurrent_tasks = 4
        self.max_files_per_dir = 10000
        self.executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="disk_cache"
        )

    def __cache_ojb_path(self, idx: int) -> str:
        # avoid too many files in a single directory, limit by filesystem
        # TODO(zjx): we can reduce files count by merge data
        subdir = str(idx // self.max_files_per_dir)
        subdir_path = os.path.join(self.cache_path, subdir)
        os.makedirs(subdir_path, exist_ok=True)
        return os.path.join(subdir_path, f"{idx}.pt")

    def __save_to_disk(self, path: str, obj: Any) -> None:
        def save_obj_helper(cache_obj, cache_path):
            tmp_file = f"{cache_path}.tmp"
            try:
                serialized = _encode_cache_value(cache_obj)
                with open(tmp_file, "w", encoding="utf-8") as tmp_handle:
                    json.dump(serialized, tmp_handle, separators=(",", ":"))
                os.replace(tmp_file, cache_path)
            except Exception:
                if os.path.exists(tmp_file):
                    os.remove(tmp_file)

        self.executor.submit(save_obj_helper, obj, path)

    def set(self, idx: int, obj: Any) -> None:
        if self.executor._work_queue.qsize() > self.max_concurrent_tasks:
            return

        # Create a task to run the async operation
        cachePath = self.__cache_ojb_path(idx)
        self.__save_to_disk(cachePath, obj)

    def get(self, idx: int) -> Optional[Any]:
        cachePath = self.__cache_ojb_path(idx)
        if os.path.exists(cachePath):
            try:
                with open(cachePath, "r", encoding="utf-8") as cache_file:
                    serialized = json.load(cache_file)
                return _decode_cache_value(serialized)
            except Exception as e:
                logger.error(f"Failed to load cache file {cachePath}: {e}")
                return None
        return None

    def clear(self) -> None:
        self.executor.shutdown(wait=False)

        if os.path.exists(self.cache_path):
            shutil.rmtree(self.cache_path)
