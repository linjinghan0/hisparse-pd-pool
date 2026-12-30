# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy

from vllm.config import DeviceConfig, VllmConfig
from vllm.v1.engine.utils import _apply_dp_identity_suffix


def test_instance_id_survives_config_revalidation():
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    initial = config.instance_id
    assert initial
    config.__post_init__()
    assert config.instance_id == initial


def test_instance_id_preserves_explicit_and_dp_specific_ids():
    base = VllmConfig(device_config=DeviceConfig(device="cpu"), instance_id="run")
    assert base.instance_id == "run"
    for rank in (0, 1):
        config = copy(base)
        _apply_dp_identity_suffix(config, rank)
        config.__post_init__()
        assert config.instance_id == f"run_dp{rank}"
    assert base.instance_id == "run"
