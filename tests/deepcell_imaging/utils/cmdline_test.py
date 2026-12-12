import argparse
import json
import os

import pytest
import sys
from unittest.mock import ANY, patch

from pydantic import BaseModel, Field

from deepcell_imaging.utils.cmdline import (
    get_task_arguments,
    parse_compute_config,
    add_dataset_parameters,
    get_dataset_paths,
)


class ArgsForTest(BaseModel):
    images_path: str
    segmasks_path: str
    project_path: str
    reports_path: str
    image_filter: str = Field("")


def test_argv_parsing():
    test_args = [
        "prog",
        "--images_path",
        "gs://bucket/images",
        "--segmasks_path",
        "/folder/segmasks",
        "--project_path",
        "/folder/project",
        "--reports_path",
        "gs://bucket/reports",
    ]
    with patch.object(sys, "argv", test_args):
        result, env_config = get_task_arguments("test", ArgsForTest)

    assert dict(result) == {
        "images_path": "gs://bucket/images",
        "segmasks_path": "/folder/segmasks",
        "project_path": "/folder/project",
        "reports_path": "gs://bucket/reports",
        "image_filter": "",
    }


def test_dataset_parsing():
    parser = argparse.ArgumentParser("test")
    add_dataset_parameters(parser, require_measurement_parameters=True)

    test_path_args = [
        "prog",
        "paths",
        "--images_path",
        "gs://bucket/root/images-dir",
        "--segmasks_path",
        "gs://bucket/root/SEGMASK",
        "--numpy_path",
        "gs://bucket/root/NPZ_INTERMEDIATE",
        "--project_path",
        "gs://bucket/root/PROJ",
        "--reports_path",
        "gs://bucket/root/REPORTS",
    ]
    with patch.object(sys, "argv", test_path_args):
        args = parser.parse_args()
        explicit_paths = get_dataset_paths(args)

    test_workspace_args = [
        "prog",
        "workspace",
        "gs://bucket/root/",
        "--images_subdir",
        "images-dir",
    ]
    with patch.object(sys, "argv", test_workspace_args):
        args = parser.parse_args()
        workspace_paths = get_dataset_paths(args)

    assert dict(explicit_paths) == dict(workspace_paths)


def test_batch_task_from_args_path(tmp_path):
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(
        json.dumps(
            [
                {"images_path": "gs://root/other", "segmasks_path": "/other"},
                {
                    "images_path": "gs://root/images",
                    "segmasks_path": "/root/segmasks",
                    "project_path": "gs://root/project",
                    "reports_path": "/root/reports",
                },
            ]
        )
    )

    env = {"GBATCHKIT_ARGS_PATH": str(tasks_file), "BATCH_TASK_INDEX": "1"}
    with patch.object(sys, "argv", ["prog"]):
        with patch.dict(os.environ, env):
            result, env_config = get_task_arguments("test", ArgsForTest)

    assert env_config is None
    assert result.images_path == "gs://root/images"
    assert result.segmasks_path == "/root/segmasks"
    assert result.project_path == "gs://root/project"
    assert result.reports_path == "/root/reports"
    assert result.image_filter == ""


def test_plain_flags_and_env_config(tmp_path):
    env_config_file = tmp_path / "env.json"
    env_config_file.write_text(
        json.dumps(
            {
                "region": "a-region",
                "segment_container_image": "seg",
                "segment_model_path": "model",
                "segment_model_hash": "hash",
                "quantify_container_image": "quant",
            }
        )
    )
    test_args = [
        "prog",
        "--env_config_uri",
        str(env_config_file),
        "--images_path=gs://root/images",
        "--segmasks_path=/root/segmasks",
        "--project_path=gs://root/project",
        "--reports_path=/root/reports",
    ]
    with patch.object(sys, "argv", test_args):
        result, env_config = get_task_arguments("test", ArgsForTest)

    assert env_config.region == "a-region"
    assert result.images_path == "gs://root/images"
    assert result.reports_path == "/root/reports"


def test_parse_compute_config():
    compute_config = parse_compute_config("n123-standard-456:ABC+fast-gpu:321")
    assert compute_config.machine_type == "n123-standard-456"
    assert compute_config.provisioning_model == "ABC"
    assert compute_config.accelerator_type == "fast-gpu"
    assert compute_config.accelerator_count == 321

    compute_config = parse_compute_config("")
    assert compute_config.machine_type == "n1-standard-4"
    assert compute_config.provisioning_model == "SPOT"
    assert compute_config.accelerator_type == ""
    assert compute_config.accelerator_count == 0

    compute_config = parse_compute_config("a-b-c")
    assert compute_config.machine_type == "a-b-c"
    assert compute_config.provisioning_model == "SPOT"
    assert compute_config.accelerator_type == ""
    assert compute_config.accelerator_count == 0

    compute_config = parse_compute_config(":SPOT")
    assert compute_config.machine_type == "n1-standard-4"
    assert compute_config.provisioning_model == "SPOT"
    assert compute_config.accelerator_type == ""
    assert compute_config.accelerator_count == 0

    with pytest.raises(ValueError):
        # Should fail, gpu count w/o gpu
        parse_compute_config("machine:SPOT+:3")

    compute_config = parse_compute_config("+gpu:3")
    assert compute_config.machine_type == "n1-standard-4"
    assert compute_config.provisioning_model == "SPOT"
    assert compute_config.accelerator_type == "gpu"
    assert compute_config.accelerator_count == 3

    compute_config = parse_compute_config("+gpu")
    assert compute_config.machine_type == "n1-standard-4"
    assert compute_config.provisioning_model == "SPOT"
    assert compute_config.accelerator_type == "gpu"
    assert compute_config.accelerator_count == 1

    compute_config = parse_compute_config("machine+gpu")
    assert compute_config.machine_type == "machine"
    assert compute_config.provisioning_model == "SPOT"
    assert compute_config.accelerator_type == "gpu"
    assert compute_config.accelerator_count == 1

    compute_config = parse_compute_config("+fast-gpu")
    assert compute_config.machine_type == "n1-standard-4"
    assert compute_config.accelerator_type == "fast-gpu"
    assert compute_config.accelerator_count == 1

    compute_config = parse_compute_config(":STANDARD")
    assert compute_config.machine_type == "n1-standard-4"
    assert compute_config.provisioning_model == "STANDARD"
