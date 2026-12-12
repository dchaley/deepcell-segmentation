import argparse
import json
import os
import sys
from typing import TypeVar, Type

import smart_open
from gbatchkit import inputs as gbatchkit_inputs
from gbatchkit import types as gbatchkit_types

from deepcell_imaging.gcp_batch_jobs.types import EnvironmentConfig

ArgType = TypeVar("ArgType")


def get_task_arguments(
    task_name, args_cls: Type[ArgType]
) -> tuple[ArgType, EnvironmentConfig]:
    # gbatchkit doesn't know about the environment config, so read that here
    # and hand the remaining arguments to gbatchkit.
    parser = argparse.ArgumentParser(task_name, add_help=False)
    parser.add_argument(
        "--env_config_uri",
        help="URI to a JSON file containing environment configuration",
        type=str,
        required=False,
    )

    env_config = None

    # If needed, we could change this to act on an args list passed
    # as a parameter, instead of just using implicit sys.argv
    parsed_args, args_remainder = parser.parse_known_args(sys.argv[1:])

    if parsed_args.env_config_uri:
        with smart_open.open(parsed_args.env_config_uri, "r") as env_config_file:
            env_config = EnvironmentConfig(**json.load(env_config_file))

    # In Batch, no flags are passed: gbatchkit reads the task from the file at
    # GBATCHKIT_ARGS_PATH. Locally, the plain flags are parsed.
    task_args = gbatchkit_inputs.get_task_arguments(
        task_args_cls=args_cls, args=args_remainder, task_name=task_name
    )
    return task_args, env_config


def add_dataset_parameters(
    parser: argparse.ArgumentParser, require_measurement_parameters: bool
) -> None:
    subparsers = parser.add_subparsers(help="Mode of operation", dest="mode")

    workspace_parser = subparsers.add_parser("workspace")
    workspace_parser.add_argument(
        "dataset_path",  # positional argument
        help="Path to the dataset",
    )
    workspace_parser.add_argument(
        "--images_subdir",
        help="Subdirectory within the dataset containing the images",
        type=str,
        default="OMETIFF",
    )
    workspace_parser.add_argument(
        "--npz_subdir",
        help="Subdirectory within the dataset containing the image files as numpy arrays",
        type=str,
        default="NPZ_INTERMEDIATE",
    )
    workspace_parser.add_argument(
        "--segmasks_subdir",
        help="Subdirectory within the dataset containing the segmentation masks",
        type=str,
        default="SEGMASK",
    )
    workspace_parser.add_argument(
        "--project_subdir",
        help="Subdirectory within the dataset containing the QuPath project",
        type=str,
        default="PROJ",
    )
    workspace_parser.add_argument(
        "--reports_subdir",
        help="Subdirectory within the dataset containing the QuPath reports",
        type=str,
        default="REPORTS",
    )

    paths_parser = subparsers.add_parser("paths")
    paths_parser.add_argument(
        "--images_path",
        help="Path to the images",
        required=True,
    )
    paths_parser.add_argument(
        "--numpy_path",
        help="Path to the images as numpy arrays",
        required=True,
    )
    paths_parser.add_argument(
        "--segmasks_path",
        help="Path to the segmentation masks",
        required=True,
    )
    paths_parser.add_argument(
        "--project_path",
        help="Path to the QuPath project",
        required=True if require_measurement_parameters else False,
    )
    paths_parser.add_argument(
        "--reports_path",
        help="Path to the QuPath reports",
        required=True if require_measurement_parameters else False,
    )


def get_dataset_paths(args) -> dict:
    if args.mode == "workspace":
        image_root = os.path.join(args.dataset_path, args.images_subdir)
        npz_root = os.path.join(args.dataset_path, args.npz_subdir)
        masks_output_root = os.path.join(args.dataset_path, args.segmasks_subdir)
        project_root = os.path.join(args.dataset_path, args.project_subdir)
        reports_root = os.path.join(args.dataset_path, args.reports_subdir)
    elif args.mode == "paths":
        image_root = args.images_path
        npz_root = args.numpy_path
        masks_output_root = args.segmasks_path
        project_root = args.project_path
        reports_root = args.reports_path
    else:
        raise ValueError(f"Invalid mode: {args.mode}")

    return {
        "image_root": image_root,
        "npz_root": npz_root,
        "masks_output_root": masks_output_root,
        "project_root": project_root,
        "reports_root": reports_root,
    }


# Parse strings in the format:
# machine_type:provisioning_model+accelerator_type:accelerator_count
# where each part is optional. See gbatchkit.types.parse_compute_config.
#
# Unlike gbatchkit, a missing machine type defaults to n1-standard-4.
DEFAULT_MACHINE_TYPE = "n1-standard-4"


def parse_compute_config(compute_str: str) -> gbatchkit_types.ComputeConfig:
    machine_type = compute_str.split("+")[0].split(":")[0]
    if not machine_type:
        compute_str = DEFAULT_MACHINE_TYPE + compute_str
    return gbatchkit_types.parse_compute_config(compute_str)
