import json
import os
import sys
from unittest.mock import ANY, MagicMock, patch

import google.auth.credentials
from gbatchkit.jobs import submit_job, write_task_files
from google.cloud import batch_v1

from deepcell_imaging.gcp_batch_jobs.segment import (
    build_segment_job_tasks,
    make_segmentation_tasks,
)
from deepcell_imaging.gcp_batch_jobs.types import (
    GatherBenchmarkArgs,
    NetworkInterfaceConfig,
    PostprocessArgs,
    PredictArgs,
    PredictionsToGeoJsonArgs,
    PreprocessArgs,
    SegmentationTask,
    ServiceAccountConfig,
    VisualizeArgs,
)
from deepcell_imaging.utils.cmdline import get_task_arguments


@patch(
    "deepcell_imaging.gcp_batch_jobs.segment.npz_headers",
    return_value=[[[], (123, 456)]],
)
def test_make_segmentation_tasks(_mock_npz_headers):
    tasks = make_segmentation_tasks(
        image_names=["a-prefix", "b-prefix"],
        npz_root="gs://a-dataset/NPZ_INTERMEDIATE",
        npz_names=["a-prefix", "b-prefix"],
        masks_output_root="gs://a-dataset/SEGMASK",
    )

    assert list(tasks) == [
        SegmentationTask(
            input_channels_path="gs://a-dataset/NPZ_INTERMEDIATE/a-prefix.npz",
            image_name="a-prefix",
            wholecell_tiff_output_uri="gs://a-dataset/SEGMASK/a-prefix_WholeCellMask.tiff",
            nuclear_tiff_output_uri="gs://a-dataset/SEGMASK/a-prefix_NucleusMask.tiff",
            wholecell_geojson_output_uri="gs://a-dataset/SEGMASK/a-prefix_WholeCellShapes.jsonl",
            nuclear_geojson_output_uri="gs://a-dataset/SEGMASK/a-prefix_NucleusShapes.jsonl",
            input_image_rows=123,
            input_image_cols=456,
        ),
        SegmentationTask(
            input_channels_path="gs://a-dataset/NPZ_INTERMEDIATE/b-prefix.npz",
            image_name="b-prefix",
            wholecell_tiff_output_uri="gs://a-dataset/SEGMASK/b-prefix_WholeCellMask.tiff",
            nuclear_tiff_output_uri="gs://a-dataset/SEGMASK/b-prefix_NucleusMask.tiff",
            wholecell_geojson_output_uri="gs://a-dataset/SEGMASK/b-prefix_WholeCellShapes.jsonl",
            nuclear_geojson_output_uri="gs://a-dataset/SEGMASK/b-prefix_NucleusShapes.jsonl",
            input_image_rows=123,
            input_image_cols=456,
        ),
    ]


def test_build_segment_job_tasks():
    args = {
        "region": "a-region",
        "container_image": "an-image",
        "model_path": "a-model",
        "model_hash": "a-hash",
        "tasks": [
            SegmentationTask(
                input_channels_path="/channels/path",
                image_name="an-image",
                wholecell_tiff_output_uri="/tiff/wholecell/path",
                nuclear_tiff_output_uri="/tiff/nuclear/path",
                input_image_rows=123,
                input_image_cols=456,
            )
        ],
        "compartment": "a-compartment",
        "working_directory": "a-directory",
        "bigquery_benchmarking_table": "a-table",
        "visualize": False,
    }
    job = build_segment_job_tasks(**args)

    expected_result = {
        "taskGroups": [
            {
                "taskSpec": {
                    "runnables": [
                        {
                            "displayName": "preprocess",
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/preprocess.py"],
                            },
                            "environment": {
                                "variables": {
                                    "GBATCHKIT_ARGS_PATH": "a-directory/preprocess_tasks.json"
                                },
                            },
                        },
                        {
                            "displayName": "predict",
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/predict.py"],
                            },
                            "environment": {
                                "variables": {
                                    "GBATCHKIT_ARGS_PATH": "a-directory/predict_tasks.json"
                                },
                            },
                        },
                        {
                            "displayName": "postprocess",
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/postprocess.py"],
                            },
                            "environment": {
                                "variables": {
                                    "GBATCHKIT_ARGS_PATH": "a-directory/postprocess_tasks.json"
                                },
                            },
                        },
                        {
                            "displayName": "predictions-to-geojson",
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/predictions-to-geojson.py"],
                            },
                            "environment": {
                                "variables": {
                                    "GBATCHKIT_ARGS_PATH": "a-directory/predictions-to-geojson_tasks.json"
                                },
                            },
                        },
                        {
                            "displayName": "gather-benchmark",
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/gather-benchmark.py"],
                            },
                            "environment": {
                                "variables": {
                                    "GBATCHKIT_ARGS_PATH": "a-directory/gather-benchmark_tasks.json"
                                },
                            },
                        },
                    ],
                    "computeResource": {
                        "memoryMib": ANY,
                    },
                    "maxRetryCount": ANY,
                    "lifecyclePolicies": [
                        {
                            "action": "RETRY_TASK",
                            "actionCondition": {
                                "exitCodes": [50001],
                            },
                        },
                    ],
                    "environment": {
                        "variables": {"TMPDIR": ANY},
                    },
                    "volumes": ANY,
                },
                "taskCount": 1,
                "taskCountPerNode": 1,
                "parallelism": 1,
            }
        ],
        "allocationPolicy": {
            "instances": [
                {
                    "installGpuDrivers": True,
                    "policy": {
                        "machineType": "n1-standard-8",
                        "provisioningModel": "SPOT",
                        "accelerators": [
                            {
                                "type": "nvidia-tesla-t4",
                                "count": 1,
                            },
                        ],
                        "disks": ANY,
                    },
                },
            ],
            "location": {
                "allowedLocations": ["regions/a-region"],
            },
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }

    assert job["job_definition"] == expected_result

    args["visualize"] = True
    job = build_segment_job_tasks(**args)
    assert job["job_definition"]["taskGroups"][-1]["taskSpec"]["runnables"][-1] == {
        "displayName": "visualize",
        "container": {
            "imageUri": "an-image",
            "entrypoint": "python",
            "commands": ["scripts/visualize.py"],
        },
        "environment": {
            "variables": {"GBATCHKIT_ARGS_PATH": "a-directory/visualize_tasks.json"},
        },
    }


def test_segment_job_invariants():
    """The Batch settings that must not change when swapping job helpers."""
    segmentation_tasks = [
        SegmentationTask(
            input_channels_path=f"/channels/path/{i}",
            image_name=f"image-{i}",
            input_image_rows=1000,
            input_image_cols=2000,
        )
        for i in range(3)
    ]
    built = build_segment_job_tasks(
        region="a-region",
        container_image="an-image",
        model_path="a-model",
        model_hash="a-hash",
        tasks=segmentation_tasks,
        compartment="both",
        working_directory="gs://bucket/jobs/a-job",
        visualize=True,
        bigquery_benchmarking_table="a-table",
        networking_interface=NetworkInterfaceConfig(
            network="a-network", subnetwork="a-subnet", no_external_ip_address=True
        ),
        service_account=ServiceAccountConfig(email="sa@example.com", scopes=["s1"]),
    )
    job = built["job_definition"]
    task_files = built["task_files"]

    group = job["taskGroups"][0]
    spec = group["taskSpec"]

    # Task group shape.
    assert group["taskCount"] == 3
    assert group["taskCountPerNode"] == 1
    assert group["parallelism"] == 1

    # Memory and retry behavior.
    assert spec["computeResource"] == {"memoryMib": 26000}
    assert spec["maxRetryCount"] == 3
    assert spec["lifecyclePolicies"] == [
        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}
    ]

    # Workspace disk, volume, and TMPDIR.
    # 1000 * 2000 px * 8 bytes * 4 arrays is well under 1 GiB: the disk is 1 GB.
    assert job["allocationPolicy"]["instances"][0]["policy"]["disks"] == [
        {
            "deviceName": "deepcell-workspace",
            "newDisk": {"type": "pd-balanced", "sizeGb": 1},
        }
    ]
    assert spec["volumes"] == [
        {
            "mountPath": "/mnt/disks/deepcell-workspace",
            "deviceName": "deepcell-workspace",
        }
    ]
    assert spec["environment"] == {
        "variables": {"TMPDIR": "/mnt/disks/deepcell-workspace"}
    }

    # Network and service account.
    assert job["allocationPolicy"]["network"] == {
        "networkInterfaces": [
            {
                "network": "a-network",
                "subnetwork": "a-subnet",
                "no_external_ip_address": True,
            }
        ]
    }
    assert job["allocationPolicy"]["serviceAccount"] == {
        "email": "sa@example.com",
        "scopes": ["s1"],
    }

    # One named tasks file per runnable, each with its own GBATCHKIT_ARGS_PATH.
    expected_phases = [
        "preprocess",
        "predict",
        "postprocess",
        "predictions-to-geojson",
        "gather-benchmark",
        "visualize",
    ]
    runnables = spec["runnables"]
    assert len(runnables) == 6
    assert [r["displayName"] for r in runnables] == expected_phases
    args_paths = [
        r["environment"]["variables"]["GBATCHKIT_ARGS_PATH"] for r in runnables
    ]
    assert args_paths == [
        f"gs://bucket/jobs/a-job/{phase}_tasks.json" for phase in expected_phases
    ]
    assert all(
        "--tasks_spec_uri" not in arg
        for r in runnables
        for arg in r["container"]["commands"]
    )
    assert len(task_files) == 6
    assert [path for path, _ in task_files] == args_paths
    assert all(len(tasks) == 3 for _, tasks in task_files)


def test_segment_job_task_files_round_trip(tmp_path):
    """Assign task files without I/O, write them with write_task_files, and read them back via get_task_arguments."""
    segmentation_tasks = [
        SegmentationTask(
            input_channels_path=f"/channels/path/{i}",
            image_name=f"image-{i}",
            wholecell_tiff_output_uri=f"/out/{i}_wc.tiff",
            nuclear_tiff_output_uri=f"/out/{i}_nuc.tiff",
            wholecell_geojson_output_uri=f"/out/{i}_wc.jsonl",
            nuclear_geojson_output_uri=f"/out/{i}_nuc.jsonl",
            input_image_rows=100 + i,
            input_image_cols=200 + i,
        )
        for i in range(2)
    ]

    built = build_segment_job_tasks(
        region="us-central1",
        container_image="an-image",
        model_path="gs://bucket/model.tar.gz",
        model_hash="abc123",
        tasks=segmentation_tasks,
        compartment="both",
        working_directory=str(tmp_path),
        visualize=True,
        bigquery_benchmarking_table="proj.ds.tbl",
    )
    job = built["job_definition"]

    assert list(tmp_path.iterdir()) == []
    write_task_files(built["task_files"])

    expected_phases = [
        ("preprocess", PreprocessArgs),
        ("predict", PredictArgs),
        ("postprocess", PostprocessArgs),
        ("predictions-to-geojson", PredictionsToGeoJsonArgs),
        ("gather-benchmark", GatherBenchmarkArgs),
        ("visualize", VisualizeArgs),
    ]

    runnables = job["taskGroups"][0]["taskSpec"]["runnables"]
    assert len(runnables) == len(expected_phases)

    for runnable, (phase, args_cls) in zip(runnables, expected_phases):
        assert runnable["displayName"] == phase
        assert runnable["container"]["commands"] == [f"scripts/{phase}.py"]
        args_path = runnable["environment"]["variables"]["GBATCHKIT_ARGS_PATH"]
        assert args_path == f"{tmp_path}/{phase}_tasks.json"

        for task_index in range(2):
            env = {
                "GBATCHKIT_ARGS_PATH": args_path,
                "BATCH_TASK_INDEX": str(task_index),
            }
            with patch.object(sys, "argv", [f"scripts/{phase}.py"]):
                with patch.dict(os.environ, env):
                    parsed_args, env_config = get_task_arguments(phase, args_cls)

            assert env_config is None
            assert isinstance(parsed_args, args_cls)

            if phase == "preprocess":
                assert parsed_args.image_name == f"image-{task_index}"
                assert parsed_args.image_uri == f"/channels/path/{task_index}"
            elif phase == "predict":
                assert parsed_args.model_path == "gs://bucket/model.tar.gz"
                assert parsed_args.model_hash == "abc123"
                assert (
                    parsed_args.image_uri
                    == f"{tmp_path}/task_{task_index}/preprocessed.npz.gz"
                )
            elif phase == "postprocess":
                assert parsed_args.input_rows == 100 + task_index
                assert parsed_args.input_cols == 200 + task_index
                assert (
                    parsed_args.wholecell_tiff_output_uri
                    == f"/out/{task_index}_wc.tiff"
                )
            elif phase == "predictions-to-geojson":
                assert (
                    parsed_args.whole_cell_output_uri == f"/out/{task_index}_wc.jsonl"
                )
            elif phase == "gather-benchmark":
                assert parsed_args.bigquery_benchmarking_table == "proj.ds.tbl"
            elif phase == "visualize":
                assert parsed_args.image_uri == f"/channels/path/{task_index}"


@patch("gbatchkit.jobs.batch_v1.BatchServiceClient")
def test_segment_job_batch_schema_and_submit(mock_client_cls):
    """Validate the generated job against batch_v1.Job and submit_job up to the API call."""
    mock_client = mock_client_cls.return_value
    creds = MagicMock(spec=google.auth.credentials.Credentials)

    job = build_segment_job_tasks(
        region="us-central1",
        container_image="gcr.io/proj/deepcell:latest",
        model_path="gs://bucket/model.tar.gz",
        model_hash="abc123",
        tasks=[
            SegmentationTask(
                input_channels_path="gs://bucket/ch.npz",
                image_name="img1",
                wholecell_tiff_output_uri="gs://bucket/wc.tiff",
                nuclear_tiff_output_uri="gs://bucket/nuc.tiff",
                input_image_rows=512,
                input_image_cols=512,
            )
        ],
        compartment="both",
        working_directory="gs://bucket/jobs/job-1",
        networking_interface=NetworkInterfaceConfig(
            network="default", subnetwork="default", no_external_ip_address=True
        ),
        service_account=ServiceAccountConfig(email="sa@proj.iam.gserviceaccount.com"),
    )["job_definition"]

    parsed_job = batch_v1.Job.from_json(json.dumps(job))
    assert parsed_job.task_groups[0].task_spec.compute_resource.memory_mib == 26000
    assert [r.display_name for r in parsed_job.task_groups[0].task_spec.runnables] == [
        "preprocess",
        "predict",
        "postprocess",
        "predictions-to-geojson",
        "gather-benchmark",
    ]

    submit_job(
        job,
        job_id="deepcell-test-job",
        region="us-central1",
        project="test-project",
        credentials=creds,
    )

    mock_client_cls.assert_called_once_with(credentials=creds)
    mock_client.create_job.assert_called_once()
    request = mock_client.create_job.call_args.kwargs["request"]
    assert request.parent == "projects/test-project/locations/us-central1"
    assert request.job_id == "deepcell-test-job"
    assert request.job == parsed_job
