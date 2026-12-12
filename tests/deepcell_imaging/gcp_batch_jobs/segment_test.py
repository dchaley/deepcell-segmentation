from unittest.mock import ANY, patch

from deepcell_imaging.gcp_batch_jobs.segment import (
    build_segment_job_tasks,
    make_segmentation_tasks,
)
from deepcell_imaging.gcp_batch_jobs.types import (
    NetworkInterfaceConfig,
    SegmentationTask,
    ServiceAccountConfig,
)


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


@patch("gbatchkit.jobs.write_tasks")
def test_build_segment_job_tasks(_mock_write_tasks):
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
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/preprocess.py"],
                            },
                            "environment": {
                                "variables": {"GBATCHKIT_ARGS_PATH": ANY},
                            },
                        },
                        {
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/predict.py"],
                            },
                            "environment": {
                                "variables": {"GBATCHKIT_ARGS_PATH": ANY},
                            },
                        },
                        {
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/postprocess.py"],
                            },
                            "environment": {
                                "variables": {"GBATCHKIT_ARGS_PATH": ANY},
                            },
                        },
                        {
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/predictions-to-geojson.py"],
                            },
                            "environment": {
                                "variables": {"GBATCHKIT_ARGS_PATH": ANY},
                            },
                        },
                        {
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "python",
                                "commands": ["scripts/gather-benchmark.py"],
                            },
                            "environment": {
                                "variables": {"GBATCHKIT_ARGS_PATH": ANY},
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
    assert job["job_definition"]["taskGroups"][-1]["taskSpec"]["runnables"][-1][
        "container"
    ] == {
        "imageUri": "an-image",
        "entrypoint": "python",
        "commands": ["scripts/visualize.py"],
    }


@patch("gbatchkit.jobs.write_tasks")
def test_segment_job_invariants(mock_write_tasks):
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
    job = build_segment_job_tasks(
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
    )["job_definition"]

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

    # One tasks file per runnable, each with its own GBATCHKIT_ARGS_PATH.
    runnables = spec["runnables"]
    assert len(runnables) == 6
    args_paths = [
        r["environment"]["variables"]["GBATCHKIT_ARGS_PATH"] for r in runnables
    ]
    assert len(set(args_paths)) == 6
    assert all(
        "--tasks_spec_uri" not in arg
        for r in runnables
        for arg in r["container"]["commands"]
    )
    assert mock_write_tasks.call_count == 6
    assert [c.args[1] for c in mock_write_tasks.call_args_list] == args_paths
    assert all(len(c.args[0]) == 3 for c in mock_write_tasks.call_args_list)
