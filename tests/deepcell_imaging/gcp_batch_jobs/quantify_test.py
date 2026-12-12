import json
from unittest.mock import ANY, MagicMock, patch

import google.auth.credentials
from gbatchkit.jobs import submit_job
from google.cloud import batch_v1

from deepcell_imaging.gcp_batch_jobs.quantify import make_quantify_job, DEFAULT_TMP_DIR
from deepcell_imaging.gcp_batch_jobs.types import EnqueueQuantifyArgs


@patch("smart_open.open")
def test_make_quantify_job(_patched_open):
    job = make_quantify_job(
        region="a-region",
        container_image="an-image",
        args=EnqueueQuantifyArgs(
            images_path="/images/path",
            segmasks_path="/segmasks/path",
            project_path="/project/path",
            reports_path="/reports/path",
            image_filter="a-filter",
            compute_config="my-machine",
        ),
    )

    assert job == {
        "taskGroups": [
            {
                "taskSpec": {
                    "runnables": [
                        {
                            "container": {
                                "imageUri": "an-image",
                                "entrypoint": "java",
                                "commands": [
                                    f"-Djava.io.tmpdir={DEFAULT_TMP_DIR}",
                                    "-jar",
                                    "/app/qupath-measurement-1.0-SNAPSHOT-all.jar",
                                    "--mode=explicit",
                                    "--images-path=/images/path",
                                    "--segmasks-path=/segmasks/path",
                                    "--project-path=/project/path",
                                    "--reports-path=/reports/path",
                                    "--image-filter=a-filter",
                                ],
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
                        "variables": {"TMPDIR": DEFAULT_TMP_DIR},
                    },
                    "volumes": [
                        {
                            "deviceName": "qupath-workspace",
                            "mountPath": DEFAULT_TMP_DIR,
                        }
                    ],
                },
                "taskCount": 1,
                "taskCountPerNode": 1,
                "parallelism": 1,
            }
        ],
        "allocationPolicy": {
            "instances": [
                {
                    "policy": {
                        "machineType": "my-machine",
                        "provisioningModel": "SPOT",
                        "disks": [
                            {
                                "deviceName": "qupath-workspace",
                                "newDisk": ANY,
                            }
                        ],
                    },
                },
            ],
            "location": {
                "allowedLocations": ["regions/a-region"],
            },
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


@patch("gbatchkit.jobs.batch_v1.BatchServiceClient")
def test_quantify_job_batch_schema_and_submit(mock_client_cls):
    """Validate the generated quantify job against batch_v1.Job and submit_job up to the API call."""
    mock_client = mock_client_cls.return_value
    creds = MagicMock(spec=google.auth.credentials.Credentials)

    job = make_quantify_job(
        region="us-central1",
        container_image="gcr.io/proj/qupath:latest",
        args=EnqueueQuantifyArgs(
            images_path="gs://bucket/images",
            segmasks_path="gs://bucket/segmasks",
            project_path="gs://bucket/project",
            reports_path="gs://bucket/reports",
            image_filter="a-filter",
            compute_config="n1-standard-8",
        ),
    )

    parsed_job = batch_v1.Job.from_json(json.dumps(job))
    assert parsed_job.task_groups[0].task_spec.compute_resource.memory_mib == 26000

    submit_job(
        job,
        job_id="qupath-test-job",
        region="us-central1",
        project="test-project",
        credentials=creds,
    )

    mock_client_cls.assert_called_once_with(credentials=creds)
    mock_client.create_job.assert_called_once()
    request = mock_client.create_job.call_args.kwargs["request"]
    assert request.parent == "projects/test-project/locations/us-central1"
    assert request.job_id == "qupath-test-job"
    assert request.job == parsed_job
