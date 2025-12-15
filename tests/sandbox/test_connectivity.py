"""Tests for client connectivity to sandbox mesh."""

import os
import unittest

from absl.testing import absltest

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "0") == "1"
REQUIRE_RUNNING_SANDBOX = os.environ.get("SANDBOX_RUNNING", "0") == "1"


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class ConnectivityTest(absltest.TestCase):
    def test_connect_to_coordinator(self) -> None:
        from distensor.comm import ClientConfig, ClientManager
        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)

        try:
            mesh_client = manager.mesh
            self.assertIsNotNone(mesh_client)
        finally:
            manager.close()

    def test_query_mesh(self) -> None:
        from distensor.comm import ClientConfig, ClientManager
        from distensor.proto import QueryMeshRequest

        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)

        try:
            request = QueryMeshRequest()
            response = manager.mesh.query_mesh(request)
            self.assertIsNotNone(response)
            self.assertGreaterEqual(response.total_workers, 0)
        finally:
            manager.close()

    def test_check_availability(self) -> None:
        from distensor.comm import ClientConfig, ClientManager
        from distensor.proto import CheckAvailabilityRequest, ParallelConfig

        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)

        try:
            request = CheckAvailabilityRequest(
                parallel_config=ParallelConfig(
                    data_parallel=1,
                    tensor_parallel=1,
                    pipeline_parallel=1,
                )
            )
            response = manager.mesh.check_availability(request)
            self.assertIsNotNone(response)
        finally:
            manager.close()


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class JobServiceConnectivityTest(absltest.TestCase):
    def test_submit_job(self) -> None:
        from distensor.comm import ClientConfig, ClientManager
        from distensor.proto.services_pb2 import SubmitJobRequest

        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)

        try:
            request = SubmitJobRequest()
            response = manager.job.submit_job(request)
            self.assertIsNotNone(response)
            self.assertTrue(response.accepted)
            self.assertIsNotNone(response.job_id)
        finally:
            manager.close()

    def test_list_jobs(self) -> None:
        from distensor.comm import ClientConfig, ClientManager
        from distensor.proto.services_pb2 import ListJobsRequest

        config = ClientConfig(endpoint="localhost:50051", insecure=True)
        manager = ClientManager(config=config)

        try:
            request = ListJobsRequest(max_results=10)
            response = manager.job.list_jobs(request)
            self.assertIsNotNone(response)
        finally:
            manager.close()


if __name__ == "__main__":
    absltest.main()

