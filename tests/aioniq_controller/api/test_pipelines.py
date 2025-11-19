"""
Tests for Pipelines API endpoints in AIONIQ Controller.
"""
import pytest
from fastapi.testclient import TestClient


class TestPipelinesCRUD:
    """Test suite for Pipeline CRUD operations."""

    def test_create_pipeline(self, client: TestClient, auth_headers, test_datasource):
        """Test creating a pipeline."""
        response = client.post(
            "/api/v1/pipelines",
            headers=auth_headers,
            json={
                "name": "Test Pipeline",
                "description": "A test data pipeline",
                "steps": [
                    {
                        "name": "Fetch Data",
                        "type": "REST",
                        "config": {"method": "GET", "endpoint": "/data"},
                        "datasource_id": test_datasource["id"],
                        "order": 1
                    },
                    {
                        "name": "Transform",
                        "type": "TRANSFORM",
                        "config": {"operation": "map", "fields": ["id", "name"]},
                        "order": 2,
                        "depends_on": ["Fetch Data"]
                    },
                    {
                        "name": "Store",
                        "type": "PERSIST",
                        "config": {"destination": "database"},
                        "order": 3,
                        "depends_on": ["Transform"]
                    }
                ]
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test Pipeline"
        assert len(data["steps"]) == 3
        assert "id" in data

    def test_create_pipeline_invalid_steps(self, client: TestClient, auth_headers):
        """Test creating pipeline with invalid steps."""
        response = client.post(
            "/api/v1/pipelines",
            headers=auth_headers,
            json={
                "name": "Invalid Pipeline",
                "steps": []  # Empty steps should fail
            }
        )
        assert response.status_code == 422

    def test_create_pipeline_circular_dependency(self, client: TestClient, auth_headers, test_datasource):
        """Test creating pipeline with circular dependency."""
        response = client.post(
            "/api/v1/pipelines",
            headers=auth_headers,
            json={
                "name": "Circular Pipeline",
                "steps": [
                    {
                        "name": "Step1",
                        "type": "TRANSFORM",
                        "config": {},
                        "order": 1,
                        "depends_on": ["Step2"]
                    },
                    {
                        "name": "Step2",
                        "type": "TRANSFORM",
                        "config": {},
                        "order": 2,
                        "depends_on": ["Step1"]
                    }
                ]
            }
        )
        assert response.status_code == 400
        assert "circular" in response.json()["detail"].lower()

    def test_get_pipeline_by_id(self, client: TestClient, auth_headers, test_pipeline):
        """Test retrieving pipeline by ID."""
        response = client.get(
            f"/api/v1/pipelines/{test_pipeline['id']}",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_pipeline["id"]
        assert "steps" in data

    def test_list_pipelines(self, client: TestClient, auth_headers):
        """Test listing all pipelines."""
        response = client.get(
            "/api/v1/pipelines",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_update_pipeline(self, client: TestClient, auth_headers, test_pipeline):
        """Test updating a pipeline."""
        response = client.put(
            f"/api/v1/pipelines/{test_pipeline['id']}",
            headers=auth_headers,
            json={
                "name": "Updated Pipeline Name",
                "description": "Updated description"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Pipeline Name"

    def test_delete_pipeline(self, client: TestClient, auth_headers, test_pipeline):
        """Test deleting a pipeline."""
        response = client.delete(
            f"/api/v1/pipelines/{test_pipeline['id']}",
            headers=auth_headers
        )
        assert response.status_code == 204


class TestPipelineExecution:
    """Test suite for pipeline execution."""

    def test_execute_pipeline(self, client: TestClient, auth_headers, test_pipeline):
        """Test pipeline execution."""
        response = client.post(
            f"/api/v1/pipelines/{test_pipeline['id']}/execute",
            headers=auth_headers,
            json={"input_data": {"test": "data"}}
        )
        assert response.status_code == 202
        data = response.json()
        assert "run_id" in data
        assert "task_id" in data
        assert data["status"] == "PENDING"

    def test_execute_nonexistent_pipeline(self, client: TestClient, auth_headers):
        """Test executing non-existent pipeline."""
        response = client.post(
            "/api/v1/pipelines/99999/execute",
            headers=auth_headers,
            json={}
        )
        assert response.status_code == 404

    def test_get_pipeline_run_status(self, client: TestClient, auth_headers, test_pipeline_run):
        """Test getting pipeline run status."""
        response = client.get(
            f"/api/v1/pipelines/runs/{test_pipeline_run['run_id']}",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "started_at" in data

    def test_list_pipeline_runs(self, client: TestClient, auth_headers, test_pipeline):
        """Test listing pipeline runs."""
        response = client.get(
            f"/api/v1/pipelines/{test_pipeline['id']}/runs",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_cancel_pipeline_run(self, client: TestClient, auth_headers, test_pipeline_run):
        """Test canceling a pipeline run."""
        response = client.post(
            f"/api/v1/pipelines/runs/{test_pipeline_run['run_id']}/cancel",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["CANCELLED", "CANCELLING"]


@pytest.mark.asyncio
class TestPipelineValidation:
    """Test suite for pipeline validation."""

    async def test_validate_dag(self):
        """Test DAG validation."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "depends_on": []},
            {"name": "step2", "depends_on": ["step1"]},
            {"name": "step3", "depends_on": ["step1", "step2"]}
        ]

        runtime = DAGRuntime(steps)
        assert runtime.validate_dag()

    async def test_detect_circular_dependency(self):
        """Test circular dependency detection."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step1", "depends_on": ["step3"]},
            {"name": "step2", "depends_on": ["step1"]},
            {"name": "step3", "depends_on": ["step2"]}
        ]

        runtime = DAGRuntime(steps)
        with pytest.raises(ValueError):
            runtime.validate_dag()

    async def test_topological_sort(self):
        """Test topological sort for execution order."""
        from app.services.dag_runtime import DAGRuntime

        steps = [
            {"name": "step3", "depends_on": ["step1"]},
            {"name": "step1", "depends_on": []},
            {"name": "step2", "depends_on": ["step1"]}
        ]

        runtime = DAGRuntime(steps)
        execution_order = runtime.get_execution_order()

        # step1 should come before step2 and step3
        step1_idx = execution_order.index("step1")
        step2_idx = execution_order.index("step2")
        step3_idx = execution_order.index("step3")

        assert step1_idx < step2_idx
        assert step1_idx < step3_idx


@pytest.mark.integration
class TestPipelineIntegration:
    """Integration tests for pipeline execution."""

    def test_full_pipeline_execution(self, client: TestClient, auth_headers, test_datasource):
        """Test complete pipeline execution flow."""
        # Create pipeline
        create_response = client.post(
            "/api/v1/pipelines",
            headers=auth_headers,
            json={
                "name": "Integration Test Pipeline",
                "steps": [
                    {
                        "name": "Fetch",
                        "type": "REST",
                        "config": {"method": "GET", "endpoint": "/test"},
                        "datasource_id": test_datasource["id"],
                        "order": 1
                    },
                    {
                        "name": "Process",
                        "type": "TRANSFORM",
                        "config": {"operation": "map"},
                        "order": 2,
                        "depends_on": ["Fetch"]
                    }
                ]
            }
        )
        pipeline_id = create_response.json()["id"]

        # Execute pipeline
        exec_response = client.post(
            f"/api/v1/pipelines/{pipeline_id}/execute",
            headers=auth_headers,
            json={}
        )
        assert exec_response.status_code == 202
        run_id = exec_response.json()["run_id"]

        # Check status
        status_response = client.get(
            f"/api/v1/pipelines/runs/{run_id}",
            headers=auth_headers
        )
        assert status_response.status_code == 200
