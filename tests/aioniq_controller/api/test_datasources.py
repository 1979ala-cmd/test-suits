"""
Tests for DataSources API endpoints in AIONIQ Controller.
"""
import pytest
from fastapi.testclient import TestClient
from datetime import datetime


class TestDataSourcesCRUD:
    """Test suite for DataSource CRUD operations."""

    def test_create_rest_datasource(self, client: TestClient, auth_headers):
        """Test creating a REST datasource."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "Test REST API",
                "type": "REST",
                "config": {
                    "base_url": "https://api.example.com",
                    "auth_type": "bearer",
                    "headers": {"Content-Type": "application/json"}
                }
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test REST API"
        assert data["type"] == "REST"
        assert "id" in data
        assert "created_at" in data

    def test_create_database_datasource(self, client: TestClient, auth_headers):
        """Test creating a database datasource."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "PostgreSQL DB",
                "type": "POSTGRESQL",
                "config": {
                    "host": "localhost",
                    "port": 5432,
                    "database": "testdb",
                    "username": "user",
                    "password": "pass"
                }
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["type"] == "POSTGRESQL"
        # Password should not be returned
        assert "password" not in str(data)

    def test_create_s3_datasource(self, client: TestClient, auth_headers):
        """Test creating an S3 datasource."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "S3 Bucket",
                "type": "S3",
                "config": {
                    "bucket_name": "test-bucket",
                    "region": "us-east-1",
                    "access_key_id": "AKIAIOSFODNN7EXAMPLE",
                    "secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
                }
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["type"] == "S3"
        # Secrets should not be returned
        assert "secret_access_key" not in str(data)

    def test_create_datasource_missing_required_fields(self, client: TestClient, auth_headers):
        """Test creating datasource with missing required fields."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "Incomplete DS"
                # Missing type and config
            }
        )
        assert response.status_code == 422

    def test_create_datasource_invalid_type(self, client: TestClient, auth_headers):
        """Test creating datasource with invalid type."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "Invalid DS",
                "type": "INVALID_TYPE",
                "config": {}
            }
        )
        assert response.status_code == 422

    def test_get_datasource_by_id(self, client: TestClient, auth_headers, test_datasource):
        """Test retrieving datasource by ID."""
        response = client.get(
            f"/api/v1/datasources/{test_datasource['id']}",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_datasource["id"]
        assert data["name"] == test_datasource["name"]

    def test_get_datasource_not_found(self, client: TestClient, auth_headers):
        """Test retrieving non-existent datasource."""
        response = client.get(
            "/api/v1/datasources/99999",
            headers=auth_headers
        )
        assert response.status_code == 404

    def test_list_datasources(self, client: TestClient, auth_headers):
        """Test listing all datasources."""
        # Create multiple datasources
        for i in range(3):
            client.post(
                "/api/v1/datasources",
                headers=auth_headers,
                json={
                    "name": f"DS {i}",
                    "type": "REST",
                    "config": {"base_url": f"https://api{i}.example.com"}
                }
            )

        response = client.get(
            "/api/v1/datasources",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 3

    def test_list_datasources_pagination(self, client: TestClient, auth_headers):
        """Test datasource listing with pagination."""
        response = client.get(
            "/api/v1/datasources?skip=0&limit=2",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) <= 2

    def test_update_datasource(self, client: TestClient, auth_headers, test_datasource):
        """Test updating a datasource."""
        response = client.put(
            f"/api/v1/datasources/{test_datasource['id']}",
            headers=auth_headers,
            json={
                "name": "Updated DS Name",
                "config": {
                    "base_url": "https://updated.example.com"
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated DS Name"

    def test_update_datasource_not_found(self, client: TestClient, auth_headers):
        """Test updating non-existent datasource."""
        response = client.put(
            "/api/v1/datasources/99999",
            headers=auth_headers,
            json={"name": "Updated"}
        )
        assert response.status_code == 404

    def test_delete_datasource(self, client: TestClient, auth_headers):
        """Test deleting a datasource."""
        # Create datasource
        create_response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "To Delete",
                "type": "REST",
                "config": {"base_url": "https://api.example.com"}
            }
        )
        datasource_id = create_response.json()["id"]

        # Delete datasource
        response = client.delete(
            f"/api/v1/datasources/{datasource_id}",
            headers=auth_headers
        )
        assert response.status_code == 204

        # Verify deletion
        get_response = client.get(
            f"/api/v1/datasources/{datasource_id}",
            headers=auth_headers
        )
        assert get_response.status_code == 404

    def test_delete_datasource_not_found(self, client: TestClient, auth_headers):
        """Test deleting non-existent datasource."""
        response = client.delete(
            "/api/v1/datasources/99999",
            headers=auth_headers
        )
        assert response.status_code == 404

    def test_datasource_preview(self, client: TestClient, auth_headers, test_datasource):
        """Test datasource preview endpoint."""
        response = client.post(
            f"/api/v1/datasources/{test_datasource['id']}/preview",
            headers=auth_headers,
            json={"limit": 10}
        )
        assert response.status_code == 200
        data = response.json()
        assert "preview_data" in data


class TestDataSourceTypes:
    """Test suite for different datasource types."""

    def test_soap_datasource(self, client: TestClient, auth_headers):
        """Test SOAP datasource creation."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "SOAP Service",
                "type": "SOAP",
                "config": {
                    "wsdl_url": "https://api.example.com/service?wsdl",
                    "service_name": "TestService",
                    "port_name": "TestPort"
                }
            }
        )
        assert response.status_code == 201

    def test_pacs_datasource(self, client: TestClient, auth_headers):
        """Test PACS datasource creation."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "PACS Server",
                "type": "PACS",
                "config": {
                    "ae_title": "TESTSCU",
                    "host": "pacs.example.com",
                    "port": 11112,
                    "called_ae_title": "TESTSC P"
                }
            }
        )
        assert response.status_code == 201

    def test_cctv_datasource(self, client: TestClient, auth_headers):
        """Test CCTV datasource creation."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "CCTV Camera",
                "type": "CCTV",
                "config": {
                    "rtsp_url": "rtsp://camera.example.com:554/stream",
                    "username": "admin",
                    "password": "admin123"
                }
            }
        )
        assert response.status_code == 201

    def test_gmail_datasource(self, client: TestClient, auth_headers):
        """Test Gmail datasource creation."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "Gmail Account",
                "type": "GMAIL",
                "config": {
                    "email": "test@gmail.com",
                    "credentials_path": "/path/to/credentials.json",
                    "token_path": "/path/to/token.json"
                }
            }
        )
        assert response.status_code == 201

    def test_minio_datasource(self, client: TestClient, auth_headers):
        """Test MinIO datasource creation."""
        response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "MinIO Storage",
                "type": "MINIO",
                "config": {
                    "endpoint": "minio.example.com:9000",
                    "access_key": "minioadmin",
                    "secret_key": "minioadmin",
                    "bucket_name": "test-bucket",
                    "secure": True
                }
            }
        )
        assert response.status_code == 201


@pytest.mark.asyncio
class TestDataSourceValidation:
    """Test suite for datasource validation."""

    async def test_validate_rest_config(self):
        """Test REST datasource config validation."""
        from app.models.datasource import DataSourceConfig

        config = {
            "base_url": "https://api.example.com",
            "auth_type": "bearer",
            "token": "test_token"
        }
        # Should not raise exception
        validated = DataSourceConfig(**config)
        assert validated.base_url == "https://api.example.com"

    async def test_validate_database_config(self):
        """Test database datasource config validation."""
        from app.models.datasource import DataSourceConfig

        config = {
            "host": "localhost",
            "port": 5432,
            "database": "testdb",
            "username": "user",
            "password": "pass"
        }
        validated = DataSourceConfig(**config)
        assert validated.host == "localhost"
        assert validated.port == 5432


@pytest.mark.integration
class TestDataSourceIntegration:
    """Integration tests for datasource functionality."""

    def test_datasource_full_lifecycle(self, client: TestClient, auth_headers):
        """Test complete datasource lifecycle: create -> read -> update -> delete."""
        # Create
        create_response = client.post(
            "/api/v1/datasources",
            headers=auth_headers,
            json={
                "name": "Lifecycle Test DS",
                "type": "REST",
                "config": {"base_url": "https://api.example.com"}
            }
        )
        assert create_response.status_code == 201
        ds_id = create_response.json()["id"]

        # Read
        read_response = client.get(
            f"/api/v1/datasources/{ds_id}",
            headers=auth_headers
        )
        assert read_response.status_code == 200

        # Update
        update_response = client.put(
            f"/api/v1/datasources/{ds_id}",
            headers=auth_headers,
            json={"name": "Updated Lifecycle DS"}
        )
        assert update_response.status_code == 200

        # Delete
        delete_response = client.delete(
            f"/api/v1/datasources/{ds_id}",
            headers=auth_headers
        )
        assert delete_response.status_code == 204
