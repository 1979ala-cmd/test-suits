"""
Tests for Vector Index Service API endpoints.
"""
import pytest
from fastapi.testclient import TestClient


class TestVectorUpsertEndpoint:
    """Test suite for vector upsert endpoint."""

    def test_upsert_vectors_success(self, client: TestClient, admin_headers):
        """Test successful vector upsert."""
        response = client.post(
            "/index/upsert",
            headers=admin_headers,
            json={
                "collection_name": "test_collection",
                "vectors": [
                    {
                        "id": "vec1",
                        "vector": [0.1, 0.2, 0.3, 0.4],
                        "metadata": {"source": "test"}
                    },
                    {
                        "id": "vec2",
                        "vector": [0.5, 0.6, 0.7, 0.8],
                        "metadata": {"source": "test"}
                    }
                ]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["upserted_count"] == 2
        assert data["collection_name"] == "test_collection"

    def test_upsert_with_text(self, client: TestClient, admin_headers):
        """Test upsert with text (requires embedding)."""
        response = client.post(
            "/index/upsert",
            headers=admin_headers,
            json={
                "collection_name": "test_collection",
                "vectors": [
                    {
                        "id": "vec1",
                        "text": "This is a test document",
                        "metadata": {"source": "test"}
                    }
                ]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["upserted_count"] == 1

    def test_upsert_empty_vectors(self, client: TestClient, admin_headers):
        """Test upsert with empty vectors list."""
        response = client.post(
            "/index/upsert",
            headers=admin_headers,
            json={
                "collection_name": "test_collection",
                "vectors": []
            }
        )
        assert response.status_code == 422

    def test_upsert_invalid_dimension(self, client: TestClient, admin_headers):
        """Test upsert with inconsistent vector dimensions."""
        response = client.post(
            "/index/upsert",
            headers=admin_headers,
            json={
                "collection_name": "test_collection",
                "vectors": [
                    {"id": "vec1", "vector": [0.1, 0.2]},
                    {"id": "vec2", "vector": [0.1, 0.2, 0.3, 0.4]}
                ]
            }
        )
        assert response.status_code == 400

    def test_upsert_unauthorized(self, client: TestClient):
        """Test upsert without authorization."""
        response = client.post(
            "/index/upsert",
            json={
                "collection_name": "test",
                "vectors": [{"id": "1", "vector": [0.1]}]
            }
        )
        assert response.status_code == 401


class TestVectorQueryEndpoint:
    """Test suite for vector query endpoint."""

    def test_query_with_vector(self, client: TestClient, admin_headers, test_collection):
        """Test query with vector."""
        response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": test_collection,
                "query_vector": [0.1, 0.2, 0.3, 0.4],
                "top_k": 5
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "results" in data
        assert len(data["results"]) <= 5

    def test_query_with_text(self, client: TestClient, admin_headers, test_collection):
        """Test query with text."""
        response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": test_collection,
                "query_text": "test query",
                "top_k": 3
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "query_time_ms" in data

    def test_query_with_filters(self, client: TestClient, admin_headers, test_collection):
        """Test query with metadata filters."""
        response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": test_collection,
                "query_vector": [0.1, 0.2, 0.3, 0.4],
                "top_k": 5,
                "filters": {"source": "test"}
            }
        )
        assert response.status_code == 200

    def test_query_with_score_threshold(self, client: TestClient, admin_headers, test_collection):
        """Test query with score threshold."""
        response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": test_collection,
                "query_vector": [0.1, 0.2, 0.3, 0.4],
                "top_k": 10,
                "score_threshold": 0.8
            }
        )
        assert response.status_code == 200
        data = response.json()
        # All results should have score >= 0.8
        for result in data["results"]:
            assert result["score"] >= 0.8

    def test_query_nonexistent_collection(self, client: TestClient, admin_headers):
        """Test query on non-existent collection."""
        response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": "nonexistent",
                "query_vector": [0.1, 0.2]
            }
        )
        assert response.status_code == 404

    def test_query_missing_vector_and_text(self, client: TestClient, admin_headers):
        """Test query without vector or text."""
        response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": "test",
                "top_k": 5
            }
        )
        assert response.status_code == 422


class TestVectorDeleteEndpoint:
    """Test suite for vector delete endpoint."""

    def test_delete_by_ids(self, client: TestClient, admin_headers, test_collection):
        """Test deleting vectors by IDs."""
        response = client.post(
            "/index/delete",
            headers=admin_headers,
            json={
                "collection_name": test_collection,
                "ids": ["vec1", "vec2"]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["deleted_count"] >= 0

    def test_delete_by_filters(self, client: TestClient, admin_headers, test_collection):
        """Test deleting vectors by filters."""
        response = client.post(
            "/index/delete",
            headers=admin_headers,
            json={
                "collection_name": test_collection,
                "filters": {"source": "test"}
            }
        )
        assert response.status_code == 200

    def test_delete_all(self, client: TestClient, admin_headers):
        """Test deleting all vectors in collection."""
        # Create temporary collection
        client.post(
            "/index/upsert",
            headers=admin_headers,
            json={
                "collection_name": "temp_collection",
                "vectors": [{"id": "1", "vector": [0.1, 0.2]}]
            }
        )

        response = client.post(
            "/index/delete",
            headers=admin_headers,
            json={
                "collection_name": "temp_collection",
                "delete_all": True
            }
        )
        assert response.status_code == 200

    def test_delete_no_criteria(self, client: TestClient, admin_headers):
        """Test delete without any criteria."""
        response = client.post(
            "/index/delete",
            headers=admin_headers,
            json={"collection_name": "test"}
        )
        assert response.status_code == 422


class TestIndexStatsEndpoint:
    """Test suite for index stats endpoint."""

    def test_get_stats(self, client: TestClient, admin_headers):
        """Test getting index statistics."""
        response = client.get(
            "/index/stats",
            headers=admin_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "collections" in data
        assert "total_vectors" in data
        assert "total_collections" in data

    def test_get_stats_for_collection(self, client: TestClient, admin_headers, test_collection):
        """Test getting stats for specific collection."""
        response = client.get(
            f"/index/stats?collection_name={test_collection}",
            headers=admin_headers
        )
        assert response.status_code == 200
        data = response.json()
        collections = data["collections"]
        assert len(collections) >= 1
        assert any(c["collection_name"] == test_collection for c in collections)


class TestHealthEndpoints:
    """Test suite for health check endpoints."""

    def test_health_endpoint(self, client: TestClient):
        """Test health check."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] in ["healthy", "degraded"]

    def test_readiness_endpoint(self, client: TestClient):
        """Test readiness check."""
        response = client.get("/ready")
        assert response.status_code == 200
        data = response.json()
        assert "ready" in data


@pytest.mark.integration
class TestVectorIndexIntegration:
    """Integration tests for vector index operations."""

    def test_full_vector_lifecycle(self, client: TestClient, admin_headers):
        """Test complete vector lifecycle: upsert -> query -> delete."""
        collection_name = "integration_test"

        # Upsert vectors
        upsert_response = client.post(
            "/index/upsert",
            headers=admin_headers,
            json={
                "collection_name": collection_name,
                "vectors": [
                    {"id": "vec1", "vector": [0.1, 0.2, 0.3, 0.4], "metadata": {"type": "test"}},
                    {"id": "vec2", "vector": [0.5, 0.6, 0.7, 0.8], "metadata": {"type": "test"}}
                ]
            }
        )
        assert upsert_response.status_code == 200

        # Query vectors
        query_response = client.post(
            "/index/query",
            headers=admin_headers,
            json={
                "collection_name": collection_name,
                "query_vector": [0.1, 0.2, 0.3, 0.4],
                "top_k": 2
            }
        )
        assert query_response.status_code == 200
        assert len(query_response.json()["results"]) > 0

        # Delete vectors
        delete_response = client.post(
            "/index/delete",
            headers=admin_headers,
            json={
                "collection_name": collection_name,
                "delete_all": True
            }
        )
        assert delete_response.status_code == 200
