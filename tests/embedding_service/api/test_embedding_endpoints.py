"""
Tests for Embedding Service API endpoints.
"""
import pytest
from fastapi.testclient import TestClient
import numpy as np


class TestEmbeddingEndpoints:
    """Test suite for embedding generation endpoints."""

    def test_embed_single_text(self, client: TestClient, auth_headers):
        """Test single text embedding."""
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "This is a test sentence for embedding.",
                "model": "intfloat/e5-large-v2",
                "tenant_id": "test-tenant",
                "normalize": True
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "embedding" in data
        assert isinstance(data["embedding"], list)
        assert len(data["embedding"]) == 1024  # e5-large-v2 dimension
        assert data["model"] == "intfloat/e5-large-v2"
        assert "processing_time_ms" in data

    def test_embed_single_empty_text(self, client: TestClient, auth_headers):
        """Test embedding with empty text."""
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "",
                "tenant_id": "test-tenant"
            }
        )
        assert response.status_code == 422
        assert "empty" in response.json()["detail"].lower()

    def test_embed_single_long_text(self, client: TestClient, auth_headers):
        """Test embedding with text exceeding max length."""
        long_text = "a" * 100001  # Exceeds MAX_TEXT_LENGTH
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": long_text,
                "tenant_id": "test-tenant"
            }
        )
        assert response.status_code == 422

    def test_embed_single_with_metadata(self, client: TestClient, auth_headers):
        """Test embedding with metadata."""
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "Test text",
                "tenant_id": "test-tenant",
                "metadata": {"source": "test", "doc_id": "123"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["metadata"]["source"] == "test"

    def test_embed_batch(self, client: TestClient, auth_headers):
        """Test batch text embedding."""
        response = client.post(
            "/api/v1/embed/batch",
            headers=auth_headers,
            json={
                "texts": [
                    "First sentence.",
                    "Second sentence.",
                    "Third sentence."
                ],
                "model": "intfloat/e5-large-v2",
                "tenant_id": "test-tenant",
                "normalize": True
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "embeddings" in data
        assert len(data["embeddings"]) == 3
        assert all(len(emb) == 1024 for emb in data["embeddings"])
        assert data["count"] == 3

    def test_embed_batch_async(self, client: TestClient, auth_headers):
        """Test async batch embedding."""
        response = client.post(
            "/api/v1/embed/batch",
            headers=auth_headers,
            json={
                "texts": ["Text 1", "Text 2"],
                "tenant_id": "test-tenant",
                "async_processing": True
            }
        )
        assert response.status_code == 202
        data = response.json()
        assert "task_id" in data
        assert data["status"] == "processing"

    def test_embed_batch_exceeds_limit(self, client: TestClient, auth_headers):
        """Test batch embedding exceeding max items."""
        texts = [f"Text {i}" for i in range(1001)]  # Exceeds MAX_BATCH_ITEMS
        response = client.post(
            "/api/v1/embed/batch",
            headers=auth_headers,
            json={
                "texts": texts,
                "tenant_id": "test-tenant"
            }
        )
        assert response.status_code == 422

    def test_embed_batch_empty_list(self, client: TestClient, auth_headers):
        """Test batch embedding with empty list."""
        response = client.post(
            "/api/v1/embed/batch",
            headers=auth_headers,
            json={
                "texts": [],
                "tenant_id": "test-tenant"
            }
        )
        assert response.status_code == 422

    def test_list_models(self, client: TestClient, auth_headers):
        """Test listing available models."""
        response = client.get(
            "/api/v1/models",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert "default_model" in data
        assert len(data["models"]) > 0

    def test_get_task_status(self, client: TestClient, auth_headers, test_task_id):
        """Test getting async task status."""
        response = client.get(
            f"/api/v1/tasks/{test_task_id}",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["task_id"] == test_task_id

    def test_get_task_status_not_found(self, client: TestClient, auth_headers):
        """Test getting status for non-existent task."""
        response = client.get(
            "/api/v1/tasks/nonexistent-task",
            headers=auth_headers
        )
        assert response.status_code == 404

    def test_health_check(self, client: TestClient):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert "models_loaded" in data
        assert "gpu_available" in data

    def test_unauthorized_request(self, client: TestClient):
        """Test request without authentication."""
        response = client.post(
            "/api/v1/embed",
            json={"text": "Test", "tenant_id": "test"}
        )
        assert response.status_code == 401

    def test_invalid_model_fallback(self, client: TestClient, auth_headers):
        """Test embedding with invalid model name falls back to default."""
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "Test text",
                "model": "nonexistent-model",
                "tenant_id": "test-tenant"
            }
        )
        # Should fallback to default model
        assert response.status_code == 200
        data = response.json()
        assert "embedding" in data


class TestEmbeddingNormalization:
    """Test suite for embedding normalization."""

    def test_normalized_embeddings(self, client: TestClient, auth_headers):
        """Test that normalized embeddings have unit length."""
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "Test normalization",
                "tenant_id": "test-tenant",
                "normalize": True
            }
        )
        assert response.status_code == 200
        embedding = np.array(response.json()["embedding"])
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 0.01  # Should be close to 1.0

    def test_unnormalized_embeddings(self, client: TestClient, auth_headers):
        """Test unnormalized embeddings."""
        response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "Test no normalization",
                "tenant_id": "test-tenant",
                "normalize": False
            }
        )
        assert response.status_code == 200
        embedding = np.array(response.json()["embedding"])
        norm = np.linalg.norm(embedding)
        # Unnormalized may have different norm
        assert norm > 0


@pytest.mark.integration
class TestEmbeddingIntegration:
    """Integration tests for embedding service."""

    def test_full_embedding_workflow(self, client: TestClient, auth_headers):
        """Test complete embedding workflow."""
        # Check available models
        models_response = client.get("/api/v1/models", headers=auth_headers)
        assert models_response.status_code == 200

        # Generate single embedding
        embed_response = client.post(
            "/api/v1/embed",
            headers=auth_headers,
            json={
                "text": "Integration test text",
                "tenant_id": "test-tenant"
            }
        )
        assert embed_response.status_code == 200

        # Generate batch embeddings
        batch_response = client.post(
            "/api/v1/embed/batch",
            headers=auth_headers,
            json={
                "texts": ["Text 1", "Text 2", "Text 3"],
                "tenant_id": "test-tenant"
            }
        )
        assert batch_response.status_code == 200
        assert len(batch_response.json()["embeddings"]) == 3
