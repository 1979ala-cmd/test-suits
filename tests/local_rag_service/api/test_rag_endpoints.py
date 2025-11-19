"""
Tests for Local RAG Service API endpoints.
"""
import pytest
from fastapi.testclient import TestClient


class TestIngestEndpoint:
    """Test suite for document ingestion endpoint."""

    def test_ingest_documents_success(self, client: TestClient, auth_headers):
        """Test successful document ingestion."""
        response = client.post(
            "/api/v1/ingest",
            headers=auth_headers,
            json={
                "collection_name": "test_docs",
                "documents": [
                    {
                        "id": "doc1",
                        "content": "This is a test document about AI.",
                        "metadata": {"source": "test", "type": "article"}
                    },
                    {
                        "id": "doc2",
                        "content": "Machine learning is a subset of AI.",
                        "metadata": {"source": "test", "type": "article"}
                    }
                ]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["ingested_count"] == 2
        assert data["collection_name"] == "test_docs"

    def test_ingest_with_chunking(self, client: TestClient, auth_headers):
        """Test ingestion with text chunking."""
        long_text = " ".join(["This is sentence " + str(i) + "." for i in range(100)])
        response = client.post(
            "/api/v1/ingest",
            headers=auth_headers,
            json={
                "collection_name": "chunked_docs",
                "documents": [
                    {"id": "long_doc", "content": long_text}
                ],
                "chunk_size": 100,
                "chunk_overlap": 20
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ingested_count"] > 1  # Should be chunked

    def test_ingest_empty_documents(self, client: TestClient, auth_headers):
        """Test ingestion with empty documents list."""
        response = client.post(
            "/api/v1/ingest",
            headers=auth_headers,
            json={
                "collection_name": "test",
                "documents": []
            }
        )
        assert response.status_code == 422

    def test_ingest_missing_content(self, client: TestClient, auth_headers):
        """Test ingestion with missing content."""
        response = client.post(
            "/api/v1/ingest",
            headers=auth_headers,
            json={
                "collection_name": "test",
                "documents": [{"id": "doc1"}]
            }
        )
        assert response.status_code == 422


class TestQueryEndpoint:
    """Test suite for RAG query endpoint."""

    def test_query_success(self, client: TestClient, auth_headers, test_collection):
        """Test successful RAG query."""
        response = client.post(
            "/api/v1/query",
            headers=auth_headers,
            json={
                "collection_name": test_collection,
                "query": "What is artificial intelligence?",
                "top_k": 5
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "retrieved_chunks" in data
        assert len(data["retrieved_chunks"]) <= 5

    def test_query_with_reranking(self, client: TestClient, auth_headers, test_collection):
        """Test query with reranking."""
        response = client.post(
            "/api/v1/query",
            headers=auth_headers,
            json={
                "collection_name": test_collection,
                "query": "Explain machine learning",
                "top_k": 10,
                "use_reranker": True
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        # Reranked results should have scores
        for chunk in data["retrieved_chunks"]:
            assert "score" in chunk

    def test_query_with_filters(self, client: TestClient, auth_headers, test_collection):
        """Test query with metadata filters."""
        response = client.post(
            "/api/v1/query",
            headers=auth_headers,
            json={
                "collection_name": test_collection,
                "query": "AI concepts",
                "filters": {"source": "test"},
                "top_k": 5
            }
        )
        assert response.status_code == 200

    def test_query_nonexistent_collection(self, client: TestClient, auth_headers):
        """Test query on non-existent collection."""
        response = client.post(
            "/api/v1/query",
            headers=auth_headers,
            json={
                "collection_name": "nonexistent",
                "query": "test"
            }
        )
        assert response.status_code == 404

    def test_query_empty_query(self, client: TestClient, auth_headers, test_collection):
        """Test query with empty query string."""
        response = client.post(
            "/api/v1/query",
            headers=auth_headers,
            json={
                "collection_name": test_collection,
                "query": ""
            }
        )
        assert response.status_code == 422


class TestDeleteEndpoint:
    """Test suite for document deletion endpoint."""

    def test_delete_documents(self, client: TestClient, auth_headers, test_collection):
        """Test deleting documents."""
        response = client.post(
            "/api/v1/delete",
            headers=auth_headers,
            json={
                "collection_name": test_collection,
                "document_ids": ["doc1", "doc2"]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["deleted_count"] >= 0

    def test_delete_by_filters(self, client: TestClient, auth_headers, test_collection):
        """Test deleting documents by filters."""
        response = client.post(
            "/api/v1/delete",
            headers=auth_headers,
            json={
                "collection_name": test_collection,
                "filters": {"source": "test"}
            }
        )
        assert response.status_code == 200

    def test_delete_collection(self, client: TestClient, auth_headers):
        """Test deleting entire collection."""
        response = client.post(
            "/api/v1/delete",
            headers=auth_headers,
            json={
                "collection_name": "temp_collection",
                "delete_all": True
            }
        )
        assert response.status_code == 200


class TestStatsEndpoint:
    """Test suite for statistics endpoint."""

    def test_get_stats(self, client: TestClient, auth_headers):
        """Test getting RAG statistics."""
        response = client.get(
            "/api/v1/stats",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "collections" in data
        assert "total_documents" in data

    def test_get_collection_stats(self, client: TestClient, auth_headers, test_collection):
        """Test getting stats for specific collection."""
        response = client.get(
            f"/api/v1/stats?collection_name={test_collection}",
            headers=auth_headers
        )
        assert response.status_code == 200


@pytest.mark.integration
class TestRAGIntegration:
    """Integration tests for RAG service."""

    def test_full_rag_workflow(self, client: TestClient, auth_headers):
        """Test complete RAG workflow: ingest -> query -> delete."""
        collection = "integration_test"

        # Ingest documents
        ingest_response = client.post(
            "/api/v1/ingest",
            headers=auth_headers,
            json={
                "collection_name": collection,
                "documents": [
                    {
                        "id": "doc1",
                        "content": "Python is a high-level programming language.",
                        "metadata": {"topic": "programming"}
                    },
                    {
                        "id": "doc2",
                        "content": "Machine learning uses algorithms to learn from data.",
                        "metadata": {"topic": "ml"}
                    }
                ]
            }
        )
        assert ingest_response.status_code == 200

        # Query documents
        query_response = client.post(
            "/api/v1/query",
            headers=auth_headers,
            json={
                "collection_name": collection,
                "query": "Tell me about programming languages",
                "top_k": 2
            }
        )
        assert query_response.status_code == 200
        assert len(query_response.json()["retrieved_chunks"]) > 0

        # Delete documents
        delete_response = client.post(
            "/api/v1/delete",
            headers=auth_headers,
            json={
                "collection_name": collection,
                "delete_all": True
            }
        )
        assert delete_response.status_code == 200
