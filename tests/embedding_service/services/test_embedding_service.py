"""
Tests for Embedding Service business logic.
"""
import pytest
from unittest.mock import Mock, patch, AsyncMock


class TestEmbeddingService:
    """Test suite for EmbeddingService class."""

    @pytest.mark.asyncio
    async def test_embed_single_success(self):
        """Test successful single text embedding."""
        from services.embedding_service import EmbeddingService
        from adapters.embedding_adapter import get_embedding_adapter

        service = EmbeddingService()

        with patch.object(get_embedding_adapter(), 'embed_single') as mock_embed:
            mock_embed.return_value = ([0.1] * 1024, {"model": "test-model", "dimension": 1024})

            result = await service.embed_single(
                text="Test text",
                model="intfloat/e5-large-v2",
                tenant_id="test-tenant",
                normalize=True
            )

            assert "embedding" in result
            assert len(result["embedding"]) == 1024
            assert result["dimension"] == 1024
            mock_embed.assert_called_once()

    @pytest.mark.asyncio
    async def test_embed_single_with_metadata(self):
        """Test single embedding with metadata."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'embed_single') as mock_embed:
            mock_embed.return_value = ([0.1] * 1024, {"model": "test"})

            result = await service.embed_single(
                text="Test",
                model="test-model",
                tenant_id="test-tenant",
                metadata={"source": "test"}
            )

            assert result["metadata"]["source"] == "test"

    @pytest.mark.asyncio
    async def test_embed_batch_success(self):
        """Test successful batch embedding."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()
        texts = ["Text 1", "Text 2", "Text 3"]

        with patch.object(service.adapter, 'embed_batch') as mock_embed:
            mock_embed.return_value = (
                [[0.1] * 1024 for _ in texts],
                {"model": "test", "dimension": 1024}
            )

            result = await service.embed_batch(
                texts=texts,
                model="test-model",
                tenant_id="test-tenant"
            )

            assert len(result["embeddings"]) == 3
            assert result["count"] == 3
            mock_embed.assert_called_once()

    @pytest.mark.asyncio
    async def test_embed_batch_async_processing(self):
        """Test async batch embedding."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch('workers.celery_worker.process_batch_embeddings.delay') as mock_task:
            mock_task.return_value = Mock(id="task-123")

            result = await service.embed_batch(
                texts=["Text 1", "Text 2"],
                model="test-model",
                tenant_id="test-tenant",
                async_processing=True
            )

            assert result["task_id"] == "task-123"
            assert result["status"] == "processing"
            mock_task.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_models(self):
        """Test getting available models."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'get_all_models_info') as mock_models:
            mock_models.return_value = [
                {"name": "model1", "dimension": 1024},
                {"name": "model2", "dimension": 384}
            ]

            result = await service.get_models()

            assert len(result["models"]) == 2
            assert "default_model" in result
            mock_models.assert_called_once()

    @pytest.mark.asyncio
    async def test_warmup_models(self):
        """Test model warmup."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'load_model') as mock_load:
            await service.warmup_models(["model1", "model2"])

            assert mock_load.call_count == 2

    @pytest.mark.asyncio
    async def test_get_service_health(self):
        """Test service health check."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'get_all_models_info') as mock_models:
            mock_models.return_value = [{"name": "model1"}]

            health = await service.get_service_health()

            assert "status" in health
            assert "models_loaded" in health
            assert "gpu_available" in health


class TestEmbeddingServiceErrors:
    """Test suite for error handling in EmbeddingService."""

    @pytest.mark.asyncio
    async def test_embed_single_model_failure(self):
        """Test handling of model failure."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'embed_single') as mock_embed:
            mock_embed.side_effect = Exception("Model error")

            with pytest.raises(Exception, match="Model error"):
                await service.embed_single(
                    text="Test",
                    model="test-model",
                    tenant_id="test-tenant"
                )

    @pytest.mark.asyncio
    async def test_embed_batch_partial_failure(self):
        """Test handling of partial batch failure."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'embed_batch') as mock_embed:
            mock_embed.side_effect = Exception("Batch processing error")

            with pytest.raises(Exception):
                await service.embed_batch(
                    texts=["Text 1", "Text 2"],
                    model="test-model",
                    tenant_id="test-tenant"
                )


class TestEmbeddingServiceTenantIsolation:
    """Test suite for multi-tenant isolation."""

    @pytest.mark.asyncio
    async def test_tenant_isolation(self):
        """Test that embeddings are isolated by tenant."""
        from services.embedding_service import EmbeddingService

        service = EmbeddingService()

        with patch.object(service.adapter, 'save_embeddings') as mock_save:
            await service.embed_single(
                text="Test",
                model="test-model",
                tenant_id="tenant-1"
            )

            # Verify tenant_id is passed correctly
            mock_save.assert_called_once()
            call_args = mock_save.call_args
            assert call_args[1]["tenant_id"] == "tenant-1"
