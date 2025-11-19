"""
Shared metrics utilities for AIONIQ microservices.

This module provides a unified approach to Prometheus metrics across all services.
All metrics follow the naming convention: aioniq_{service}_{metric_name}

Services:
- controller: Main orchestration service
- embedding: Text embedding generation
- vector: Vector index and search
- llm: Local LLM inference
- rag: Retrieval Augmented Generation
- kag: Knowledge Agent Graph orchestrator
- ocr: OCR and document parsing
- audit: Audit and security logging
"""
from prometheus_client import Counter, Histogram, Gauge, Summary, Info
from functools import wraps
import time
from typing import Callable, Dict, List, Optional
from contextlib import contextmanager


class MetricsRegistry:
    """Centralized metrics registry for AIONIQ services."""

    def __init__(self, service_name: str):
        """
        Initialize metrics registry for a service.

        Args:
            service_name: One of controller, embedding, vector, llm, rag, kag, ocr, audit
        """
        self.service_name = service_name
        self.prefix = f"aioniq_{service_name}"

        # Common metrics for all services
        self._create_common_metrics()

    def _create_common_metrics(self):
        """Create common metrics used by all services."""

        # HTTP Request metrics
        self.http_requests_total = Counter(
            f'{self.prefix}_http_requests_total',
            'Total HTTP requests',
            ['method', 'endpoint', 'status']
        )

        self.http_request_duration_seconds = Histogram(
            f'{self.prefix}_http_request_duration_seconds',
            'HTTP request duration in seconds',
            ['method', 'endpoint'],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
        )

        self.http_request_size_bytes = Summary(
            f'{self.prefix}_http_request_size_bytes',
            'HTTP request size in bytes',
            ['method', 'endpoint']
        )

        self.http_response_size_bytes = Summary(
            f'{self.prefix}_http_response_size_bytes',
            'HTTP response size in bytes',
            ['method', 'endpoint']
        )

        # Service health metrics
        self.service_info = Info(
            f'{self.prefix}_service',
            'Service information'
        )

        self.service_up = Gauge(
            f'{self.prefix}_service_up',
            'Service health status (1=up, 0=down)'
        )

        # Error metrics
        self.errors_total = Counter(
            f'{self.prefix}_errors_total',
            'Total errors',
            ['error_type', 'operation']
        )

        # Database metrics
        self.db_connections_active = Gauge(
            f'{self.prefix}_db_connections_active',
            'Active database connections'
        )

        self.db_query_duration_seconds = Histogram(
            f'{self.prefix}_db_query_duration_seconds',
            'Database query duration',
            ['query_type'],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
        )

        # Celery metrics
        self.celery_tasks_total = Counter(
            f'{self.prefix}_celery_tasks_total',
            'Total Celery tasks',
            ['task_name', 'status']
        )

        self.celery_task_duration_seconds = Histogram(
            f'{self.prefix}_celery_task_duration_seconds',
            'Celery task duration',
            ['task_name'],
            buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0]
        )

        # Cache metrics
        self.cache_hits_total = Counter(
            f'{self.prefix}_cache_hits_total',
            'Total cache hits',
            ['cache_type']
        )

        self.cache_misses_total = Counter(
            f'{self.prefix}_cache_misses_total',
            'Total cache misses',
            ['cache_type']
        )

        # Tenant metrics
        self.tenant_requests_total = Counter(
            f'{self.prefix}_tenant_requests_total',
            'Total requests per tenant',
            ['tenant_id']
        )

    def track_request(self, method: str, endpoint: str, status: int, duration: float):
        """Track HTTP request metrics."""
        self.http_requests_total.labels(method=method, endpoint=endpoint, status=status).inc()
        self.http_request_duration_seconds.labels(method=method, endpoint=endpoint).observe(duration)

    def track_error(self, error_type: str, operation: str):
        """Track error occurrence."""
        self.errors_total.labels(error_type=error_type, operation=operation).inc()

    def track_celery_task(self, task_name: str, status: str, duration: float):
        """Track Celery task execution."""
        self.celery_tasks_total.labels(task_name=task_name, status=status).inc()
        self.celery_task_duration_seconds.labels(task_name=task_name).observe(duration)

    @contextmanager
    def measure_time(self, metric: Histogram, **labels):
        """Context manager to measure execution time."""
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            metric.labels(**labels).observe(duration)


# Decorator for timing functions
def track_time(metric: Histogram, **labels):
    """Decorator to track function execution time."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                metric.labels(**labels).observe(duration)

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                metric.labels(**labels).observe(duration)

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


# LLM-specific metrics
class LLMMetrics(MetricsRegistry):
    """Metrics specific to LLM services."""

    def __init__(self, service_name: str = "llm"):
        super().__init__(service_name)
        self._create_llm_metrics()

    def _create_llm_metrics(self):
        """Create LLM-specific metrics."""

        self.llm_requests_total = Counter(
            f'{self.prefix}_requests_total',
            'Total LLM requests',
            ['model', 'operation', 'tenant_id']
        )

        self.llm_tokens_generated_total = Counter(
            f'{self.prefix}_tokens_generated_total',
            'Total tokens generated',
            ['model', 'tenant_id']
        )

        self.llm_tokens_per_second = Gauge(
            f'{self.prefix}_tokens_per_second',
            'Tokens generated per second',
            ['model']
        )

        self.llm_inference_duration_seconds = Histogram(
            f'{self.prefix}_inference_duration_seconds',
            'LLM inference duration',
            ['model', 'operation'],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0]
        )

        self.llm_prompt_length_tokens = Histogram(
            f'{self.prefix}_prompt_length_tokens',
            'Prompt length in tokens',
            ['model'],
            buckets=[10, 50, 100, 250, 500, 1000, 2000, 4000, 8000]
        )

        self.llm_generation_length_tokens = Histogram(
            f'{self.prefix}_generation_length_tokens',
            'Generation length in tokens',
            ['model'],
            buckets=[10, 50, 100, 250, 500, 1000, 2000]
        )

        self.llm_model_loaded = Gauge(
            f'{self.prefix}_model_loaded',
            'Model loaded status (1=loaded, 0=not loaded)',
            ['model']
        )

        self.llm_gpu_memory_used_bytes = Gauge(
            f'{self.prefix}_gpu_memory_used_bytes',
            'GPU memory used in bytes',
            ['gpu_id']
        )

        self.llm_concurrent_requests = Gauge(
            f'{self.prefix}_concurrent_requests',
            'Current concurrent requests',
            ['model']
        )


# RAG-specific metrics
class RAGMetrics(MetricsRegistry):
    """Metrics specific to RAG services."""

    def __init__(self, service_name: str = "rag"):
        super().__init__(service_name)
        self._create_rag_metrics()

    def _create_rag_metrics(self):
        """Create RAG-specific metrics."""

        self.rag_queries_total = Counter(
            f'{self.prefix}_queries_total',
            'Total RAG queries',
            ['collection', 'tenant_id']
        )

        self.rag_documents_ingested_total = Counter(
            f'{self.prefix}_documents_ingested_total',
            'Total documents ingested',
            ['collection', 'tenant_id']
        )

        self.rag_chunks_created_total = Counter(
            f'{self.prefix}_chunks_created_total',
            'Total chunks created',
            ['collection', 'tenant_id']
        )

        self.rag_retrieval_duration_seconds = Histogram(
            f'{self.prefix}_retrieval_duration_seconds',
            'Document retrieval duration',
            ['collection'],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
        )

        self.rag_generation_duration_seconds = Histogram(
            f'{self.prefix}_generation_duration_seconds',
            'Answer generation duration',
            ['collection'],
            buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
        )

        self.rag_retrieved_chunks_count = Histogram(
            f'{self.prefix}_retrieved_chunks_count',
            'Number of chunks retrieved',
            ['collection'],
            buckets=[1, 3, 5, 10, 20, 50]
        )

        self.rag_relevance_score = Histogram(
            f'{self.prefix}_relevance_score',
            'Relevance score of retrieved chunks',
            ['collection'],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
        )

        self.rag_reranking_duration_seconds = Histogram(
            f'{self.prefix}_reranking_duration_seconds',
            'Reranking duration',
            ['collection'],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
        )

        self.rag_total_pipeline_duration_seconds = Histogram(
            f'{self.prefix}_total_pipeline_duration_seconds',
            'Total RAG pipeline duration',
            ['collection'],
            buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0]
        )


# Agent workflow metrics
class AgentMetrics(MetricsRegistry):
    """Metrics specific to agent workflow services."""

    def __init__(self, service_name: str = "kag"):
        super().__init__(service_name)
        self._create_agent_metrics()

    def _create_agent_metrics(self):
        """Create agent workflow-specific metrics."""

        self.workflow_executions_total = Counter(
            f'{self.prefix}_workflow_executions_total',
            'Total workflow executions',
            ['workflow_name', 'status', 'tenant_id']
        )

        self.workflow_duration_seconds = Histogram(
            f'{self.prefix}_workflow_duration_seconds',
            'Workflow execution duration',
            ['workflow_name'],
            buckets=[1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600]
        )

        self.workflow_nodes_executed_total = Counter(
            f'{self.prefix}_workflow_nodes_executed_total',
            'Total workflow nodes executed',
            ['workflow_name', 'node_type', 'status']
        )

        self.workflow_node_duration_seconds = Histogram(
            f'{self.prefix}_workflow_node_duration_seconds',
            'Workflow node execution duration',
            ['workflow_name', 'node_type'],
            buckets=[0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0]
        )

        self.workflow_parallel_executions = Gauge(
            f'{self.prefix}_workflow_parallel_executions',
            'Current parallel workflow executions',
            ['workflow_name']
        )

        self.workflow_queue_size = Gauge(
            f'{self.prefix}_workflow_queue_size',
            'Workflow execution queue size'
        )

        self.workflow_retries_total = Counter(
            f'{self.prefix}_workflow_retries_total',
            'Total workflow node retries',
            ['workflow_name', 'node_type']
        )

        self.agent_calls_total = Counter(
            f'{self.prefix}_agent_calls_total',
            'Total agent calls',
            ['agent_type', 'status']
        )

        self.agent_duration_seconds = Histogram(
            f'{self.prefix}_agent_duration_seconds',
            'Agent execution duration',
            ['agent_type'],
            buckets=[0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0]
        )


# Embedding-specific metrics
class EmbeddingMetrics(MetricsRegistry):
    """Metrics specific to embedding services."""

    def __init__(self, service_name: str = "embedding"):
        super().__init__(service_name)
        self._create_embedding_metrics()

    def _create_embedding_metrics(self):
        """Create embedding-specific metrics."""

        self.embeddings_generated_total = Counter(
            f'{self.prefix}_generated_total',
            'Total embeddings generated',
            ['model', 'tenant_id']
        )

        self.embedding_duration_seconds = Histogram(
            f'{self.prefix}_duration_seconds',
            'Embedding generation duration',
            ['model', 'batch_size'],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
        )

        self.embedding_batch_size = Histogram(
            f'{self.prefix}_batch_size',
            'Embedding batch size',
            ['model'],
            buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000]
        )

        self.embedding_text_length = Histogram(
            f'{self.prefix}_text_length',
            'Input text length in characters',
            ['model'],
            buckets=[10, 50, 100, 250, 500, 1000, 2000, 5000, 10000]
        )

        self.embedding_model_loaded = Gauge(
            f'{self.prefix}_model_loaded',
            'Model loaded status',
            ['model']
        )


# Vector index metrics
class VectorMetrics(MetricsRegistry):
    """Metrics specific to vector index services."""

    def __init__(self, service_name: str = "vector"):
        super().__init__(service_name)
        self._create_vector_metrics()

    def _create_vector_metrics(self):
        """Create vector index-specific metrics."""

        self.vector_operations_total = Counter(
            f'{self.prefix}_operations_total',
            'Total vector operations',
            ['operation', 'collection', 'status']
        )

        self.vector_upsert_duration_seconds = Histogram(
            f'{self.prefix}_upsert_duration_seconds',
            'Vector upsert duration',
            ['collection'],
            buckets=[0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
        )

        self.vector_query_duration_seconds = Histogram(
            f'{self.prefix}_query_duration_seconds',
            'Vector query duration',
            ['collection'],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
        )

        self.vector_count = Gauge(
            f'{self.prefix}_count',
            'Total vectors in collection',
            ['collection', 'tenant_id']
        )

        self.vector_dimension = Gauge(
            f'{self.prefix}_dimension',
            'Vector dimension',
            ['collection']
        )

        self.vector_query_top_k = Histogram(
            f'{self.prefix}_query_top_k',
            'Top-k parameter in queries',
            ['collection'],
            buckets=[1, 3, 5, 10, 20, 50, 100]
        )


# Export all metrics classes
__all__ = [
    'MetricsRegistry',
    'LLMMetrics',
    'RAGMetrics',
    'AgentMetrics',
    'EmbeddingMetrics',
    'VectorMetrics',
    'track_time'
]
