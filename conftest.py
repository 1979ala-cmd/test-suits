"""
Shared pytest fixtures and configuration for all microservice tests.
"""
import pytest
import asyncio
from typing import Generator, Dict
from unittest.mock import Mock
import io
from PIL import Image


# ==================== AsyncIO Configuration ====================

@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


# ==================== Test Clients ====================

@pytest.fixture
def client():
    """Create a test client for FastAPI applications."""
    from fastapi.testclient import TestClient
    # This will be imported per-service
    # Services should override this fixture with their specific app
    pass


# ==================== Authentication Fixtures ====================

@pytest.fixture
def test_user() -> Dict:
    """Create a test user."""
    return {
        "id": "test-user-123",
        "email": "test@example.com",
        "password": "TestPass123!",
        "full_name": "Test User",
        "role": "user"
    }


@pytest.fixture
def admin_user() -> Dict:
    """Create an admin user."""
    return {
        "id": "admin-user-123",
        "email": "admin@example.com",
        "password": "AdminPass123!",
        "full_name": "Admin User",
        "role": "admin"
    }


@pytest.fixture
def auth_headers(test_user) -> Dict[str, str]:
    """Create authentication headers."""
    # Mock JWT token for testing
    return {
        "Authorization": "Bearer test_token_123",
        "X-Tenant-ID": "test-tenant"
    }


@pytest.fixture
def admin_headers(admin_user) -> Dict[str, str]:
    """Create admin authentication headers."""
    return {
        "Authorization": "Bearer admin_token_123",
        "X-Tenant-ID": "test-tenant",
        "X-API-Key": "admin-api-key"
    }


@pytest.fixture
def service_headers() -> Dict[str, str]:
    """Create service-to-service authentication headers."""
    return {
        "Authorization": "Bearer service_token_123",
        "X-Tenant-ID": "test-tenant",
        "X-API-Key": "service-api-key"
    }


@pytest.fixture
def tenant1_headers() -> Dict[str, str]:
    """Headers for tenant1."""
    return {
        "Authorization": "Bearer tenant1_token",
        "X-Tenant-ID": "tenant1"
    }


@pytest.fixture
def tenant2_headers() -> Dict[str, str]:
    """Headers for tenant2."""
    return {
        "Authorization": "Bearer tenant2_token",
        "X-Tenant-ID": "tenant2"
    }


# ==================== Data Source Fixtures ====================

@pytest.fixture
def test_datasource() -> Dict:
    """Create a test datasource."""
    return {
        "id": "ds-123",
        "name": "Test REST API",
        "type": "REST",
        "config": {
            "base_url": "https://api.example.com",
            "auth_type": "bearer"
        }
    }


# ==================== Pipeline Fixtures ====================

@pytest.fixture
def test_pipeline() -> Dict:
    """Create a test pipeline."""
    return {
        "id": "pipeline-123",
        "name": "Test Pipeline",
        "description": "A test pipeline",
        "steps": [
            {
                "name": "Step 1",
                "type": "REST",
                "config": {},
                "order": 1
            }
        ]
    }


@pytest.fixture
def test_pipeline_run() -> Dict:
    """Create a test pipeline run."""
    return {
        "run_id": "run-123",
        "pipeline_id": "pipeline-123",
        "status": "PENDING"
    }


# ==================== Vector/Embedding Fixtures ====================

@pytest.fixture
def test_vectors() -> list:
    """Create test vectors."""
    return [
        [0.1, 0.2, 0.3, 0.4] * 256,  # 1024-dim vector
        [0.5, 0.6, 0.7, 0.8] * 256,
        [0.9, 0.1, 0.2, 0.3] * 256
    ]


@pytest.fixture
def test_collection() -> str:
    """Test collection name."""
    return "test_collection"


@pytest.fixture
def test_task_id() -> str:
    """Test async task ID."""
    return "task-123-456-789"


# ==================== Document Fixtures ====================

@pytest.fixture
def test_documents() -> list:
    """Create test documents."""
    return [
        {
            "id": "doc1",
            "content": "This is a test document about artificial intelligence.",
            "metadata": {"source": "test", "category": "AI"}
        },
        {
            "id": "doc2",
            "content": "Machine learning is a subset of AI that focuses on algorithms.",
            "metadata": {"source": "test", "category": "ML"}
        }
    ]


# ==================== Image Fixtures ====================

@pytest.fixture
def sample_image() -> io.BytesIO:
    """Create a sample image for testing."""
    img = Image.new('RGB', (200, 100), color='white')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    return img_bytes


@pytest.fixture
def sample_form_image() -> io.BytesIO:
    """Create a sample form image for KV extraction testing."""
    img = Image.new('RGB', (400, 300), color='white')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    return img_bytes


@pytest.fixture
def sample_pdf() -> io.BytesIO:
    """Create a sample PDF for testing."""
    # Mock PDF bytes
    pdf_bytes = io.BytesIO(b"%PDF-1.4 mock pdf content")
    pdf_bytes.seek(0)
    return pdf_bytes


@pytest.fixture
def sample_dicom() -> io.BytesIO:
    """Create a sample DICOM file for testing."""
    # Mock DICOM bytes
    dicom_bytes = io.BytesIO(b"DICM mock dicom content")
    dicom_bytes.seek(0)
    return dicom_bytes


# ==================== Audit Log Fixtures ====================

@pytest.fixture
def test_audit_log() -> Dict:
    """Create a test audit log."""
    return {
        "id": "audit-123",
        "tenant_id": "test-tenant",
        "user_id": "user123",
        "action": "LOGIN",
        "resource_type": "USER",
        "resource_id": "user123",
        "status": "SUCCESS",
        "timestamp": "2024-01-01T00:00:00Z"
    }


# ==================== Database Fixtures ====================

@pytest.fixture
async def db_session():
    """Create a test database session."""
    # This should be overridden by services that need real DB connections
    # For unit tests, use mocks
    from unittest.mock import AsyncMock
    mock_session = AsyncMock()
    yield mock_session
    await mock_session.close()


# ==================== Mock Service Fixtures ====================

@pytest.fixture
def mock_embedding_service():
    """Mock embedding service."""
    mock = Mock()
    mock.embed_text.return_value = [0.1] * 1024
    mock.embed_batch.return_value = [[0.1] * 1024, [0.2] * 1024]
    return mock


@pytest.fixture
def mock_vector_service():
    """Mock vector service."""
    mock = Mock()
    mock.upsert.return_value = {"success": True, "count": 10}
    mock.query.return_value = {"results": [], "count": 0}
    return mock


@pytest.fixture
def mock_llm_service():
    """Mock LLM service."""
    mock = Mock()
    mock.generate.return_value = {
        "generated_text": "This is a test response",
        "tokens_generated": 10
    }
    return mock


# ==================== Celery Fixtures ====================

@pytest.fixture
def mock_celery_task():
    """Mock Celery task."""
    mock = Mock()
    mock.delay.return_value = Mock(id="task-123")
    mock.apply_async.return_value = Mock(id="task-456")
    return mock


# ==================== Pytest Configuration ====================

def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "unit: mark test as unit test"
    )
    config.addinivalue_line(
        "markers", "api: mark test as API test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "celery: mark test as Celery task test"
    )
    config.addinivalue_line(
        "markers", "database: mark test as database test"
    )


# ==================== Helper Functions ====================

@pytest.fixture
def assert_valid_uuid():
    """Helper to validate UUID format."""
    import re
    uuid_pattern = re.compile(
        r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        re.IGNORECASE
    )

    def _assert(value):
        assert uuid_pattern.match(value), f"Invalid UUID: {value}"

    return _assert


@pytest.fixture
def assert_valid_timestamp():
    """Helper to validate ISO timestamp format."""
    from datetime import datetime

    def _assert(value):
        try:
            datetime.fromisoformat(value.replace('Z', '+00:00'))
        except (ValueError, AttributeError):
            pytest.fail(f"Invalid timestamp: {value}")

    return _assert
