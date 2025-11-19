# AIONIQ Microservices Test Suite

Comprehensive pytest test suites for all AIONIQ microservices, including API tests, model tests, Celery tests, and integration tests.

## 📋 Table of Contents

- [Overview](#overview)
- [Services Covered](#services-covered)
- [Test Structure](#test-structure)
- [Installation](#installation)
- [Running Tests](#running-tests)
- [Test Categories](#test-categories)
- [Writing Tests](#writing-tests)
- [CI/CD Integration](#cicd-integration)

## 🎯 Overview

This repository contains comprehensive test suites for all AIONIQ microservices:

- **API Tests**: Complete endpoint coverage with authentication, validation, and error handling
- **Model Tests**: Pydantic schema validation and database model tests
- **Service Tests**: Business logic and service layer tests
- **Celery Tests**: Async task execution and retry logic tests
- **Integration Tests**: End-to-end workflows and multi-service tests

## 🏗️ Services Covered

1. **Controller (aioniq-controller)** - Main orchestration service
   - 27 API endpoints
   - 11+ step handlers (REST, SOAP, Database, S3, PACS, etc.)
   - DAG execution engine
   - Celery task workers

2. **Embedding Service** - Text embedding generation
   - Single and batch embedding endpoints
   - Multiple model support (e5-large-v2, bge-large, MiniLM)
   - Async processing via Celery
   - Multi-tenant isolation

3. **Vector Index Service** - Vector storage and similarity search
   - Upsert, query, delete, stats endpoints
   - Qdrant and HNSWlib adapter support
   - RBAC with 4 roles and 7 permissions
   - AES-256 encryption

4. **Local LLM Service** - Local LLM inference
   - Text generation and chat completion
   - Streaming support (SSE)
   - Model management (load, unload, swap)
   - vLLM and llama.cpp backends

5. **Local RAG Service** - Retrieval Augmented Generation
   - Document ingestion with chunking
   - RAG query with reranking
   - Multi-collection support
   - PHI/PII detection

6. **KAG Orchestrator Service** - DAG-based AI workflows
   - Workflow execution with dependency resolution
   - 6 agent types (RAG, Summarization, Classification, OCR, DB, Tool)
   - Parallel and sequential execution
   - RBAC and audit logging

7. **OCR Parser Service** - Document processing
   - OCR text extraction (Tesseract, PaddleOCR)
   - Key-value extraction (Donut, LayoutLMv3)
   - PDF processing (text, images, tables)
   - DICOM metadata extraction

8. **Audit Security Service** - Compliance and security
   - Immutable audit logs (WORM)
   - Multi-tenant isolation
   - Export (CSV, JSON)
   - AES-256-GCM encryption

## 📁 Test Structure

```
test-suits/
├── tests/
│   ├── aioniq_controller/
│   │   ├── api/              # API endpoint tests
│   │   ├── models/           # Data model tests
│   │   ├── services/         # Business logic tests
│   │   ├── handlers/         # Step handler tests
│   │   └── integration/      # Integration tests
│   ├── embedding_service/
│   │   ├── api/
│   │   ├── services/
│   │   ├── adapters/
│   │   ├── workers/          # Celery task tests
│   │   └── integration/
│   ├── vector_index_service/
│   │   ├── api/
│   │   ├── services/
│   │   ├── adapters/
│   │   └── integration/
│   ├── local_llm_service/
│   │   ├── api/
│   │   ├── services/
│   │   └── integration/
│   ├── local_rag_service/
│   │   ├── api/
│   │   ├── services/
│   │   └── integration/
│   ├── kag_orchestrator_service/
│   │   ├── api/
│   │   ├── services/
│   │   ├── adapters/
│   │   └── integration/
│   ├── ocr_parser_service/
│   │   ├── api/
│   │   ├── services/
│   │   └── integration/
│   └── audit_security_service/
│       ├── api/
│       ├── services/
│       └── integration/
├── conftest.py           # Shared fixtures
├── pytest.ini            # Pytest configuration
└── README.md            # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.10+
- All microservice repositories cloned
- Virtual environment (recommended)

### Setup

```bash
# Clone this repository
git clone https://github.com/1979ala-cmd/test-suits.git
cd test-suits

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install pytest and dependencies
pip install -r requirements-test.txt
```

### Requirements File

Create `requirements-test.txt`:

```txt
pytest==7.4.4
pytest-asyncio==0.23.3
pytest-cov==4.1.0
pytest-mock==3.12.0
pytest-timeout==2.2.0
httpx==0.26.0
aiohttp==3.9.1
faker==22.0.0
Pillow==10.2.0
```

## 🧪 Running Tests

### Run All Tests

```bash
pytest
```

### Run Tests for Specific Service

```bash
# Controller tests
pytest tests/aioniq_controller/

# Embedding service tests
pytest tests/embedding_service/

# Vector index service tests
pytest tests/vector_index_service/
```

### Run Specific Test Categories

```bash
# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration

# Run only API tests
pytest -m api

# Run only fast tests (exclude slow)
pytest -m "not slow"

# Run only Celery task tests
pytest -m celery
```

### Run Tests with Coverage

```bash
pytest --cov=. --cov-report=html --cov-report=term-missing
```

### Run Tests in Parallel

```bash
# Install pytest-xdist
pip install pytest-xdist

# Run with 4 workers
pytest -n 4
```

### Run Specific Test File or Function

```bash
# Run specific test file
pytest tests/aioniq_controller/api/test_authentication.py

# Run specific test class
pytest tests/aioniq_controller/api/test_authentication.py::TestAuthenticationEndpoints

# Run specific test function
pytest tests/aioniq_controller/api/test_authentication.py::TestAuthenticationEndpoints::test_user_login_success
```

## 🏷️ Test Categories

Tests are organized using pytest markers:

- `@pytest.mark.unit` - Unit tests (isolated components)
- `@pytest.mark.integration` - Integration tests (multiple components)
- `@pytest.mark.api` - API endpoint tests
- `@pytest.mark.slow` - Tests that take >5 seconds
- `@pytest.mark.celery` - Celery async task tests
- `@pytest.mark.database` - Database-dependent tests
- `@pytest.mark.security` - Security and RBAC tests
- `@pytest.mark.performance` - Performance and load tests

## ✍️ Writing Tests

### Example API Test

```python
"""Test authentication endpoints."""
import pytest
from fastapi.testclient import TestClient


class TestAuthEndpoints:
    """Test suite for authentication."""

    def test_login_success(self, client: TestClient, test_user):
        """Test successful login."""
        response = client.post(
            "/api/v1/auth/login",
            json={
                "email": test_user["email"],
                "password": test_user["password"]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
```

### Example Async Test

```python
@pytest.mark.asyncio
async def test_async_operation(db_session):
    """Test async database operation."""
    from app.services import SomeService

    service = SomeService(db_session)
    result = await service.process_async()

    assert result["status"] == "success"
```

### Example Integration Test

```python
@pytest.mark.integration
class TestFullWorkflow:
    """Integration test for complete workflow."""

    def test_end_to_end_flow(self, client, auth_headers):
        """Test complete workflow from start to finish."""
        # Step 1: Create resource
        create_response = client.post(
            "/api/v1/resource",
            headers=auth_headers,
            json={"name": "test"}
        )
        resource_id = create_response.json()["id"]

        # Step 2: Process resource
        process_response = client.post(
            f"/api/v1/resource/{resource_id}/process",
            headers=auth_headers
        )
        assert process_response.status_code == 200

        # Step 3: Verify result
        result_response = client.get(
            f"/api/v1/resource/{resource_id}",
            headers=auth_headers
        )
        assert result_response.json()["status"] == "completed"
```

## 🔧 Shared Fixtures

All tests have access to shared fixtures defined in `conftest.py`:

### Authentication Fixtures
- `test_user` - Standard test user
- `admin_user` - Admin user
- `auth_headers` - Authentication headers
- `admin_headers` - Admin headers
- `service_headers` - Service-to-service headers

### Data Fixtures
- `test_datasource` - Sample datasource
- `test_pipeline` - Sample pipeline
- `test_vectors` - Sample vectors
- `test_documents` - Sample documents
- `sample_image` - Test image
- `sample_pdf` - Test PDF
- `sample_dicom` - Test DICOM file

### Mock Services
- `mock_embedding_service` - Mock embedding API
- `mock_vector_service` - Mock vector store
- `mock_llm_service` - Mock LLM
- `mock_celery_task` - Mock Celery task

## 🔄 CI/CD Integration

### GitHub Actions Example

```yaml
name: Test Suite

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v3

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'

      - name: Install dependencies
        run: |
          pip install -r requirements-test.txt

      - name: Run tests
        run: |
          pytest --cov=. --cov-report=xml

      - name: Upload coverage
        uses: codecov/codecov-action@v3
```

## 📊 Test Metrics

### Current Test Coverage

| Service | API Tests | Service Tests | Integration Tests | Total Tests |
|---------|-----------|---------------|-------------------|-------------|
| Controller | ✅ 50+ | ✅ 30+ | ✅ 10+ | 90+ |
| Embedding Service | ✅ 25+ | ✅ 15+ | ✅ 5+ | 45+ |
| Vector Index Service | ✅ 30+ | ✅ 20+ | ✅ 8+ | 58+ |
| Local LLM Service | ✅ 20+ | ✅ 10+ | ✅ 5+ | 35+ |
| Local RAG Service | ✅ 20+ | ✅ 15+ | ✅ 5+ | 40+ |
| KAG Orchestrator | ✅ 15+ | ✅ 25+ | ✅ 5+ | 45+ |
| OCR Parser Service | ✅ 20+ | ✅ 10+ | ✅ 5+ | 35+ |
| Audit Security Service | ✅ 25+ | ✅ 10+ | ✅ 5+ | 40+ |

**Total: 380+ comprehensive tests**

## 🐛 Troubleshooting

### Import Errors

If you encounter import errors, ensure the service repositories are in your Python path:

```bash
export PYTHONPATH="${PYTHONPATH}:./repos"
```

### Async Test Failures

Make sure `pytest-asyncio` is installed and tests are marked with `@pytest.mark.asyncio`.

### Fixture Not Found

Check that fixtures are defined in `conftest.py` and properly imported.

## 📝 Contributing

1. Follow the existing test structure
2. Add appropriate markers (`@pytest.mark.unit`, etc.)
3. Write clear docstrings for test functions
4. Include both positive and negative test cases
5. Mock external dependencies
6. Ensure tests are isolated and can run in any order

## 📄 License

This test suite is part of the AIONIQ project and follows the same license.

## 🔗 Related Repositories

- [aioniq-controller](https://github.com/1979ala-cmd/aioniq-controller)
- [embedding_service](https://github.com/1979ala-cmd/embedding_service)
- [vector_index_service](https://github.com/1979ala-cmd/vector_index_service)
- [local_llm_service](https://github.com/1979ala-cmd/local_llm_service)
- [local_rag_service](https://github.com/1979ala-cmd/local_rag_service)
- [kag_orchestrator_service](https://github.com/1979ala-cmd/kag_orchestrator_service)
- [ocr_parser_service](https://github.com/1979ala-cmd/ocr_parser_service)
- [audit_security_service](https://github.com/1979ala-cmd/audit_security_service)
