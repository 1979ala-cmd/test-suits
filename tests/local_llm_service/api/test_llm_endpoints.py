"""
Tests for Local LLM Service API endpoints.
"""
import pytest
from fastapi.testclient import TestClient


class TestGenerateEndpoint:
    """Test suite for text generation endpoint."""

    def test_generate_success(self, client: TestClient, auth_headers):
        """Test successful text generation."""
        response = client.post(
            "/api/v1/generate",
            headers=auth_headers,
            json={
                "prompt": "What is the capital of France?",
                "max_tokens": 100,
                "temperature": 0.7
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "generated_text" in data
        assert "tokens_generated" in data
        assert "finish_reason" in data

    def test_generate_with_stop_sequences(self, client: TestClient, auth_headers):
        """Test generation with stop sequences."""
        response = client.post(
            "/api/v1/generate",
            headers=auth_headers,
            json={
                "prompt": "Count to ten:",
                "max_tokens": 100,
                "stop": ["\n", "ten"]
            }
        )
        assert response.status_code == 200

    def test_generate_empty_prompt(self, client: TestClient, auth_headers):
        """Test generation with empty prompt."""
        response = client.post(
            "/api/v1/generate",
            headers=auth_headers,
            json={"prompt": ""}
        )
        assert response.status_code == 422

    def test_generate_max_tokens_exceeded(self, client: TestClient, auth_headers):
        """Test generation with tokens exceeding limit."""
        response = client.post(
            "/api/v1/generate",
            headers=auth_headers,
            json={
                "prompt": "Test",
                "max_tokens": 10000  # Exceeds limit
            }
        )
        assert response.status_code == 422


class TestChatEndpoint:
    """Test suite for chat completion endpoint."""

    def test_chat_completion(self, client: TestClient, auth_headers):
        """Test chat completion."""
        response = client.post(
            "/api/v1/chat",
            headers=auth_headers,
            json={
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is 2+2?"}
                ],
                "max_tokens": 100
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert data["message"]["role"] == "assistant"
        assert "content" in data["message"]

    def test_chat_multi_turn(self, client: TestClient, auth_headers):
        """Test multi-turn conversation."""
        response = client.post(
            "/api/v1/chat",
            headers=auth_headers,
            json={
                "messages": [
                    {"role": "user", "content": "My name is Alice."},
                    {"role": "assistant", "content": "Hello Alice!"},
                    {"role": "user", "content": "What's my name?"}
                ]
            }
        )
        assert response.status_code == 200
        assert "alice" in response.json()["message"]["content"].lower()

    def test_chat_empty_messages(self, client: TestClient, auth_headers):
        """Test chat with empty messages."""
        response = client.post(
            "/api/v1/chat",
            headers=auth_headers,
            json={"messages": []}
        )
        assert response.status_code == 422

    def test_chat_invalid_role(self, client: TestClient, auth_headers):
        """Test chat with invalid role."""
        response = client.post(
            "/api/v1/chat",
            headers=auth_headers,
            json={
                "messages": [
                    {"role": "invalid_role", "content": "Test"}
                ]
            }
        )
        assert response.status_code == 422


class TestStreamEndpoint:
    """Test suite for streaming endpoint."""

    def test_stream_generation(self, client: TestClient, auth_headers):
        """Test streaming text generation."""
        response = client.post(
            "/api/v1/stream",
            headers=auth_headers,
            json={
                "prompt": "Tell me a short story",
                "max_tokens": 100
            },
            stream=True
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream"

        # Collect streamed data
        chunks = []
        for line in response.iter_lines():
            if line:
                chunks.append(line.decode())

        assert len(chunks) > 0

    def test_stream_chat(self, client: TestClient, auth_headers):
        """Test streaming chat completion."""
        response = client.post(
            "/api/v1/stream",
            headers=auth_headers,
            json={
                "messages": [
                    {"role": "user", "content": "Count to 5"}
                ]
            },
            stream=True
        )
        assert response.status_code == 200


class TestModelManagement:
    """Test suite for model management endpoints."""

    def test_list_models(self, client: TestClient, auth_headers):
        """Test listing loaded models."""
        response = client.get(
            "/api/v1/models",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_load_model(self, client: TestClient, auth_headers):
        """Test loading a model."""
        response = client.post(
            "/api/v1/models/load",
            headers=auth_headers,
            json={
                "model_name": "llama-2-7b-chat",
                "backend": "vllm"
            }
        )
        assert response.status_code in [200, 202]  # Success or accepted

    def test_unload_model(self, client: TestClient, auth_headers):
        """Test unloading a model."""
        response = client.post(
            "/api/v1/models/llama-2-7b-chat/unload",
            headers=auth_headers
        )
        assert response.status_code == 200

    def test_swap_models(self, client: TestClient, auth_headers):
        """Test hot-swapping models."""
        response = client.post(
            "/api/v1/models/mistral-7b/swap",
            headers=auth_headers,
            json={
                "new_model_name": "llama-2-13b",
                "backend": "vllm"
            }
        )
        assert response.status_code in [200, 202]

    def test_get_gpu_info(self, client: TestClient, auth_headers):
        """Test getting GPU information."""
        response = client.get(
            "/api/v1/gpu-info",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "gpu_available" in data


@pytest.mark.integration
class TestLLMIntegration:
    """Integration tests for LLM service."""

    def test_full_generation_workflow(self, client: TestClient, auth_headers):
        """Test complete generation workflow."""
        # Check models
        models_response = client.get("/api/v1/models", headers=auth_headers)
        assert models_response.status_code == 200

        # Generate text
        gen_response = client.post(
            "/api/v1/generate",
            headers=auth_headers,
            json={
                "prompt": "What is AI?",
                "max_tokens": 50
            }
        )
        assert gen_response.status_code == 200
        assert len(gen_response.json()["generated_text"]) > 0

    def test_chat_with_context(self, client: TestClient, auth_headers):
        """Test chat maintaining context."""
        # First message
        response1 = client.post(
            "/api/v1/chat",
            headers=auth_headers,
            json={
                "messages": [
                    {"role": "user", "content": "Remember the number 42"}
                ]
            }
        )
        assert response1.status_code == 200

        # Follow-up using same conversation
        response2 = client.post(
            "/api/v1/chat",
            headers=auth_headers,
            json={
                "messages": [
                    {"role": "user", "content": "Remember the number 42"},
                    response1.json()["message"],
                    {"role": "user", "content": "What number did I ask you to remember?"}
                ]
            }
        )
        assert response2.status_code == 200
