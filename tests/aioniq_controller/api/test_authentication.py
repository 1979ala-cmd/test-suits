"""
Tests for Authentication API endpoints in AIONIQ Controller.
"""
import pytest
from fastapi.testclient import TestClient
from datetime import datetime, timedelta


class TestAuthenticationEndpoints:
    """Test suite for authentication endpoints."""

    def test_user_registration_success(self, client: TestClient):
        """Test successful user registration."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "newuser@example.com",
                "password": "SecurePass123!",
                "full_name": "New User"
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "newuser@example.com"
        assert data["full_name"] == "New User"
        assert "id" in data
        assert "password" not in data

    def test_user_registration_duplicate_email(self, client: TestClient, test_user):
        """Test registration with existing email."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": test_user["email"],
                "password": "SecurePass123!",
                "full_name": "Duplicate User"
            }
        )
        assert response.status_code == 400
        assert "already exists" in response.json()["detail"].lower()

    def test_user_registration_weak_password(self, client: TestClient):
        """Test registration with weak password."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "user@example.com",
                "password": "123",
                "full_name": "User"
            }
        )
        assert response.status_code == 422

    def test_user_login_success(self, client: TestClient, test_user):
        """Test successful user login."""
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
        assert data["token_type"] == "bearer"

    def test_user_login_invalid_credentials(self, client: TestClient):
        """Test login with invalid credentials."""
        response = client.post(
            "/api/v1/auth/login",
            json={
                "email": "nonexistent@example.com",
                "password": "wrongpassword"
            }
        )
        assert response.status_code == 401
        assert "incorrect" in response.json()["detail"].lower()

    def test_user_login_wrong_password(self, client: TestClient, test_user):
        """Test login with correct email but wrong password."""
        response = client.post(
            "/api/v1/auth/login",
            json={
                "email": test_user["email"],
                "password": "WrongPassword123!"
            }
        )
        assert response.status_code == 401

    def test_get_current_user(self, client: TestClient, auth_headers):
        """Test getting current user info."""
        response = client.get(
            "/api/v1/auth/me",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "email" in data
        assert "id" in data
        assert "password" not in data

    def test_get_current_user_unauthorized(self, client: TestClient):
        """Test getting user info without authentication."""
        response = client.get("/api/v1/auth/me")
        assert response.status_code == 401

    def test_get_current_user_invalid_token(self, client: TestClient):
        """Test getting user info with invalid token."""
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer invalid_token"}
        )
        assert response.status_code == 401

    def test_refresh_token_success(self, client: TestClient, test_user):
        """Test token refresh."""
        # First login to get refresh token
        login_response = client.post(
            "/api/v1/auth/login",
            json={
                "email": test_user["email"],
                "password": test_user["password"]
            }
        )
        refresh_token = login_response.json()["refresh_token"]

        # Use refresh token to get new access token
        response = client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": refresh_token}
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    def test_refresh_token_invalid(self, client: TestClient):
        """Test token refresh with invalid token."""
        response = client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": "invalid_token"}
        )
        assert response.status_code == 401

    def test_logout_success(self, client: TestClient, auth_headers):
        """Test user logout."""
        response = client.post(
            "/api/v1/auth/logout",
            headers=auth_headers
        )
        assert response.status_code == 200
        assert response.json()["message"] == "Successfully logged out"

    def test_logout_without_auth(self, client: TestClient):
        """Test logout without authentication."""
        response = client.post("/api/v1/auth/logout")
        assert response.status_code == 401


@pytest.mark.asyncio
class TestAuthenticationSecurity:
    """Test suite for authentication security features."""

    async def test_password_hashing(self, db_session):
        """Test that passwords are properly hashed."""
        from app.models.user import User
        from app.core.security import get_password_hash, verify_password

        password = "TestPassword123!"
        hashed = get_password_hash(password)

        assert hashed != password
        assert verify_password(password, hashed)
        assert not verify_password("WrongPassword", hashed)

    async def test_token_expiration(self, client: TestClient, test_user):
        """Test that tokens expire correctly."""
        from app.core.security import create_access_token
        from datetime import timedelta

        # Create token that expires in 1 second
        token = create_access_token(
            data={"sub": test_user["email"]},
            expires_delta=timedelta(seconds=-1)
        )

        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 401


@pytest.mark.integration
class TestAuthenticationIntegration:
    """Integration tests for authentication flow."""

    def test_full_auth_flow(self, client: TestClient):
        """Test complete authentication flow: register -> login -> access protected endpoint -> logout."""
        # Register
        register_response = client.post(
            "/api/v1/auth/register",
            json={
                "email": "flowtest@example.com",
                "password": "SecurePass123!",
                "full_name": "Flow Test User"
            }
        )
        assert register_response.status_code == 201

        # Login
        login_response = client.post(
            "/api/v1/auth/login",
            json={
                "email": "flowtest@example.com",
                "password": "SecurePass123!"
            }
        )
        assert login_response.status_code == 200
        token = login_response.json()["access_token"]

        # Access protected endpoint
        me_response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert me_response.status_code == 200
        assert me_response.json()["email"] == "flowtest@example.com"

        # Logout
        logout_response = client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert logout_response.status_code == 200
