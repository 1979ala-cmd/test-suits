"""
Tests for Audit & Security Service API endpoints.
"""
import pytest
from fastapi.testclient import TestClient
from datetime import datetime, timedelta


class TestAuditLogEndpoints:
    """Test suite for audit log endpoints."""

    def test_create_audit_log(self, client: TestClient, auth_headers):
        """Test creating an audit log entry."""
        response = client.post(
            "/api/v1/audit/logs",
            headers=auth_headers,
            json={
                "tenant_id": "test-tenant",
                "user_id": "user123",
                "action": "LOGIN",
                "resource_type": "USER",
                "resource_id": "user123",
                "status": "SUCCESS",
                "ip_address": "192.168.1.1",
                "user_agent": "TestClient/1.0"
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["action"] == "LOGIN"
        assert "id" in data
        assert "timestamp" in data

    def test_create_audit_log_with_details(self, client: TestClient, auth_headers):
        """Test creating audit log with additional details."""
        response = client.post(
            "/api/v1/audit/logs",
            headers=auth_headers,
            json={
                "tenant_id": "test-tenant",
                "user_id": "user123",
                "action": "DATA_ACCESS",
                "resource_type": "DOCUMENT",
                "resource_id": "doc456",
                "status": "SUCCESS",
                "details": {
                    "access_type": "read",
                    "data_classification": "CONFIDENTIAL"
                }
            }
        )
        assert response.status_code == 201

    def test_list_audit_logs(self, client: TestClient, auth_headers):
        """Test listing audit logs."""
        response = client.get(
            "/api/v1/audit/logs",
            headers=auth_headers,
            params={"tenant_id": "test-tenant"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "logs" in data
        assert isinstance(data["logs"], list)

    def test_list_audit_logs_pagination(self, client: TestClient, auth_headers):
        """Test audit log listing with pagination."""
        response = client.get(
            "/api/v1/audit/logs",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "skip": 0,
                "limit": 10
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["logs"]) <= 10

    def test_filter_logs_by_action(self, client: TestClient, auth_headers):
        """Test filtering logs by action."""
        response = client.get(
            "/api/v1/audit/logs",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "action": "LOGIN"
            }
        )
        assert response.status_code == 200
        data = response.json()
        for log in data["logs"]:
            assert log["action"] == "LOGIN"

    def test_filter_logs_by_user(self, client: TestClient, auth_headers):
        """Test filtering logs by user."""
        response = client.get(
            "/api/v1/audit/logs",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "user_id": "user123"
            }
        )
        assert response.status_code == 200

    def test_filter_logs_by_date_range(self, client: TestClient, auth_headers):
        """Test filtering logs by date range."""
        start_date = (datetime.utcnow() - timedelta(days=7)).isoformat()
        end_date = datetime.utcnow().isoformat()

        response = client.get(
            "/api/v1/audit/logs",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "start_date": start_date,
                "end_date": end_date
            }
        )
        assert response.status_code == 200

    def test_get_audit_log_by_id(self, client: TestClient, auth_headers, test_audit_log):
        """Test retrieving specific audit log."""
        response = client.get(
            f"/api/v1/audit/logs/{test_audit_log['id']}",
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_audit_log["id"]

    def test_audit_log_immutability(self, client: TestClient, auth_headers, test_audit_log):
        """Test that audit logs cannot be modified."""
        response = client.put(
            f"/api/v1/audit/logs/{test_audit_log['id']}",
            headers=auth_headers,
            json={"action": "MODIFIED"}
        )
        # Should not allow modification (WORM - Write Once Read Many)
        assert response.status_code == 405

    def test_audit_log_deletion_protection(self, client: TestClient, auth_headers, test_audit_log):
        """Test that audit logs cannot be deleted."""
        response = client.delete(
            f"/api/v1/audit/logs/{test_audit_log['id']}",
            headers=auth_headers
        )
        # Should not allow deletion
        assert response.status_code == 405


class TestAuditExportEndpoint:
    """Test suite for audit log export endpoint."""

    def test_export_audit_logs_csv(self, client: TestClient, auth_headers):
        """Test exporting audit logs as CSV."""
        response = client.get(
            "/api/v1/audit/export",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "format": "csv"
            }
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/csv"

    def test_export_audit_logs_json(self, client: TestClient, auth_headers):
        """Test exporting audit logs as JSON."""
        response = client.get(
            "/api/v1/audit/export",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "format": "json"
            }
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"

    def test_export_with_date_range(self, client: TestClient, auth_headers):
        """Test exporting logs for specific date range."""
        start_date = (datetime.utcnow() - timedelta(days=30)).isoformat()
        end_date = datetime.utcnow().isoformat()

        response = client.get(
            "/api/v1/audit/export",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "start_date": start_date,
                "end_date": end_date,
                "format": "csv"
            }
        )
        assert response.status_code == 200


class TestSecurityEndpoints:
    """Test suite for security-related endpoints."""

    def test_tenant_isolation(self, client: TestClient, tenant1_headers, tenant2_headers):
        """Test tenant isolation in audit logs."""
        # Create log for tenant1
        client.post(
            "/api/v1/audit/logs",
            headers=tenant1_headers,
            json={
                "tenant_id": "tenant1",
                "action": "TEST",
                "resource_type": "TEST"
            }
        )

        # Tenant2 should not see tenant1's logs
        response = client.get(
            "/api/v1/audit/logs",
            headers=tenant2_headers,
            params={"tenant_id": "tenant1"}
        )
        # Should either return 403 or empty list
        assert response.status_code in [200, 403]
        if response.status_code == 200:
            assert len(response.json()["logs"]) == 0

    def test_unauthorized_access(self, client: TestClient):
        """Test access without authorization."""
        response = client.get("/api/v1/audit/logs")
        assert response.status_code == 401


class TestAuditStatistics:
    """Test suite for audit statistics."""

    def test_get_audit_stats(self, client: TestClient, auth_headers):
        """Test getting audit statistics."""
        response = client.get(
            "/api/v1/audit/stats",
            headers=auth_headers,
            params={"tenant_id": "test-tenant"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "total_logs" in data
        assert "actions_breakdown" in data

    def test_get_user_activity(self, client: TestClient, auth_headers):
        """Test getting user activity statistics."""
        response = client.get(
            "/api/v1/audit/stats/user/user123",
            headers=auth_headers,
            params={"tenant_id": "test-tenant"}
        )
        assert response.status_code == 200


@pytest.mark.integration
class TestAuditIntegration:
    """Integration tests for audit service."""

    def test_audit_logging_workflow(self, client: TestClient, auth_headers):
        """Test complete audit logging workflow."""
        # Create multiple audit logs
        actions = ["LOGIN", "DATA_ACCESS", "LOGOUT"]
        log_ids = []

        for action in actions:
            response = client.post(
                "/api/v1/audit/logs",
                headers=auth_headers,
                json={
                    "tenant_id": "test-tenant",
                    "user_id": "user123",
                    "action": action,
                    "resource_type": "USER",
                    "status": "SUCCESS"
                }
            )
            assert response.status_code == 201
            log_ids.append(response.json()["id"])

        # Retrieve all logs
        list_response = client.get(
            "/api/v1/audit/logs",
            headers=auth_headers,
            params={"tenant_id": "test-tenant"}
        )
        assert list_response.status_code == 200
        assert len(list_response.json()["logs"]) >= 3

        # Export logs
        export_response = client.get(
            "/api/v1/audit/export",
            headers=auth_headers,
            params={
                "tenant_id": "test-tenant",
                "format": "json"
            }
        )
        assert export_response.status_code == 200
