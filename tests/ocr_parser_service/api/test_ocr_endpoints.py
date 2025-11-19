"""
Tests for OCR Parser Service API endpoints.
"""
import pytest
from fastapi.testclient import TestClient
import io
from PIL import Image


class TestOCRTextEndpoint:
    """Test suite for OCR text extraction endpoint."""

    def test_ocr_text_success(self, client: TestClient, auth_headers, sample_image):
        """Test successful OCR text extraction."""
        response = client.post(
            "/ocr/text",
            headers=auth_headers,
            files={"file": ("test.png", sample_image, "image/png")},
            data={
                "use_tesseract": True,
                "language": "eng"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "text" in data
        assert "confidence" in data
        assert "job_id" in data

    def test_ocr_paddleocr(self, client: TestClient, auth_headers, sample_image):
        """Test OCR with PaddleOCR."""
        response = client.post(
            "/ocr/text",
            headers=auth_headers,
            files={"file": ("test.png", sample_image, "image/png")},
            data={"use_paddleocr": True}
        )
        assert response.status_code == 200

    def test_ocr_no_file(self, client: TestClient, auth_headers):
        """Test OCR without file."""
        response = client.post(
            "/ocr/text",
            headers=auth_headers
        )
        assert response.status_code == 422

    def test_ocr_invalid_file_type(self, client: TestClient, auth_headers):
        """Test OCR with invalid file type."""
        response = client.post(
            "/ocr/text",
            headers=auth_headers,
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        assert response.status_code == 422


class TestOCRKeyValueEndpoint:
    """Test suite for key-value extraction endpoint."""

    def test_kv_extraction_success(self, client: TestClient, auth_headers, sample_form_image):
        """Test successful key-value extraction."""
        response = client.post(
            "/ocr/kv",
            headers=auth_headers,
            files={"file": ("form.png", sample_form_image, "image/png")},
            data={"use_donut": True}
        )
        assert response.status_code == 200
        data = response.json()
        assert "key_value_pairs" in data
        assert "job_id" in data

    def test_kv_extraction_layoutlm(self, client: TestClient, auth_headers, sample_form_image):
        """Test KV extraction with LayoutLM."""
        response = client.post(
            "/ocr/kv",
            headers=auth_headers,
            files={"file": ("form.png", sample_form_image, "image/png")},
            data={"use_donut": False}
        )
        assert response.status_code == 200


class TestPDFEndpoint:
    """Test suite for PDF extraction endpoint."""

    def test_pdf_extract_text(self, client: TestClient, auth_headers, sample_pdf):
        """Test PDF text extraction."""
        response = client.post(
            "/pdf/extract",
            headers=auth_headers,
            files={"file": ("test.pdf", sample_pdf, "application/pdf")},
            data={"extract_text": True}
        )
        assert response.status_code == 200
        data = response.json()
        assert "text" in data
        assert "page_count" in data

    def test_pdf_extract_images(self, client: TestClient, auth_headers, sample_pdf):
        """Test PDF image extraction."""
        response = client.post(
            "/pdf/extract",
            headers=auth_headers,
            files={"file": ("test.pdf", sample_pdf, "application/pdf")},
            data={
                "extract_images": True,
                "max_images": 5
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "images" in data

    def test_pdf_extract_tables(self, client: TestClient, auth_headers, sample_pdf):
        """Test PDF table extraction."""
        response = client.post(
            "/pdf/extract",
            headers=auth_headers,
            files={"file": ("test.pdf", sample_pdf, "application/pdf")},
            data={"extract_tables": True}
        )
        assert response.status_code == 200
        data = response.json()
        assert "tables" in data

    def test_pdf_extract_all(self, client: TestClient, auth_headers, sample_pdf):
        """Test complete PDF extraction."""
        response = client.post(
            "/pdf/extract",
            headers=auth_headers,
            files={"file": ("test.pdf", sample_pdf, "application/pdf")},
            data={
                "extract_text": True,
                "extract_images": True,
                "extract_tables": True
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert all(key in data for key in ["text", "images", "tables"])


class TestDICOMEndpoint:
    """Test suite for DICOM metadata extraction endpoint."""

    def test_dicom_metadata_extraction(self, client: TestClient, auth_headers, sample_dicom):
        """Test DICOM metadata extraction."""
        response = client.post(
            "/dicom/metadata",
            headers=auth_headers,
            files={"file": ("test.dcm", sample_dicom, "application/dicom")},
            data={"extract_pixel_data": False}
        )
        assert response.status_code == 200
        data = response.json()
        assert "patient_info" in data
        assert "study_info" in data
        assert "series_info" in data

    def test_dicom_with_pixel_data(self, client: TestClient, auth_headers, sample_dicom):
        """Test DICOM extraction with pixel data."""
        response = client.post(
            "/dicom/metadata",
            headers=auth_headers,
            files={"file": ("test.dcm", sample_dicom, "application/dicom")},
            data={"extract_pixel_data": True}
        )
        assert response.status_code == 200
        data = response.json()
        assert "image_info" in data


@pytest.mark.asyncio
class TestOCRServiceAsync:
    """Test suite for async OCR operations."""

    async def test_async_ocr_job(self, client: TestClient, auth_headers, sample_image):
        """Test async OCR job processing."""
        # Submit job
        response = client.post(
            "/ocr/text",
            headers=auth_headers,
            files={"file": ("test.png", sample_image, "image/png")},
            data={"async_processing": True}
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]

        # Check job status
        status_response = client.get(
            f"/ocr/jobs/{job_id}",
            headers=auth_headers
        )
        assert status_response.status_code == 200


@pytest.mark.integration
class TestOCRIntegration:
    """Integration tests for OCR service."""

    def test_full_ocr_workflow(self, client: TestClient, auth_headers):
        """Test complete OCR workflow."""
        # Create test image
        img = Image.new('RGB', (200, 100), color='white')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        img_bytes.seek(0)

        # Extract text
        response = client.post(
            "/ocr/text",
            headers=auth_headers,
            files={"file": ("test.png", img_bytes, "image/png")}
        )
        assert response.status_code == 200
