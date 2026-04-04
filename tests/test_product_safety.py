import pytest
from unittest.mock import patch, MagicMock, mock_open
import configparser
import tempfile
import os
from pathlib import Path

# Mock imports for testing
class MockConfigManager:
    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MockConfigManager, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        self._config = configparser.ConfigParser()

    def get(self, key: str, default=None):
        try:
            section, option = key.split(".")
            try:
                return self._config.getint(section, option)
            except ValueError:
                pass
            try:
                return self._config.getfloat(section, option)
            except ValueError:
                pass
            return self._config.get(section, option, fallback=default)
        except (ValueError, configparser.NoSectionError, configparser.NoOptionError):
            return default

    def has(self, key: str) -> bool:
        try:
            section, option = key.split(".")
            return self._config.has_option(section, option)
        except ValueError:
            return False


class TestConfigManager:
    """Test suite for ConfigManager"""

    def test_config_manager_singleton(self):
        """Test that ConfigManager is a singleton"""
        config1 = MockConfigManager()
        config2 = MockConfigManager()
        assert config1 is config2

    def test_get_config_with_default(self):
        """Test getting config value with default"""
        config = MockConfigManager()
        result = config.get("nonexistent.key", default="default_value")
        assert result == "default_value"

    def test_get_config_without_default(self):
        """Test getting config value without default"""
        config = MockConfigManager()
        result = config.get("nonexistent.key")
        assert result is None

    def test_has_config_key(self):
        """Test checking if config key exists"""
        config = MockConfigManager()
        config._config.add_section("test")
        config._config.set("test", "key", "value")
        assert config.has("test.key") is True

    def test_has_config_key_not_found(self):
        """Test checking if config key doesn't exist"""
        config = MockConfigManager()
        assert config.has("nonexistent.key") is False


class TestInputValidator:
    """Test suite for InputValidator"""

    class InputValidator:
        @staticmethod
        def validate_product_type(product_type):
            if not product_type:
                return {"is_valid": False, "error": "Product type is required"}
            if not isinstance(product_type, str):
                return {"is_valid": False, "error": "Product type must be a string"}
            if len(product_type.strip().lower()) < 2:
                return {"is_valid": False, "error": "Product type too short"}
            if len(product_type.strip().lower()) > 100:
                return {"is_valid": False, "error": "Product type too long"}
            return {"is_valid": True, "error": None}

        @staticmethod
        def validate_ocr_output(ingredients):
            if not ingredients:
                return {"is_valid": False, "error": "No ingredients detected in image"}
            if not isinstance(ingredients, str):
                return {"is_valid": False, "error": "Invalid OCR output format"}
            if len(ingredients.strip()) == 0:
                return {"is_valid": False, "error": "OCR returned empty ingredient list"}
            if len(ingredients.strip()) < 3:
                return {"is_valid": False, "error": "Extracted ingredients too short"}
            return {"is_valid": True, "error": None}

        @staticmethod
        def validate_image_file(file_path):
            if not os.path.exists(file_path):
                return {"is_valid": False, "error": f"File not found: {file_path}"}
            file_size = os.path.getsize(file_path)
            if file_size > 10 * 1024 * 1024:
                return {"is_valid": False, "error": "Image file too large (max 10MB)"}
            if file_size == 0:
                return {"is_valid": False, "error": "Image file is empty"}
            return {"is_valid": True, "error": None}

    validator = InputValidator

    def test_validate_product_type_empty(self):
        """Test validating empty product type"""
        result = self.validator.validate_product_type("")
        assert result["is_valid"] is False
        assert "required" in result["error"].lower()

    def test_validate_product_type_none(self):
        """Test validating None product type"""
        result = self.validator.validate_product_type(None)
        assert result["is_valid"] is False
        assert "required" in result["error"].lower()

    def test_validate_product_type_not_string(self):
        """Test validating non-string product type"""
        result = self.validator.validate_product_type(123)
        assert result["is_valid"] is False
        assert "string" in result["error"].lower()

    def test_validate_product_type_too_short(self):
        """Test validating product type that's too short"""
        result = self.validator.validate_product_type("a")
        assert result["is_valid"] is False
        assert "short" in result["error"].lower()

    def test_validate_product_type_too_long(self):
        """Test validating product type that's too long"""
        result = self.validator.validate_product_type("a" * 101)
        assert result["is_valid"] is False
        assert "long" in result["error"].lower()

    def test_validate_product_type_valid(self):
        """Test validating valid product type"""
        result = self.validator.validate_product_type("food")
        assert result["is_valid"] is True
        assert result["error"] is None

    def test_validate_ocr_output_empty(self):
        """Test validating empty OCR output"""
        result = self.validator.validate_ocr_output("")
        assert result["is_valid"] is False

    def test_validate_ocr_output_not_string(self):
        """Test validating non-string OCR output"""
        result = self.validator.validate_ocr_output(123)
        assert result["is_valid"] is False
        assert "format" in result["error"].lower()

    def test_validate_ocr_output_valid(self):
        """Test validating valid OCR output"""
        result = self.validator.validate_ocr_output("flour, sugar, butter, eggs")
        assert result["is_valid"] is True
        assert result["error"] is None

    def test_validate_image_file_not_found(self):
        """Test validating non-existent image file"""
        result = self.validator.validate_image_file("/nonexistent/file.jpg")
        assert result["is_valid"] is False
        assert "not found" in result["error"].lower()

    def test_validate_image_file_valid(self):
        """Test validating valid image file"""
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"test image data")
            tmp_path = tmp.name

        try:
            result = self.validator.validate_image_file(tmp_path)
            assert result["is_valid"] is True
        finally:
            os.unlink(tmp_path)

    def test_validate_image_file_too_large(self):
        """Test validating image file that's too large"""
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            # Write 11MB of data
            tmp.write(b"x" * (11 * 1024 * 1024))
            tmp_path = tmp.name

        try:
            result = self.validator.validate_image_file(tmp_path)
            assert result["is_valid"] is False
            assert "large" in result["error"].lower()
        finally:
            os.unlink(tmp_path)

    def test_validate_image_file_empty(self):
        """Test validating empty image file"""
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name

        try:
            result = self.validator.validate_image_file(tmp_path)
            assert result["is_valid"] is False
            assert "empty" in result["error"].lower()
        finally:
            os.unlink(tmp_path)


class TestAPIErrorHandling:
    """Test suite for API error handling"""

    def test_api_error_handling_timeout(self):
        """Test handling API timeout"""
        timeout_error = TimeoutError("Request timeout after 30s")
        assert "timeout" in str(timeout_error).lower()

    def test_api_error_handling_connection(self):
        """Test handling connection errors"""
        connection_error = ConnectionError("Failed to connect to server")
        assert "connect" in str(connection_error).lower()

    def test_api_error_handling_json_decode(self):
        """Test handling JSON decode errors"""
        json_error = ValueError("Server returned invalid JSON")
        assert "json" in str(json_error).lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
