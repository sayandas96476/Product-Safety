import logging
import configparser
import os
from pathlib import Path
from typing import Optional, Dict, Any
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
import json

logger = logging.getLogger(__name__)


class ConfigManager:
    """Centralized configuration management with type-safe access."""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance
    
    def _load_config(self):
        """Load configuration from config.ini with defaults."""
        self._config = configparser.ConfigParser()
        config_path = Path(__file__).parent / "config.ini"
        
        if config_path.exists():
            self._config.read(config_path)
            logger.info(f"Configuration loaded from {config_path}")
        else:
            logger.warning(f"Config file not found at {config_path}, using defaults")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Format "section.option" (e.g., "API.endpoint_url")
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        try:
            section, option = key.split(".")
            
            # Try to parse as int
            try:
                return self._config.getint(section, option)
            except ValueError:
                pass
            
            # Try to parse as float
            try:
                return self._config.getfloat(section, option)
            except ValueError:
                pass
            
            # Return as string
            return self._config.get(section, option, fallback=default)
        except (ValueError, configparser.NoSectionError, configparser.NoOptionError):
            logger.warning(f"Config key not found: {key}, using default: {default}")
            return default
    
    def has(self, key: str) -> bool:
        """Check if configuration key exists."""
        try:
            section, option = key.split(".")
            return self._config.has_option(section, option)
        except ValueError:
            return False


class RequestHandler:
    """Robust HTTP request handler with retry logic and timeout enforcement."""
    
    @staticmethod
    def _get_session():
        """Create a requests session with retry strategy."""
        session = requests.Session()
        
        # Configure retry strategy
        retry_strategy = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST", "GET", "PUT"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        return session
    
    @staticmethod
    def post(url: str, files=None, data=None, timeout: int = 30, **kwargs) -> Dict[str, Any]:
        """
        Make POST request with retry logic and timeout.
        
        Args:
            url: Endpoint URL
            files: Files to upload
            data: Form data
            timeout: Request timeout in seconds
            **kwargs: Additional arguments to pass to requests.post()
            
        Returns:
            Response dictionary with success flag and data
            
        Raises:
            TimeoutError: If request times out
            ConnectionError: If connection fails
        """
        session = RequestHandler._get_session()
        
        try:
            logger.debug(f"Making POST request to {url}")
            response = session.post(
                url,
                files=files,
                data=data,
                timeout=timeout,
                **kwargs
            )
            response.raise_for_status()
            
            logger.debug(f"Request successful: {response.status_code}")
            return {
                "success": True,
                "status_code": response.status_code,
                "data": response.json() if response.text else {}
            }
            
        except requests.exceptions.Timeout:
            logger.error(f"Request timeout after {timeout}s")
            raise TimeoutError(f"Request timeout after {timeout}s")
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error: {str(e)}")
            raise ConnectionError(f"Failed to connect to {url}")
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error: {e.response.status_code}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON response: {str(e)}")
            raise ValueError("Server returned invalid JSON")
        except Exception as e:
            logger.exception(f"Unexpected error during request: {str(e)}")
            raise
        finally:
            session.close()


class PathHandler:
    """Cross-platform path handling utilities."""
    
    @staticmethod
    def normalize(path: str) -> str:
        """
        Normalize file path to be cross-platform compatible.
        
        Args:
            path: File path (Windows or Unix style)
            
        Returns:
            Normalized path as string
        """
        try:
            normalized = str(Path(path).resolve())
            logger.debug(f"Path normalized: {path} -> {normalized}")
            return normalized
        except Exception as e:
            logger.error(f"Failed to normalize path {path}: {str(e)}")
            raise ValueError(f"Invalid path: {path}")
    
    @staticmethod
    def exists(path: str) -> bool:
        """Check if path exists."""
        return Path(path).exists()
    
    @staticmethod
    def get_filename(path: str) -> str:
        """Get filename from path."""
        return Path(path).name


class InputValidator:
    """Input validation for API parameters."""
    
    ALLOWED_PRODUCTS = [
        "food", "beverage", "skincare", "cosmetics", 
        "supplement", "medicine", "dairy", "meat",
        "snack", "breakfast", "lunch", "dinner", "dessert"
    ]
    
    @staticmethod
    def validate_product_type(product_type: Optional[str]) -> Dict[str, Any]:
        """
        Validate product type.
        
        Args:
            product_type: User-provided product type
            
        Returns:
            Validation result dictionary with is_valid flag and error message
        """
        if not product_type:
            return {"is_valid": False, "error": "Product type is required"}
        
        if not isinstance(product_type, str):
            return {"is_valid": False, "error": "Product type must be a string"}
        
        product_lower = product_type.strip().lower()
        
        if len(product_lower) < 2:
            return {"is_valid": False, "error": "Product type too short"}
        
        if len(product_lower) > 100:
            return {"is_valid": False, "error": "Product type too long"}
        
        logger.debug(f"Product type validated: {product_type}")
        return {"is_valid": True, "error": None}
    
    @staticmethod
    def validate_ocr_output(ingredients: Optional[str]) -> Dict[str, Any]:
        """
        Validate OCR extracted ingredients.
        
        Args:
            ingredients: Extracted ingredient string
            
        Returns:
            Validation result with is_valid flag and error message
        """
        if not ingredients:
            return {"is_valid": False, "error": "No ingredients detected in image"}
        
        if not isinstance(ingredients, str):
            return {"is_valid": False, "error": "Invalid OCR output format"}
        
        ingredients_stripped = ingredients.strip()
        
        if len(ingredients_stripped) == 0:
            return {"is_valid": False, "error": "OCR returned empty ingredient list"}
        
        if len(ingredients_stripped) < 3:
            return {"is_valid": False, "error": "Extracted ingredients too short"}
        
        logger.debug(f"OCR output validated: {len(ingredients_stripped)} characters")
        return {"is_valid": True, "error": None}
    
    @staticmethod
    def validate_image_file(file_path: str) -> Dict[str, Any]:
        """
        Validate image file exists and is readable.
        
        Args:
            file_path: Path to image file
            
        Returns:
            Validation result with is_valid flag
        """
        try:
            if not PathHandler.exists(file_path):
                return {"is_valid": False, "error": f"File not found: {file_path}"}
            
            # Check file size (max 10MB)
            file_size = os.path.getsize(file_path)
            if file_size > 10 * 1024 * 1024:
                return {"is_valid": False, "error": "Image file too large (max 10MB)"}
            
            if file_size == 0:
                return {"is_valid": False, "error": "Image file is empty"}
            
            logger.debug(f"Image file validated: {file_path} ({file_size} bytes)")
            return {"is_valid": True, "error": None}
            
        except Exception as e:
            logger.error(f"Error validating image file: {str(e)}")
            return {"is_valid": False, "error": f"Failed to validate image: {str(e)}"}
