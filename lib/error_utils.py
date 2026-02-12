import logging
from typing import Optional

def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """
    Configure logging for the microservice.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path for logging to file
    """
    # Convert string level to logging level
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Setup handlers
    handlers = []
    
    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    handlers.append(console_handler)

    # Setup file handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True  # Override any existing configuration
    )

    # Set specific levels for noisy libraries
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('google').setLevel(logging.WARNING)
    logging.getLogger('mistralai').setLevel(logging.WARNING)

    logger = logging.getLogger(__name__)
    logger.info(f"Logging configured at level {level}")

def create_error_response(error_type: str, message: str, details: str = None) -> dict:
    """Create a simple error response."""
    return {
        "success": False,
        "error": {
            "type": error_type,
            "message": message,
            "details": details
        }
    }


def create_success_response(data=None, message=None):
    """Create a simple success response."""
    response = {"success": True}
    if data is not None:
        response["data"] = data
    if message:
        response["message"] = message
    return response


def api_error(service: str, operation: str, details: str = None, context: dict = None) -> dict:
    """Create an API error response."""
    return create_error_response(
        "APIError",
        f"{service} {operation} failed",
        details or "Unknown error"
    )


def configuration_error(service: str, issue: str) -> dict:
    """Create a configuration error response."""
    return create_error_response(
        "ConfigurationError",
        f"{service} configuration issue: {issue}"
    )


def processing_error(operation: str, details: str = None, context: dict = None) -> dict:
    """Create a processing error response."""
    return create_error_response(
        "ProcessingError",
        f"Processing failed during {operation}",
        details or "Unknown processing error"
    )


def validation_error(message: str, details: str = None, field: str = None) -> dict:
    """Create a validation error response."""
    return create_error_response(
        "ValidationError",
        message,
        details
    )

# Missing Exception Classes
class AppError(Exception):
    def __init__(self, message, details=None, field=None, value=None):
        self.message = message
        self.details = details
        self.field = field
        self.value = value
        super().__init__(self.message)

    def to_error_response(self):
        return create_error_response(self.__class__.__name__, self.message, self.details)

    def log_error(self):
        logger = logging.getLogger(__name__)
        logger.error(f"{self.__class__.__name__}: {self.message} - {self.details}")

class ValidationError(AppError):
    def __init__(self, message, details=None, field=None, value=None):
        super().__init__(message, details, field, value)

class APIError(AppError): pass
class ProcessingError(AppError): pass
class ResourceError(AppError):
    def __init__(self, resource_type, resource_id, action, details=None):
        message = f"Resource error on {resource_type} {resource_id}: {action}"
        super().__init__(message, details)

class AuthenticationError(AppError): 
    pass
class ModelError(AppError):
    def __init__(self, model_name, operation, details=None):
        message = f"Model error {model_name}: {operation}"
        super().__init__(message, details)

class DatabaseError(AppError):
    def __init__(self, operation, details=None):
        message = f"Database error during {operation}"
        super().__init__(message, details)

class EmbeddingError(AppError):
    def __init__(self, operation, details=None, dimension_mismatch=False):
        message = f"Embedding error during {operation}"
        super().__init__(message, details)
        self.dimension_mismatch = dimension_mismatch
