"""Authentication module for disTensor.

Provides API key validation, credential storage, and gRPC interceptors
for authenticating requests to the disTensor hub.

Example:
    >>> from distensor.auth import load_api_key, require_api_key
    >>> key = load_api_key()  # Returns None if not found
    >>> key = require_api_key()  # Raises if not found
"""

from distensor.auth.api_key import (
    API_KEY_ENV_VAR,
    API_KEY_PATTERN,
    CREDENTIALS_PATH,
    APIKey,
    load_api_key,
    require_api_key,
)
from distensor.auth.credentials import (
    CREDENTIALS_FILE,
    DISTENSOR_DIR,
    HUB_ENDPOINT_ENV_VAR,
    HUB_ENDPOINT_FILE,
    CredentialStore,
)
from distensor.auth.interceptor import (
    AUTH_METADATA_KEY,
    SESSION_METADATA_KEY,
    ClientAuthInterceptor,
    ClientStreamStreamInterceptor,
    ClientStreamUnaryInterceptor,
    ClientUnaryStreamInterceptor,
    HubAuthInterceptor,
    KeyValidator,
    create_auth_interceptors,
)

__all__ = [
    "API_KEY_ENV_VAR",
    "API_KEY_PATTERN",
    "AUTH_METADATA_KEY",
    "CREDENTIALS_FILE",
    "CREDENTIALS_PATH",
    "DISTENSOR_DIR",
    "HUB_ENDPOINT_ENV_VAR",
    "HUB_ENDPOINT_FILE",
    "SESSION_METADATA_KEY",
    "APIKey",
    "ClientAuthInterceptor",
    "ClientStreamStreamInterceptor",
    "ClientStreamUnaryInterceptor",
    "ClientUnaryStreamInterceptor",
    "CredentialStore",
    "HubAuthInterceptor",
    "KeyValidator",
    "create_auth_interceptors",
    "load_api_key",
    "require_api_key",
]
