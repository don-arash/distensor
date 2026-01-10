# Plan 18: Authentication & API Keys

## Overview

Implement authentication infrastructure for the disTensor platform. This plan establishes the API key format, client-side credential management, and gRPC interceptors for validating authenticated requests at the hub.

---

## Objectives

1. Define API key format and generation standards
2. Implement client-side credential loading (env var, config file)
3. Create gRPC auth interceptor for hub-side validation
4. Design rate limiting hooks for platform integration
5. Support both cloud-hosted and self-hosted authentication modes

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 01: Foundation | `distensor.core.config`, `distensor.core.exceptions` |
| 02: Protocols | Proto messages for auth (new `auth.proto`) |
| 03: Communication | gRPC client patterns, `ClientConfig` |

---

## Deliverables

### D18.1: Package Structure

```
distensor/
├── auth/
│   ├── __init__.py           # Public exports
│   ├── api_key.py            # Key loading and validation
│   ├── credentials.py        # Credential storage management
│   └── interceptor.py        # gRPC auth interceptor
└── proto/
    └── auth.proto            # Auth-related proto messages (new)
```

### D18.2: API Key Format (`auth/api_key.py`)

**Key Format:**
- Prefix: `dst_` (disTensor)
- Body: 32 character base62 string (alphanumeric)
- Total length: 36 characters
- Example: `dst_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6`

**Key Types:**
| Prefix | Type | Description |
|--------|------|-------------|
| `dst_live_` | Live | Production API key |
| `dst_test_` | Test | Test/sandbox key (limited permissions) |
| `dst_dev_` | Dev | Development key (local mode only) |

**Implementation:**

```python
# distensor/auth/api_key.py
"""API key loading and validation."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from distensor.core.exceptions import AuthenticationError

API_KEY_PATTERN = re.compile(r"^dst_(live|test|dev)_[a-zA-Z0-9]{32}$")
API_KEY_ENV_VAR = "DISTENSOR_API_KEY"
CREDENTIALS_PATH = Path.home() / ".distensor" / "credentials"


@dataclass(frozen=True)
class APIKey:
    """Validated API key."""
    
    value: str
    key_type: str  # "live", "test", "dev"
    
    @classmethod
    def parse(cls, key: str) -> "APIKey":
        """Parse and validate an API key.
        
        Args:
            key: Raw API key string.
            
        Returns:
            Validated APIKey instance.
            
        Raises:
            AuthenticationError: If key format is invalid.
        """
        if not key:
            raise AuthenticationError("API key is empty")
        
        match = API_KEY_PATTERN.match(key)
        if not match:
            raise AuthenticationError(
                f"Invalid API key format. Expected: dst_<type>_<32chars>"
            )
        
        key_type = match.group(1)
        return cls(value=key, key_type=key_type)
    
    @property
    def is_live(self) -> bool:
        return self.key_type == "live"
    
    @property
    def is_test(self) -> bool:
        return self.key_type == "test"
    
    @property
    def masked(self) -> str:
        """Return masked key for logging (shows first 8, last 4 chars)."""
        return f"{self.value[:12]}...{self.value[-4:]}"


def load_api_key() -> APIKey | None:
    """Load API key from environment or credentials file.
    
    Priority:
    1. DISTENSOR_API_KEY environment variable
    2. ~/.distensor/credentials file
    
    Returns:
        Validated APIKey or None if not found.
    """
    # Try environment variable first
    env_key = os.environ.get(API_KEY_ENV_VAR)
    if env_key:
        return APIKey.parse(env_key)
    
    # Try credentials file
    if CREDENTIALS_PATH.exists():
        content = CREDENTIALS_PATH.read_text().strip()
        if content:
            return APIKey.parse(content)
    
    return None


def require_api_key() -> APIKey:
    """Load API key, raising if not found.
    
    Returns:
        Validated APIKey.
        
    Raises:
        AuthenticationError: If no API key found.
    """
    key = load_api_key()
    if key is None:
        raise AuthenticationError(
            f"No API key found. Set {API_KEY_ENV_VAR} environment variable "
            f"or create {CREDENTIALS_PATH}"
        )
    return key
```

### D18.3: Credentials Storage (`auth/credentials.py`)

**Storage Locations:**
- Primary: `~/.distensor/credentials` (single key)
- Alternative: `~/.distensor/config.toml` (multiple profiles)

**Implementation:**

```python
# distensor/auth/credentials.py
"""Credential storage management."""

import os
from dataclasses import dataclass
from pathlib import Path

DISTENSOR_DIR = Path.home() / ".distensor"
CREDENTIALS_FILE = DISTENSOR_DIR / "credentials"
CONFIG_FILE = DISTENSOR_DIR / "config.toml"


@dataclass
class CredentialStore:
    """Manage stored credentials."""
    
    @staticmethod
    def save_key(api_key: str, profile: str = "default") -> None:
        """Save API key to credentials file.
        
        Args:
            api_key: The API key to save.
            profile: Profile name (for future multi-profile support).
        """
        DISTENSOR_DIR.mkdir(parents=True, exist_ok=True)
        
        # Set restrictive permissions (owner read/write only)
        CREDENTIALS_FILE.write_text(api_key)
        CREDENTIALS_FILE.chmod(0o600)
    
    @staticmethod
    def delete_key(profile: str = "default") -> bool:
        """Delete stored credentials.
        
        Returns:
            True if credentials were deleted, False if not found.
        """
        if CREDENTIALS_FILE.exists():
            CREDENTIALS_FILE.unlink()
            return True
        return False
    
    @staticmethod
    def get_hub_endpoint() -> str | None:
        """Get stored hub endpoint.
        
        Returns:
            Hub endpoint URL or None.
        """
        endpoint_file = DISTENSOR_DIR / "hub_endpoint"
        if endpoint_file.exists():
            return endpoint_file.read_text().strip()
        return os.environ.get("DISTENSOR_HUB_ENDPOINT")
    
    @staticmethod
    def save_hub_endpoint(endpoint: str) -> None:
        """Save hub endpoint for future connections."""
        DISTENSOR_DIR.mkdir(parents=True, exist_ok=True)
        endpoint_file = DISTENSOR_DIR / "hub_endpoint"
        endpoint_file.write_text(endpoint)
```

### D18.4: gRPC Auth Interceptor (`auth/interceptor.py`)

**Client-Side Interceptor:**
Adds API key to outgoing request metadata.

**Hub-Side Interceptor:**
Validates API key on incoming requests.

```python
# distensor/auth/interceptor.py
"""gRPC authentication interceptors."""

from collections.abc import Callable
from typing import Any

import grpc

from distensor.auth.api_key import APIKey, load_api_key
from distensor.core.exceptions import AuthenticationError

AUTH_METADATA_KEY = "x-distensor-api-key"
SESSION_METADATA_KEY = "x-distensor-session-id"


class ClientAuthInterceptor(grpc.UnaryUnaryClientInterceptor):
    """Client-side interceptor that adds API key to requests."""
    
    def __init__(self, api_key: APIKey | None = None) -> None:
        self._api_key = api_key or load_api_key()
    
    def intercept_unary_unary(
        self,
        continuation: Callable,
        client_call_details: grpc.ClientCallDetails,
        request: Any,
    ) -> Any:
        """Add auth metadata to outgoing request."""
        metadata = list(client_call_details.metadata or [])
        
        if self._api_key:
            metadata.append((AUTH_METADATA_KEY, self._api_key.value))
        
        new_details = grpc.ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )
        
        return continuation(new_details, request)


class ClientStreamInterceptor(grpc.StreamUnaryClientInterceptor):
    """Client-side interceptor for streaming calls."""
    
    def __init__(self, api_key: APIKey | None = None) -> None:
        self._api_key = api_key or load_api_key()
    
    def intercept_stream_unary(
        self,
        continuation: Callable,
        client_call_details: grpc.ClientCallDetails,
        request_iterator: Any,
    ) -> Any:
        """Add auth metadata to streaming request."""
        metadata = list(client_call_details.metadata or [])
        
        if self._api_key:
            metadata.append((AUTH_METADATA_KEY, self._api_key.value))
        
        new_details = grpc.ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )
        
        return continuation(new_details, request_iterator)


# Type alias for key validator function
KeyValidator = Callable[[str], tuple[bool, str | None]]


class HubAuthInterceptor(grpc.ServerInterceptor):
    """Hub-side interceptor that validates API keys.
    
    Can be configured with different validators:
    - Local mode: Accept any key with valid format
    - Cloud mode: Validate against auth service
    """
    
    def __init__(
        self,
        validator: KeyValidator | None = None,
        skip_methods: set[str] | None = None,
    ) -> None:
        """Initialize hub auth interceptor.
        
        Args:
            validator: Function that validates API key, returns (valid, user_id).
                      If None, accepts any validly-formatted key.
            skip_methods: Set of method names to skip auth (e.g., health checks).
        """
        self._validator = validator or self._default_validator
        self._skip_methods = skip_methods or {
            "/grpc.health.v1.Health/Check",
            "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        }
    
    def _default_validator(self, key: str) -> tuple[bool, str | None]:
        """Default validator: accept any validly-formatted key."""
        try:
            parsed = APIKey.parse(key)
            return True, f"user_{parsed.key_type}"
        except AuthenticationError:
            return False, None
    
    def intercept_service(
        self,
        continuation: Callable,
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler:
        """Intercept and validate incoming requests."""
        method = handler_call_details.method
        
        # Skip auth for certain methods
        if method in self._skip_methods:
            return continuation(handler_call_details)
        
        # Extract API key from metadata
        metadata = dict(handler_call_details.invocation_metadata or [])
        api_key = metadata.get(AUTH_METADATA_KEY)
        
        if not api_key:
            return self._unauthenticated_handler("Missing API key")
        
        # Validate key
        valid, user_id = self._validator(api_key)
        if not valid:
            return self._unauthenticated_handler("Invalid API key")
        
        # Key is valid, continue to handler
        return continuation(handler_call_details)
    
    def _unauthenticated_handler(
        self, message: str
    ) -> grpc.RpcMethodHandler:
        """Return handler that rejects with UNAUTHENTICATED status."""
        def abort(request, context):
            context.abort(grpc.StatusCode.UNAUTHENTICATED, message)
        
        return grpc.unary_unary_rpc_method_handler(abort)


def create_auth_interceptors(api_key: APIKey | None = None) -> list:
    """Create client-side auth interceptors.
    
    Args:
        api_key: API key to use. If None, loads from env/file.
        
    Returns:
        List of gRPC interceptors to add to channel.
    """
    return [
        ClientAuthInterceptor(api_key),
        ClientStreamInterceptor(api_key),
    ]
```

### D18.5: Protocol Messages (`proto/auth.proto`)

```protobuf
// distensor/proto/auth.proto
syntax = "proto3";

package distensor.auth;

import "distensor/proto/common.proto";

// API key validation request (for external auth service integration)
message ValidateKeyRequest {
  distensor.common.VersionHeader version = 1;
  string api_key = 2;
  string client_version = 3;
  string client_ip = 4;
}

message ValidateKeyResponse {
  distensor.common.VersionHeader version = 1;
  bool valid = 2;
  string user_id = 3;
  string organization_id = 4;
  repeated string permissions = 5;
  int64 rate_limit_requests_per_minute = 6;
  int64 rate_limit_compute_seconds_per_hour = 7;
  distensor.common.Timestamp expires_at = 8;
  distensor.common.Error error = 9;
}

// Session establishment (optional, for stateful connections)
message CreateSessionRequest {
  distensor.common.VersionHeader version = 1;
  string api_key = 2;
  string client_version = 3;
  map<string, string> client_metadata = 4;
}

message CreateSessionResponse {
  distensor.common.VersionHeader version = 1;
  string session_id = 2;
  int64 ttl_seconds = 3;
  distensor.common.Error error = 4;
}

// Rate limiting info (returned in response headers)
message RateLimitInfo {
  int64 requests_remaining = 1;
  int64 requests_limit = 2;
  int64 reset_at_seconds = 3;
  int64 compute_seconds_remaining = 4;
  int64 compute_seconds_limit = 5;
}
```

### D18.6: Exception Types

Add to `distensor/core/exceptions.py`:

```python
class AuthenticationError(DisTensorError):
    """Raised when authentication fails."""
    pass

class AuthorizationError(DisTensorError):
    """Raised when user lacks required permissions."""
    pass

class RateLimitError(DisTensorError):
    """Raised when rate limit is exceeded."""
    
    def __init__(
        self,
        message: str,
        retry_after_seconds: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
```

### D18.7: Public API (`auth/__init__.py`)

```python
# distensor/auth/__init__.py
"""Authentication module for disTensor."""

from distensor.auth.api_key import (
    API_KEY_ENV_VAR,
    APIKey,
    load_api_key,
    require_api_key,
)
from distensor.auth.credentials import CredentialStore
from distensor.auth.interceptor import (
    ClientAuthInterceptor,
    HubAuthInterceptor,
    create_auth_interceptors,
)

__all__ = [
    "API_KEY_ENV_VAR",
    "APIKey",
    "ClientAuthInterceptor",
    "CredentialStore",
    "HubAuthInterceptor",
    "create_auth_interceptors",
    "load_api_key",
    "require_api_key",
]
```

---

## Integration Points

### With Session (`core/session.py`)

```python
# Enhanced ds.init() to load API key
def init(
    mode: Mode = Mode.LOCAL,
    api_key: str | None = None,
    hub_endpoint: str | None = None,
    seed: int | None = None,
) -> Session:
    """Initialize disTensor session.
    
    Args:
        mode: Execution mode.
        api_key: API key (optional, loaded from env if not provided).
        hub_endpoint: Hub endpoint for distributed modes.
        seed: Random seed for reproducibility.
    """
    # Load API key if not provided
    if api_key is None and mode != Mode.LOCAL:
        key = load_api_key()
        api_key = key.value if key else None
    
    # ... rest of init
```

### With Communication (`comm/grpc_client.py`)

```python
# Enhanced ClientManager to include auth interceptors
class ClientManager:
    def __init__(self, config: ClientConfig) -> None:
        # ... existing code ...
        
        # Add auth interceptors
        self._interceptors = create_auth_interceptors(config.api_key)
        
        # Create channel with interceptors
        self._channel = grpc.intercept_channel(
            grpc.insecure_channel(config.endpoint),
            *self._interceptors,
        )
```

---

## Testing Strategy

### Unit Tests

1. **API Key Parsing:**
   - Valid key formats accepted
   - Invalid formats rejected with clear error
   - Key type detection works

2. **Credential Loading:**
   - Env var takes priority over file
   - File loading works
   - Missing credentials handled gracefully

3. **Interceptors:**
   - Client interceptor adds metadata
   - Hub interceptor validates keys
   - Skip methods work correctly

### Integration Tests

1. **End-to-End Auth:**
   - Client with valid key connects to hub
   - Client with invalid key is rejected
   - Client without key is rejected (when required)

2. **Self-Hosted Mode:**
   - Hub accepts keys in local validation mode
   - Custom validators can be plugged in

---

## Success Criteria

- [ ] `load_api_key()` loads from env var or file
- [ ] `APIKey.parse()` validates format correctly
- [ ] Client interceptor adds key to all requests
- [ ] Hub interceptor validates incoming requests
- [ ] Auth errors return `UNAUTHENTICATED` gRPC status
- [ ] Rate limiting hooks are in place for platform integration
- [ ] Self-hosted mode works with local key validation

