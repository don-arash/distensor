# Authentication Module (`distensor.auth`)

API key validation, credential storage, and gRPC interceptors for authenticating requests to the disTensor hub.

## Overview

The authentication system secures communication between Clients/Nodes and the Hub. It uses Bearer token authentication via gRPC metadata.

```mermaid
flowchart TD
    A[Client/Node]
    B[ClientInterceptor (adds API key)]
    C[Hub]
    D[HubAuthInterceptor (validates key)]
    E[Service]

    A --> B --> C
    C --> D --> E
```
/* AUTHENTICATION FLOW */

## Production Implications

### 🔒 Security & TLS
**CRITICAL:** The API key is sent in the gRPC metadata header (`x-distensor-api-key`). You **MUST** use TLS in production to prevent the key from being intercepted in plain text.
- **Development:** `insecure=True` is acceptable for local testing.
- **Production:** Configure `HubConfig` and `NodeConfig` with `tls_config` to enable SSL/TLS.

### 🛡️ Scope of Authentication
The current authentication implementation protects the **Hub's public API**.

| Path | Authenticated? | Mechanism |
|------|---------------|-----------|
| **Client ➔ Hub** | ✅ Yes | API Key (Metadata) |
| **Node ➔ Hub** | ✅ Yes | API Key (Metadata) |
| **Hub ➔ Node** | ⚠️ No | Trusted Network / VPC |
| **Node ➔ Node** | ⚠️ No | Trusted Network / VPC |

*Implication:* Nodes should be deployed within a private trusted network (VPC). The Hub acts as the gateway and must be reachable by clients, thus requiring strong authentication.

### 🚦 Rate Limiting
The `RateLimitError` and protocol messages (`auth.proto`) define the interface for rate limiting.
- **Default:** No internal rate limiting is applied by the default `HubAuthInterceptor`.
- **Production:** Rate limiting is expected to be enforced by an external auth service or proxy (e.g., Envoy, Nginx) or by a custom `validator` injected into `HubAuthInterceptor`.

## API Key Format

disTensor accepts two key formats. New keys are issued in the **v2**
format by the cloud auth service; the **legacy** format is kept
working so existing credential files and docs don't break during the
transition.

### v2 format (current)

| Prefix | Owner type | Description |
|--------|------------|-------------|
| `dt_u_` | user       | Trainer key — submit and monitor training jobs |
| `dt_p_` | provider   | Provider key — contribute compute to the mesh |

**Format:** `dt_<owner>_<32 base64url chars>`

```
dt_u_ABC-def_ghi-JKL_mno-PQR_stu-VWX_yz01
└───┘ └──────────────────────────────────┘
prefix      32-char base64url body
```

Parsed keys expose `format == "v2"`, `key_type ∈ {"user", "provider"}`,
`owner_type`, and the `is_user` / `is_provider` predicates.

### Legacy format (still accepted)

| Prefix | Environment | Description |
|--------|-------------|-------------|
| `dst_live_` | live | Production API key |
| `dst_test_` | test | Test/sandbox key |
| `dst_dev_`  | dev  | Development key (local mode only) |

**Format:** `dst_<env>_<32 alphanumeric chars>`

```
dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6
└──────┘ └──────────────────────────────┘
 prefix       32-char base62 body
```

Parsed legacy keys expose `format == "legacy"`, `key_type ∈ {"live",
"test", "dev"}`, and the `is_live` / `is_test` / `is_dev` predicates.
`owner_type` is `None` because legacy keys don't encode the owner
type.

## Modules

| Module | Purpose |
|--------|---------|
| `api_key.py` | API key parsing, validation, and loading |
| `credentials.py` | Credential and endpoint storage management |
| `interceptor.py` | gRPC client and server auth interceptors |

---

## Usage

### Loading API Keys

Keys are loaded in priority order:
1. Explicit argument
2. `DISTENSOR_API_KEY` environment variable
3. `~/.distensor/credentials` file

```python
from distensor.auth import load_api_key, require_api_key, APIKey

# Optional loading (returns None if not found)
key = load_api_key()
if key:
    print(f"Loaded {key.key_type} key: {key.masked}")

# Required loading (raises AuthenticationError if not found)
key = require_api_key()
print(f"Using {key.key_type} key")

# Parse a v2 key (current format — issued by the cloud auth service)
key = APIKey.parse("dt_u_abcdefghijklmnopqrstuvwxyz012345")
print(f"Format: {key.format}")          # "v2"
print(f"Type: {key.key_type}")           # "user"
print(f"Owner type: {key.owner_type}")   # "user"
print(f"Is user key: {key.is_user}")     # True
print(f"Masked: {key.masked}")           # "dt_u_abcdefgh...2345"

# Parse a legacy key (still accepted during the v1 -> v2 transition)
legacy = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
print(f"Format: {legacy.format}")       # "legacy"
print(f"Type: {legacy.key_type}")        # "live"
print(f"Is live: {legacy.is_live}")      # True
print(f"Is user: {legacy.is_user}")      # False — legacy keys have no owner type
```

### Managing Credentials

```python
from distensor.auth import CredentialStore

# Save API key (creates ~/.distensor/credentials with 0600 permissions)
CredentialStore.save_key("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")

# Check if key is stored
if CredentialStore.has_key():
    print("Credentials found")

# Delete stored key
CredentialStore.delete_key()

# Hub endpoint management
CredentialStore.save_hub_endpoint("https://api.distensor.dev:443")
endpoint = CredentialStore.get_hub_endpoint()
CredentialStore.delete_hub_endpoint()
```

### Client-Side Interceptors

Automatically add API key to all outgoing gRPC requests:

```python
import grpc
from distensor.auth import create_auth_interceptors, APIKey

# Load key and create interceptors
key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
interceptors = create_auth_interceptors(api_key=key)

# Create intercepted channel
# WARNING: Use secure channel in production!
channel = grpc.insecure_channel("localhost:50051")
channel = grpc.intercept_channel(channel, *interceptors)

# All calls now include the API key in metadata
stub = MyServiceStub(channel)
response = stub.SomeMethod(request)  # API key automatically added
```

**Interceptor Types:**

| Interceptor | Call Type |
|-------------|-----------|
| `ClientAuthInterceptor` | Unary-Unary |
| `ClientStreamUnaryInterceptor` | Stream-Unary |
| `ClientUnaryStreamInterceptor` | Unary-Stream |
| `ClientStreamStreamInterceptor` | Stream-Stream (bidirectional) |

### Server-Side Interceptor

Validate API keys on incoming requests:

```python
import grpc
from distensor.auth import HubAuthInterceptor

# Default validator (accepts any validly-formatted key)
interceptor = HubAuthInterceptor()

# Custom validator (e.g., check against database)
def validate_against_db(api_key: str) -> tuple[bool, str | None]:
    user = db.lookup_key(api_key)
    if user:
        return True, user.id
    return False, None

interceptor = HubAuthInterceptor(validator=validate_against_db)

# Skip auth for certain methods (health checks are skipped by default)
interceptor = HubAuthInterceptor(
    skip_methods={
        "/grpc.health.v1.Health/Check",
        "/myservice.PublicMethod",
    }
)

# Add to server
server = grpc.server(
    futures.ThreadPoolExecutor(max_workers=10),
    interceptors=[interceptor],
)
```

**Default Skip Methods:**
- `/grpc.health.v1.Health/Check`
- `/grpc.health.v1.Health/Watch`
- `/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo`

---

## Credential Storage Locations

| Item | Environment Variable | File |
|------|---------------------|------|
| API Key | `DISTENSOR_API_KEY` | `~/.distensor/credentials` |
| Hub Endpoint | `DISTENSOR_HUB_ENDPOINT` | `~/.distensor/hub_endpoint` |

**File Permissions:** Credentials file is created with `0600` (owner read/write only).

---

## gRPC Metadata

The auth module uses these metadata keys:

| Key | Description |
|-----|-------------|
| `x-distensor-api-key` | API key for authentication |
| `x-distensor-session-id` | Optional session ID for stateful connections |

---

## Protocol Messages (`auth.proto`)

For external auth service integration:

```protobuf
// Validate an API key
message ValidateKeyRequest {
  string api_key = 2;
  string client_version = 3;
  string client_ip = 4;
}

message ValidateKeyResponse {
  bool valid = 2;
  string user_id = 3;
  string organization_id = 4;
  repeated string permissions = 5;
  int64 rate_limit_requests_per_minute = 6;
  int64 rate_limit_compute_seconds_per_hour = 7;
}

// Session management
message CreateSessionRequest { ... }
message CreateSessionResponse { ... }
message RefreshSessionRequest { ... }
message RefreshSessionResponse { ... }

// Rate limit info (returned in response metadata)
message RateLimitInfo {
  int64 requests_remaining = 1;
  int64 requests_limit = 2;
  int64 reset_at_seconds = 3;
  int64 compute_seconds_remaining = 4;
  int64 compute_seconds_limit = 5;
}

service AuthService {
  rpc ValidateKey(ValidateKeyRequest) returns (ValidateKeyResponse);
  rpc CreateSession(CreateSessionRequest) returns (CreateSessionResponse);
  rpc RefreshSession(RefreshSessionRequest) returns (RefreshSessionResponse);
}
```

---

## Error Handling

```python
from distensor.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    RateLimitError,
)

try:
    key = require_api_key()
except AuthenticationError as e:
    print(f"Auth failed: {e.message}")

# Rate limit error includes retry info
try:
    response = client.some_method(request)
except RateLimitError as e:
    print(f"Rate limited: {e.message}")
    if e.retry_after_seconds:
        time.sleep(e.retry_after_seconds)
```

| Exception | Raised When |
|-----------|-------------|
| `AuthenticationError` | Invalid/missing API key |
| `AuthorizationError` | Valid key but lacks permission |
| `RateLimitError` | Rate limit exceeded (if enforced by external service) |

---

## Integration with Session

```python
import distensor as ds
from distensor.core.modes import Mode

# API key is loaded automatically for distributed modes
session = ds.init(
    mode=Mode.PRODUCTION,
    hub_endpoint="api.distensor.dev:443",
    # api_key="..."  # Optional: explicitly provide key
)
```

---

## Testing

```bash
# Run auth module tests
uv run python -m unittest discover -t . -s tests/auth -p 'test_*.py' -v
```

---

## File Reference

| Component | File | Key Exports |
|-----------|------|-------------|
| API Key | `api_key.py` | `APIKey`, `load_api_key()`, `require_api_key()` |
| Credentials | `credentials.py` | `CredentialStore` |
| Interceptors | `interceptor.py` | `ClientAuthInterceptor`, `HubAuthInterceptor`, `create_auth_interceptors()` |
| Exceptions | `../core/exceptions.py` | `AuthenticationError`, `AuthorizationError`, `RateLimitError` |
| Protocol | `../proto/auth.proto` | `ValidateKeyRequest`, `CreateSessionRequest`, etc. |
