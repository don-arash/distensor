"""Cloud configuration management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class CloudConfig:
    """Configuration for the disTensor cloud control plane.

    Attributes:
        database_url: PostgreSQL connection URL.
        redis_url: Redis connection URL.
        environment: Deployment environment.
        api_host: HTTP API host address.
        api_port: HTTP API port.
        grpc_host: gRPC hub host address.
        grpc_port: gRPC hub port.
        advertised_hub_endpoint: Hub endpoint baked into provider
            installer output. Set when the hub is reachable at a
            different host/port than the HTTP API.
        enforce_version_match: Require exact distensor version match.
        enforce_protocol_version: Require protocol version compatibility.
        heartbeat_ttl_seconds: TTL for worker heartbeats in Redis.
        lease_default_ttl_seconds: Default allocation lease TTL.
        api_key_hash_rounds: bcrypt hash rounds for API keys.

    Example:
        >>> from distensor.cloud import CloudConfig
        >>> config = CloudConfig(environment="dev", api_port=8000)
        >>> config.api_port
        8000
    """

    # Database connections
    database_url: str = "postgresql://distensor:distensor@localhost:5432/distensor"
    redis_url: str = "redis://localhost:6379/0"
    # Environment
    environment: Literal["dev", "staging", "prod"] = "dev"

    # API configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    grpc_host: str = "0.0.0.0"
    grpc_port: int = 50051

    # Hub endpoint advertised to provider installers. Set this when the
    # gRPC hub is reachable at a different hostname/port than the HTTP
    # API (e.g. Railway with a separate TCP proxy). Format "host:port".
    # Leave empty to fall back to the API hostname + grpc_port.
    advertised_hub_endpoint: str = ""

    # Version enforcement
    enforce_version_match: bool = True
    enforce_protocol_version: bool = True

    # TTLs and timeouts
    heartbeat_ttl_seconds: int = 30
    lease_default_ttl_seconds: int = 3600  # 1 hour
    api_key_hash_rounds: int = 12

    # Google OAuth
    google_client_id: str = ""
    google_client_secret: str = ""
    oauth_redirect_uri: str = "http://localhost:5173/login/callback"

    # JWT session tokens (for OAuth-authenticated web sessions)
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expiry_seconds: int = 86400  # 24 hours


@dataclass
class CloudConfigBuilder:
    """Builder for CloudConfig with environment variable support.

    Example:
        >>> from distensor.cloud.config import CloudConfigBuilder
        >>> builder = CloudConfigBuilder().database_url(
        ...     "postgresql://user:pass@localhost:5432/distensor"
        ... )
        >>> config = builder.redis_url("redis://localhost:6379/0").build()
        >>> config.redis_url
        'redis://localhost:6379/0'
    """

    _config: dict = field(default_factory=dict)

    def database_url(self, url: str) -> CloudConfigBuilder:
        """Set the database URL.

        Example:
            >>> from distensor.cloud.config import CloudConfigBuilder
            >>> builder = CloudConfigBuilder().database_url(
            ...     "postgresql://user:pass@localhost:5432/distensor"
            ... )
            >>> builder.build().database_url
            'postgresql://user:pass@localhost:5432/distensor'
        """
        self._config["database_url"] = url
        return self

    def redis_url(self, url: str) -> CloudConfigBuilder:
        """Set the Redis URL.

        Example:
            >>> from distensor.cloud.config import CloudConfigBuilder
            >>> builder = CloudConfigBuilder().redis_url("redis://localhost:6379/0")
            >>> builder.build().redis_url
            'redis://localhost:6379/0'
        """
        self._config["redis_url"] = url
        return self

    def environment(self, env: Literal["dev", "staging", "prod"]) -> CloudConfigBuilder:
        """Set the environment.

        Example:
            >>> from distensor.cloud.config import CloudConfigBuilder
            >>> builder = CloudConfigBuilder().environment("prod")
            >>> builder.build().environment
            'prod'
        """
        self._config["environment"] = env
        return self

    def build(self) -> CloudConfig:
        """Build the configuration.

        Example:
            >>> from distensor.cloud.config import CloudConfigBuilder
            >>> config = CloudConfigBuilder().build()
            >>> config.api_port
            8000
        """
        return CloudConfig(**self._config)

    @classmethod
    def from_env(cls) -> CloudConfig:
        """Load configuration from environment variables.

        Supports loading from a .env file if python-dotenv is installed.
        Environment variable names match those in env.example.

        Example:
            >>> from distensor.cloud.config import CloudConfigBuilder
            >>> config = CloudConfigBuilder.from_env()
            >>> isinstance(config.api_port, int)
            True
        """
        import os

        # Try to load from .env file if python-dotenv is available
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        config: dict = {}

        # String environment variables
        str_mapping = {
            "DATABASE_URL": "database_url",
            "REDIS_URL": "redis_url",
            "DISTENSOR_ENV": "environment",
            "API_HOST": "api_host",
            "GRPC_HOST": "grpc_host",
            "GOOGLE_CLIENT_ID": "google_client_id",
            "GOOGLE_CLIENT_SECRET": "google_client_secret",
            "OAUTH_REDIRECT_URI": "oauth_redirect_uri",
            "JWT_SECRET": "jwt_secret",
            "JWT_ALGORITHM": "jwt_algorithm",
            "ADVERTISED_HUB_ENDPOINT": "advertised_hub_endpoint",
        }

        # Integer environment variables
        int_mapping = {
            "API_PORT": "api_port",
            "GRPC_PORT": "grpc_port",
            "HEARTBEAT_TTL_SECONDS": "heartbeat_ttl_seconds",
            "LEASE_DEFAULT_TTL_SECONDS": "lease_default_ttl_seconds",
            "API_KEY_HASH_ROUNDS": "api_key_hash_rounds",
            "JWT_EXPIRY_SECONDS": "jwt_expiry_seconds",
        }

        # Boolean environment variables
        bool_mapping = {
            "ENFORCE_VERSION_MATCH": "enforce_version_match",
            "ENFORCE_PROTOCOL_VERSION": "enforce_protocol_version",
        }

        for env_var, config_key in str_mapping.items():
            value = os.environ.get(env_var)
            if value is not None:
                config[config_key] = value

        for env_var, config_key in int_mapping.items():
            value = os.environ.get(env_var)
            if value is not None:
                config[config_key] = int(value)

        for env_var, config_key in bool_mapping.items():
            value = os.environ.get(env_var)
            if value is not None:
                config[config_key] = value.lower() in ("true", "1", "yes")

        # Normalize environment aliases. The code's enum is dev|staging|prod,
        # but Railway templates and humans commonly use production|development|
        # local. Map them once here so a wrong value can't silently cascade
        # into "/docs exposed in prod" or "/auth/register gated in dev".
        if "environment" in config:
            alias = {
                "production": "prod",
                "prd": "prod",
                "development": "dev",
                "local": "dev",
                "stg": "staging",
            }
            normalized = alias.get(config["environment"].lower(), config["environment"].lower())
            if normalized not in ("dev", "staging", "prod"):
                raise ValueError(
                    f"DISTENSOR_ENV={config['environment']!r} is not one of "
                    f"dev|staging|prod (or aliases: production, development, local, stg)"
                )
            config["environment"] = normalized

        return CloudConfig(**config)
