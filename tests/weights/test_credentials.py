"""Tests for credential handling."""

from datetime import datetime, timedelta, timezone

from absl.testing import absltest

from distensor.weights.credentials import (
    CredentialBundle,
    CredentialStore,
    create_credential_bundle_for_source,
    decrypt_credentials,
    encrypt_credentials,
    generate_key_pair,
    mask_credentials,
)


class GenerateKeyPairTest(absltest.TestCase):
    """Tests for generate_key_pair function."""

    def test_generates_keys(self) -> None:
        """Test key pair generation."""
        public_key, private_key = generate_key_pair()
        self.assertEqual(len(public_key), 32)
        self.assertEqual(len(private_key), 32)

    def test_keys_are_unique(self) -> None:
        """Test each call generates unique keys."""
        pub1, priv1 = generate_key_pair()
        pub2, priv2 = generate_key_pair()
        self.assertNotEqual(pub1, pub2)
        self.assertNotEqual(priv1, priv2)


class EncryptDecryptTest(absltest.TestCase):
    """Tests for encrypt/decrypt functions."""

    def test_round_trip(self) -> None:
        """Test encryption and decryption round trip."""
        public_key, private_key = generate_key_pair()
        credentials = {"api_key": "secret123", "token": "tok456"}

        bundle = encrypt_credentials(
            credentials,
            public_key,
            provider="test",
            ttl_seconds=3600,
        )

        decrypted = decrypt_credentials(bundle, private_key)
        self.assertEqual(decrypted, credentials)

    def test_different_credentials(self) -> None:
        """Test with various credential types."""
        public_key, private_key = generate_key_pair()

        test_cases = [
            {"single": "value"},
            {"a": "1", "b": "2", "c": "3"},
            {"special": "value with spaces and !@#$%"},
            {"unicode": "日本語テスト"},
        ]

        for creds in test_cases:
            bundle = encrypt_credentials(creds, public_key, provider="test")
            decrypted = decrypt_credentials(bundle, private_key)
            self.assertEqual(decrypted, creds)

    def test_wrong_key_fails(self) -> None:
        """Test decryption with wrong key fails."""
        public_key, _private_key = generate_key_pair()
        _, wrong_private = generate_key_pair()

        bundle = encrypt_credentials({"key": "value"}, public_key)

        with self.assertRaises(ValueError):
            decrypt_credentials(bundle, wrong_private)


class CredentialBundleTest(absltest.TestCase):
    """Tests for CredentialBundle class."""

    def test_create_bundle(self) -> None:
        """Test creating credential bundle."""
        bundle = CredentialBundle(
            provider="aws",
            encrypted_data="base64data",
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            nonce="nonce123",
            key_id="key1",
        )
        self.assertEqual(bundle.provider, "aws")
        self.assertFalse(bundle.is_expired)

    def test_is_expired(self) -> None:
        """Test expiration checking."""
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        bundle = CredentialBundle(
            provider="test",
            encrypted_data="data",
            expires_at=past,
        )
        self.assertTrue(bundle.is_expired)

        future = datetime.now(timezone.utc) + timedelta(hours=1)
        bundle_future = CredentialBundle(
            provider="test",
            encrypted_data="data",
            expires_at=future,
        )
        self.assertFalse(bundle_future.is_expired)

    def test_no_expiration(self) -> None:
        """Test bundle without expiration."""
        bundle = CredentialBundle(
            provider="test",
            encrypted_data="data",
            expires_at=None,
        )
        self.assertFalse(bundle.is_expired)

    def test_to_dict_from_dict(self) -> None:
        """Test round-trip serialization."""
        bundle = CredentialBundle(
            provider="gcp",
            encrypted_data="encrypted",
            expires_at=datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
            nonce="n",
            key_id="k",
        )

        d = bundle.to_dict()
        restored = CredentialBundle.from_dict(d)

        self.assertEqual(restored.provider, "gcp")
        self.assertEqual(restored.encrypted_data, "encrypted")
        self.assertEqual(restored.expires_at.year, 2025)

    def test_from_dict_no_expiration(self) -> None:
        """Test deserialization without expiration."""
        d = {
            "provider": "test",
            "encrypted_data": "data",
            "expires_at": None,
        }
        bundle = CredentialBundle.from_dict(d)
        self.assertIsNone(bundle.expires_at)


class DecryptExpiredTest(absltest.TestCase):
    """Tests for expired credential handling."""

    def test_decrypt_expired_fails(self) -> None:
        """Test decrypting expired credentials fails."""
        public_key, private_key = generate_key_pair()
        bundle = encrypt_credentials(
            {"key": "value"},
            public_key,
            ttl_seconds=-1,  # Already expired
        )

        with self.assertRaises(ValueError) as ctx:
            decrypt_credentials(bundle, private_key)
        self.assertIn("expired", str(ctx.exception))


class CredentialStoreTest(absltest.TestCase):
    """Tests for CredentialStore class."""

    def test_initialize_keys(self) -> None:
        """Test key initialization."""
        store = CredentialStore()
        self.assertIsNone(store.public_key)

        public_key = store.initialize_keys()
        self.assertIsNotNone(public_key)
        self.assertEqual(store.public_key, public_key)

    def test_store_and_get(self) -> None:
        """Test storing and retrieving credentials."""
        store = CredentialStore()
        public_key = store.initialize_keys()

        bundle = encrypt_credentials(
            {"api_key": "secret"},
            public_key,
            provider="aws",
        )

        store.store_bundle(bundle)
        creds = store.get_credentials("aws")

        self.assertIsNotNone(creds)
        self.assertEqual(creds["api_key"], "secret")

    def test_get_missing_provider(self) -> None:
        """Test getting credentials for missing provider."""
        store = CredentialStore()
        store.initialize_keys()

        creds = store.get_credentials("nonexistent")
        self.assertIsNone(creds)

    def test_get_without_keys(self) -> None:
        """Test getting credentials without initialized keys."""
        store = CredentialStore()
        bundle = CredentialBundle(provider="test", encrypted_data="data")
        store.store_bundle(bundle)

        creds = store.get_credentials("test")
        self.assertIsNone(creds)

    def test_remove_bundle(self) -> None:
        """Test removing a bundle."""
        store = CredentialStore()
        public_key = store.initialize_keys()

        bundle = encrypt_credentials({"k": "v"}, public_key, provider="test")
        store.store_bundle(bundle)

        result = store.remove_bundle("test")
        self.assertTrue(result)

        result = store.remove_bundle("test")
        self.assertFalse(result)

    def test_clear(self) -> None:
        """Test clearing all bundles."""
        store = CredentialStore()
        public_key = store.initialize_keys()

        for i in range(3):
            bundle = encrypt_credentials({"k": str(i)}, public_key, provider=f"p{i}")
            store.store_bundle(bundle)

        self.assertEqual(len(store.providers), 3)

        store.clear()
        self.assertEqual(len(store.providers), 0)

    def test_providers_property(self) -> None:
        """Test listing providers."""
        store = CredentialStore()
        public_key = store.initialize_keys()

        for provider in ["aws", "gcp", "hf"]:
            bundle = encrypt_credentials({"k": "v"}, public_key, provider=provider)
            store.store_bundle(bundle)

        providers = store.providers
        self.assertIn("aws", providers)
        self.assertIn("gcp", providers)
        self.assertIn("hf", providers)


class CreateBundleForSourceTest(absltest.TestCase):
    """Tests for create_credential_bundle_for_source function."""

    def test_create_from_credentials(self) -> None:
        """Test creating bundle from source credentials."""
        public_key, private_key = generate_key_pair()

        bundle = create_credential_bundle_for_source(
            {"token": "abc123"},
            public_key,
            provider="huggingface",
        )

        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.provider, "huggingface")

        decrypted = decrypt_credentials(bundle, private_key)
        self.assertEqual(decrypted["token"], "abc123")

    def test_none_credentials(self) -> None:
        """Test with None credentials."""
        public_key, _ = generate_key_pair()
        bundle = create_credential_bundle_for_source(None, public_key, "test")
        self.assertIsNone(bundle)

    def test_empty_credentials(self) -> None:
        """Test with empty credentials."""
        public_key, _ = generate_key_pair()
        bundle = create_credential_bundle_for_source({}, public_key, "test")
        self.assertIsNone(bundle)


class MaskCredentialsTest(absltest.TestCase):
    """Tests for mask_credentials function."""

    def test_mask_long_values(self) -> None:
        """Test masking long credential values."""
        creds = {"api_key": "super_secret_key_123"}
        masked = mask_credentials(creds)
        self.assertEqual(masked["api_key"], "su***")

    def test_mask_short_values(self) -> None:
        """Test masking short values."""
        creds = {"short": "ab"}
        masked = mask_credentials(creds)
        self.assertEqual(masked["short"], "***")

    def test_mask_multiple(self) -> None:
        """Test masking multiple credentials."""
        creds = {
            "token": "long_token_value",
            "secret": "x",
            "key": "abc",
        }
        masked = mask_credentials(creds)
        self.assertEqual(masked["token"], "lo***")
        self.assertEqual(masked["secret"], "***")
        self.assertEqual(masked["key"], "ab***")


if __name__ == "__main__":
    absltest.main()

