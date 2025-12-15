"""Tests for message utilities."""

from absl.testing import absltest

from distensor.comm.messages import (
    PROTOCOL_VERSION,
    encode_version,
    is_compatible,
    parse_version,
)


class VersionEncodingTest(absltest.TestCase):
    def test_current_version(self) -> None:
        major, minor = parse_version(PROTOCOL_VERSION)
        self.assertEqual(major, 1)
        self.assertEqual(minor, 0)

    def test_encode_decode_roundtrip(self) -> None:
        for major in [0, 1, 10, 255]:
            for minor in [0, 1, 10, 255]:
                encoded = encode_version(major, minor)
                decoded = parse_version(encoded)
                self.assertEqual(decoded, (major, minor))

    def test_encode_version_format(self) -> None:
        encoded = encode_version(1, 0)
        self.assertEqual(encoded, 0x00010000)

        encoded = encode_version(2, 5)
        self.assertEqual(encoded, 0x00020005)

    def test_parse_version(self) -> None:
        major, minor = parse_version(0x00010000)
        self.assertEqual(major, 1)
        self.assertEqual(minor, 0)

        major, minor = parse_version(0x00030007)
        self.assertEqual(major, 3)
        self.assertEqual(minor, 7)


class VersionCompatibilityTest(absltest.TestCase):
    def test_same_version_compatible(self) -> None:
        v = encode_version(1, 0)
        self.assertTrue(is_compatible(v, v))

    def test_same_major_lower_minor_compatible(self) -> None:
        client = encode_version(1, 0)
        server = encode_version(1, 5)
        self.assertTrue(is_compatible(client, server))

    def test_same_major_higher_minor_incompatible(self) -> None:
        client = encode_version(1, 5)
        server = encode_version(1, 0)
        self.assertFalse(is_compatible(client, server))

    def test_different_major_incompatible(self) -> None:
        client = encode_version(1, 0)
        server = encode_version(2, 0)
        self.assertFalse(is_compatible(client, server))

        client = encode_version(2, 0)
        server = encode_version(1, 0)
        self.assertFalse(is_compatible(client, server))


if __name__ == "__main__":
    absltest.main()
