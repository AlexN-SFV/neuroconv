"""
Passwords for MEF 3.0 sessions whose metadata is encrypted.

meflib encrypts section 2 of a metadata file (the channel's technical fields: sampling rate, units conversion
factor, descriptions) and section 3 (the recording time offset, the time zone, and the subject's identity) with
AES-128 in ECB mode, each section at the level its encryption byte gives: level 1 with the level 1 password,
level 2 with the level 2 password. Everything here follows meflib (``meflib.c`` in pymef 1.4.8):

* ``check_password``: a password has 1 to 15 characters (``MAX_PASSWORD_CHARACTERS``); the 16th key byte is
  always the terminating zero.
* ``extract_terminal_password_bytes``: a password is the low byte of each character's Unicode code point
  (``UTF8_nextchar(...) & 0xFF``; ``ß``, U+00DF, gives 0xDF, not the 0x9F that ends its UTF-8 encoding), padded
  with zero bytes to 16. Those bytes are the AES key.
* ``process_password_data`` and ``check_password``: the universal header holds two validation fields.
  ``level_1_password_validation_field`` is the first 16 bytes of the SHA-256 of the level 1 password, and
  ``level_2_password_validation_field`` is the first 16 bytes of the SHA-256 of the level 2 password, XORed
  with the level 1 password. So a level 2 password also yields the level 1 password, and opens both levels.

A level 1 password given on its own opens level 1 here. meflib's own reader, given an unspecified password that
validates at level 1, fills only its level 2 key and decrypts a level 1 section with a zeroed key; this follows
what its writer does instead, which is what the files need.

The passwords are held only as long as the objects that are given them; they never appear in a ``repr``, a
message or a warning.
"""

import hashlib
from dataclasses import dataclass, field

PASSWORD_BYTES = 16
MAX_PASSWORD_CHARACTERS = PASSWORD_BYTES - 1
AES_BLOCK_BYTES = 16
# UNIVERSAL_HEADER_LEVEL_1_PASSWORD_VALIDATION_FIELD_OFFSET and _LEVEL_2_.
_LEVEL_1_VALIDATION_FIELD = slice(868, 884)
_LEVEL_2_VALIDATION_FIELD = slice(884, 900)


def password_bytes(password: str) -> bytes:
    """meflib's ``extract_terminal_password_bytes``: the AES key a password of at most 15 characters stands for."""
    if len(password) > MAX_PASSWORD_CHARACTERS:
        raise ValueError(f"A MEF 3 password has at most {MAX_PASSWORD_CHARACTERS} characters.")
    return bytes(ord(character) & 0xFF for character in password).ljust(PASSWORD_BYTES, b"\0")


def _sha256_16(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()[:PASSWORD_BYTES]


def _xor(first: bytes, second: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(first, second))


def _level_1_key_if_level_1(key: bytes, universal_header: bytes) -> bytes | None:
    return key if _sha256_16(key) == universal_header[_LEVEL_1_VALIDATION_FIELD] else None


def _level_1_key_if_level_2(key: bytes, universal_header: bytes) -> bytes | None:
    """The level 1 password a level 2 password unlocks, or None when ``key`` is not the level 2 password."""
    level_1_key = _xor(_sha256_16(key), universal_header[_LEVEL_2_VALIDATION_FIELD])
    return level_1_key if _sha256_16(level_1_key) == universal_header[_LEVEL_1_VALIDATION_FIELD] else None


def level_1_validation_is_unset(universal_header: bytes) -> bool:
    """
    Whether a universal header's level 1 password validation field is all zero, in which case no password can
    open the file at *either* level.

    Both opening paths above validate against this field: a level 1 password is kept only when ``_sha256_16`` of
    it equals the field (:func:`_level_1_key_if_level_1`), and a level 2 password only when ``_sha256_16`` of the
    level 1 key it unlocks does (:func:`_level_1_key_if_level_2`). A SHA-256 digest is never all zero, so a
    zero field matches nothing. meflib leaves the field zero when a section is flagged encrypted but no password
    was set: ``initialize_metadata`` flags section 2 and 3 encrypted (``+1``/``+2``) by default, ``encrypt_metadata``
    only encrypts a section whose level is *negative*, and ``process_password_data`` writes the validation fields
    only when a password is given, so a writer that fills the sections and writes with no password leaves the
    positive flags over clear sections and zero validation fields. A non-zero field means a password was set,
    which this does not try to match.
    """
    return not any(universal_header[_LEVEL_1_VALIDATION_FIELD])


def level_2_validation_is_unset(universal_header: bytes) -> bool:
    """
    Whether a universal header's level 2 password validation field is all zero while its level 1 field is set, in
    which case a section declared at level 2 cannot be opened by any password.

    A level 2 password is kept only when ``_sha256_16`` of the level 1 key it unlocks equals the level 1 field
    (:func:`_level_1_key_if_level_2`); with a zero level 2 field that key is ``_sha256_16(password)`` itself, so
    opening would need a password whose double ``_sha256_16`` equals the (set) level 1 field -- a preimage of the
    level 1 key under SHA-256, which nobody has. meflib leaves the level 2 field zero when a level 1 password is
    set but no level 2 one (it is written only inside ``process_password_data``'s level 2 branch), while
    ``initialize_metadata`` still flags section 3 at level 2 by default. Check this only for a file whose level 1
    field is set; a zero level 1 field is already unopenable by :func:`level_1_validation_is_unset`.
    """
    return not any(universal_header[_LEVEL_2_VALIDATION_FIELD])


def aes_ecb_decrypt(key: bytes, data: bytes) -> bytes:
    """meflib's ``AES_decrypt``, one 16-byte block at a time, over a whole number of blocks."""
    if len(data) % AES_BLOCK_BYTES:
        raise ValueError(f"AES-ECB decrypts whole 16-byte blocks; got {len(data)} bytes.")
    try:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    except ImportError:
        raise ImportError(
            "Reading an encrypted MEF 3 session needs the 'cryptography' package. Install it with "
            'pip install "neuroconv[mef]".'
        ) from None
    decryptor = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
    return decryptor.update(data) + decryptor.finalize()


def aes_ecb_encrypt(key: bytes, data: bytes) -> bytes:
    """meflib's ``AES_encrypt``; neuroconv only decrypts, but the tests build encrypted sessions with it."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    return encryptor.update(data) + encryptor.finalize()


@dataclass(frozen=True)
class MEF3Passwords:
    """
    The password, or the level 1 and level 2 passwords, of a MEF 3 session.

    Give either ``password``, whose level is found from each file's validation fields, or one or both of
    ``level_1_password`` and ``level_2_password``, each checked at its own level. The values are left out of
    the ``repr``.
    """

    password: str | None = field(default=None, repr=False)
    level_1_password: str | None = field(default=None, repr=False)
    level_2_password: str | None = field(default=None, repr=False)

    def __post_init__(self):
        given = [value for value in (self.password, self.level_1_password, self.level_2_password) if value is not None]
        if not given:
            raise ValueError("MEF3Passwords needs a password, or a level 1 or level 2 password.")
        if self.password is not None and (self.level_1_password is not None or self.level_2_password is not None):
            raise ValueError(
                "Give a MEF 3 password either as password, whose level is found from the files, or as "
                "level_1_password and level_2_password, not both ways."
            )
        for name in ("password", "level_1_password", "level_2_password"):
            value = getattr(self, name)
            if value is None:
                continue
            # The value itself is never shown.
            if not isinstance(value, str) or not value:
                raise ValueError(f"The MEF 3 {name} must be a non-empty string.")
            if len(value) > MAX_PASSWORD_CHARACTERS:
                raise ValueError(
                    f"The MEF 3 {name} is longer than {MAX_PASSWORD_CHARACTERS} characters, the most meflib allows "
                    "(its 16th key byte is always zero), so no MEF 3 file can have been written with it."
                )

    @classmethod
    def from_arguments(
        cls,
        password: str | None = None,
        level_1_password: str | None = None,
        level_2_password: str | None = None,
    ) -> "MEF3Passwords | None":
        """The passwords, or None when none is given."""
        if password is None and level_1_password is None and level_2_password is None:
            return None
        return cls(password=password, level_1_password=level_1_password, level_2_password=level_2_password)

    def keys(self, universal_header: bytes, path, levels_needed: set[int]) -> dict[int, bytes]:
        """
        The AES key of each level in ``levels_needed`` (1 and/or 2), checked against the file's validation fields.

        Raises a ValueError naming the file and the level that failed, never the password.
        """
        keys = {}
        if self.password is not None:
            key = password_bytes(self.password)
            level_1_key = _level_1_key_if_level_1(key, universal_header)
            if level_1_key is not None:
                keys[1] = level_1_key
            else:
                level_1_key = _level_1_key_if_level_2(key, universal_header)
                if level_1_key is None:
                    raise ValueError(
                        f"The MEF 3 password does not open '{path}': it matches neither the file's level 1 nor its "
                        f"level 2 password validation field, and the file is encrypted at level "
                        f"{' and '.join(str(level) for level in sorted(levels_needed))}."
                    )
                keys[1], keys[2] = level_1_key, key
        else:
            if self.level_1_password is not None:
                level_1_key = _level_1_key_if_level_1(password_bytes(self.level_1_password), universal_header)
                if level_1_key is None:
                    raise ValueError(
                        f"The MEF 3 level 1 password does not match the level 1 password validation field of '{path}'."
                    )
                keys[1] = level_1_key
            if self.level_2_password is not None:
                key = password_bytes(self.level_2_password)
                level_1_key = _level_1_key_if_level_2(key, universal_header)
                if level_1_key is None:
                    raise ValueError(
                        f"The MEF 3 level 2 password does not match the level 2 password validation field of '{path}'."
                    )
                keys[2] = key
                keys.setdefault(1, level_1_key)

        missing = sorted(levels_needed - set(keys))
        if missing:
            raise ValueError(
                f"'{path}' is encrypted at level {missing[0]}, and the MEF 3 password given is only good for level "
                f"{max(keys)}. Give its level {missing[0]} password."
            )
        return {level: keys[level] for level in levels_needed}
