"""Import the public source or authenticate and load its encrypted counterpart."""
import base64
import hashlib
import json
import os
from pathlib import Path
import types

ROOT = Path(__file__).resolve().parent
AAD = b'ITNet-network-source-v1'


def load_networks(key_file=None):
    if (ROOT / 'networks.py').is_file():
        if key_file is not None:
            raise ValueError('The public network does not use a key')
        from . import networks
        return networks

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    encoded = (Path(key_file).read_text(encoding='ascii').strip() if key_file
               else os.environ.get('ITNET_NETWORK_KEY', '').strip())
    if not encoded:
        raise ValueError('Supply --key-file or set ITNET_NETWORK_KEY for this encrypted package')
    key = base64.b64decode(encoded, validate=True)
    if len(key) != 32:
        raise ValueError('Expected a base64-encoded 256-bit key')
    encrypted = ROOT / 'networks.py.enc'
    payload = encrypted.read_bytes()
    plain = AESGCM(key).decrypt(payload[:12], payload[12:], AAD)
    metadata = json.loads((ROOT / 'networks.encryption.json').read_text(encoding='utf-8'))
    if hashlib.sha256(plain).hexdigest() != metadata['source_sha256']:
        raise ValueError('Unexpected network source hash')
    module = types.ModuleType('itnet._decrypted_networks')
    module.__file__ = str(encrypted)
    exec(compile(plain, str(encrypted), 'exec'), module.__dict__)
    return module
