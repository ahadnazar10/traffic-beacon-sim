

from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import json
import base64


SHARED_KEY = get_random_bytes(32)  # AES-256


def encrypt_beacon(beacon_dict, key=SHARED_KEY):
    data = json.dumps(beacon_dict).encode("utf-8")
    cipher = AES.new(key, AES.MODE_GCM)
    ciphertext, tag = cipher.encrypt_and_digest(data)
    return {
        "nonce": base64.b64encode(cipher.nonce).decode(),
        "ciphertext": base64.b64encode(ciphertext).decode(),
        "tag": base64.b64encode(tag).decode()
    }


def decrypt_beacon(encrypted_beacon, key=SHARED_KEY):
    nonce = base64.b64decode(encrypted_beacon["nonce"])
    ciphertext = base64.b64decode(encrypted_beacon["ciphertext"])
    tag = base64.b64decode(encrypted_beacon["tag"])
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    data = cipher.decrypt_and_verify(ciphertext, tag)
    return json.loads(data)
