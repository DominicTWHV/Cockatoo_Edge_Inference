import os
import hmac

from core.registry.server import AuthConfigs

def load_keys() -> list[bytes]:
    keys = (os.getenv(f"{AuthConfigs.env_prefix}{i}", "").strip() for i in range(1, AuthConfigs.max_keys + 1))
    return [k.encode() for k in keys if k]

def authorized(header: str | None, keys: list[bytes]) -> bool:
    token = (header or "").removeprefix(AuthConfigs.scheme).strip().encode()
    return any([hmac.compare_digest(token, k) for k in keys])  # list, not generator: compare every key in constant time
