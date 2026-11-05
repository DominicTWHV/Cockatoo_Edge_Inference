class ServerConfigs:
    bind = "0.0.0.0:8000"
    env_file = ".env"
    max_batch = 64              # max texts per /batch request
    public_routes = {"/health"} # reachable without an api key

class AuthConfigs:
    enabled = True
    env_prefix = "API_KEY_"     # reads API_KEY_1 ... API_KEY_<max_keys> from .env
    max_keys = 5
    header = "Authorization"
    scheme = "Bearer "          # stripped from the header value, use "" for raw keys (e.g. header = "X-API-Key")
