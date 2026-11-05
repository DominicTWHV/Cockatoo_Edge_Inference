import asyncio

from dotenv import load_dotenv
from quart import Quart, request
from hypercorn.asyncio import serve
from hypercorn.config import Config

from core.hub import fetch
from core.engine import Classifier
from core.auth import load_keys, authorized
from core.registry.model import ModelConfigs
from core.registry.server import ServerConfigs, AuthConfigs
from core.logger.context import main_logger as logger, request_logger

load_dotenv(ServerConfigs.env_file)
app = Quart(__name__)

async def startup():
    # runs before serving so slow model pulls are not cut off by the asgi lifespan timeout
    app.keys = load_keys()
    if AuthConfigs.enabled and not app.keys:
        raise RuntimeError(f"Auth is enabled but no {AuthConfigs.env_prefix}1..{AuthConfigs.max_keys} keys are set")

    logger.info(f"Auth {'enabled with ' + str(len(app.keys)) + ' key(s)' if AuthConfigs.enabled else 'disabled'}")
    folder = await asyncio.to_thread(fetch, ModelConfigs.model)
    app.classifier = await asyncio.to_thread(Classifier, folder)
    logger.info(f"Serving {ModelConfigs.model} on {ServerConfigs.bind}")

@app.before_request
async def guard():
    if AuthConfigs.enabled and request.path not in ServerConfigs.public_routes and not authorized(request.headers.get(AuthConfigs.header), app.keys):
        request_logger.warning(f"Unauthorized {request.method} {request.path} from {request.remote_addr}")
        return {"error": "unauthorized"}, 401

def invalid(texts, threshold) -> str | None:
    if not isinstance(texts, list) or not 0 < len(texts) <= ServerConfigs.max_batch or not all(isinstance(t, str) and t.strip() for t in texts):
        return f"expected 1-{ServerConfigs.max_batch} non-empty strings"

    values = threshold.values() if isinstance(threshold, dict) else [threshold]
    if threshold is not None and not all(isinstance(v, (int, float)) for v in values):
        return "threshold must be a number or a {label: number} map"

async def classify(texts, threshold, shape):
    if error := invalid(texts, threshold):
        return {"error": error}, 400

    results = await asyncio.to_thread(app.classifier.predict, texts, threshold)
    request_logger.info(f"{request.path} from {request.remote_addr}: {len(texts)} text(s), threshold {threshold}")
    return shape(results)

async def body() -> dict:
    data = await request.get_json(silent=True)
    return data if isinstance(data, dict) else {}

@app.get("/health")
async def health():
    return {"status": "ok", "model": ModelConfigs.model, "backend": app.classifier.backend, "device": app.classifier.device}

@app.post("/predict")
async def predict():
    data = await body()
    return await classify([data.get("text")], data.get("threshold"), lambda r: r[0])

@app.post("/batch")
async def batch():
    data = await body()
    return await classify(data.get("texts"), data.get("threshold"), lambda r: {"count": len(r), "results": r})

async def main():
    await startup()
    await serve(app, Config.from_mapping(bind=[ServerConfigs.bind]))

if __name__ == "__main__":
    asyncio.run(main())
