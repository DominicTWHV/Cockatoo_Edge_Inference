from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.hf_api import RepoFile

from core.registry.model import ModelConfigs
from core.logger.context import main_logger as logger

def split(model: str) -> tuple[str, str]:
    # "user/repo/sub/folder" -> ("user/repo", "sub/folder")
    user, repo, *sub = model.strip("/").split("/")
    return f"{user}/{repo}", "/".join(sub)

def weights(folder: Path) -> Path | None:
    return next((folder / f for f in ModelConfigs.backends if (folder / f).is_file()), None)

def is_cached(folder: Path) -> bool:
    return all((folder / f).is_file() for f in (ModelConfigs.config_file, ModelConfigs.tokenizer_file)) and weights(folder) is not None

def fetch(model: str) -> Path:
    repo, sub = split(model)
    root = ModelConfigs.models_dir / repo
    folder = root / sub

    if is_cached(folder):
        logger.info(f"Model {model} found in cache at {folder}")
        return folder

    # list only files directly inside the folder, subfolders are skipped
    tree = HfApi().list_repo_tree(repo, path_in_repo=sub or None, revision=ModelConfigs.revision)
    files = [f.path for f in tree if isinstance(f, RepoFile)]
    logger.info(f"Model {model} not cached, pulling {len(files)} files")
    snapshot_download(repo, revision=ModelConfigs.revision, allow_patterns=files, local_dir=root)

    if not is_cached(folder):
        raise FileNotFoundError(f"{model} is missing {ModelConfigs.config_file}, {ModelConfigs.tokenizer_file} or one of {list(ModelConfigs.backends)}")

    return folder
