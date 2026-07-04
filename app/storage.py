"""
Local-disk storage backend. Kept behind a small interface so a production
deployment can swap this for an S3Storage implementation (same two methods)
without touching any calling code in main.py or tasks.py.
"""
import os
import shutil
from abc import ABC, abstractmethod

from app.config import settings


class Storage(ABC):
    @abstractmethod
    def save(self, job_id: str, filename: str, file_obj) -> str:
        """Persist an uploaded file and return a path/URI identifying it."""

    @abstractmethod
    def resolve(self, stored_path: str) -> str:
        """Return a local filesystem path that ffmpeg/whisper can read directly."""


class LocalStorage(Storage):
    def __init__(self, base_dir: str = settings.storage_dir):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    def save(self, job_id: str, filename: str, file_obj) -> str:
        safe_name = os.path.basename(filename)
        dest_path = os.path.join(self.base_dir, f"{job_id}_{safe_name}")
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(file_obj, out)
        return dest_path

    def resolve(self, stored_path: str) -> str:
        return stored_path


storage = LocalStorage()
