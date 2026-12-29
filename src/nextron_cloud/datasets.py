from __future__ import annotations

import builtins
import hashlib
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from ._client import NexTronError, StorageError, poll, storage_client
from .data import check_file, read_media, write_bundle
from .types import Dataset

if TYPE_CHECKING:
    from ._client import NexTron


_IN_PROGRESS = ("uploading", "importing", "checking")
_DATASET_ID = re.compile(r"ds_[0-9a-f]{16}")


class Datasets:
    """Training data: JSONL files you upload or import from Hugging Face, checked by the server before use."""

    def __init__(self, client: NexTron):
        self._client = client

    def list(self) -> list[Dataset]:
        """Your datasets and the sample datasets every account can use."""
        return [Dataset.model_validate(x) for x in self._client._get("/v1/datasets")]

    def get(self, dataset_id: str) -> Dataset:
        return Dataset.model_validate(self._client._get(f"/v1/datasets/{dataset_id}"))

    def delete(self, dataset_id: str) -> None:
        self._client._request("DELETE", f"/v1/datasets/{dataset_id}")

    def upload(self, path: str | os.PathLike[str], *, name: str | None = None, check: bool = True,
               version_of: str | None = None) -> Dataset:
        """Upload a JSONL file; one whose samples carry images or videos goes with those files, packed into one tar.
        With `check`, the server's format check runs locally first, so a bad file fails before it is sent. The dataset
        is "checking" when this returns; `wait` for "ready". With `version_of` (the id of any version of one of your
        datasets) it is that dataset's next version, under its name (so not with `name`): its number is set once it is
        ready."""
        _name_or_version(name, version_of)
        path = Path(path)
        images = True   # not known without the check: packing then tells
        if check:
            result = check_file(path)
            if not result.ok:
                raise NexTronError(f"{path.name} would not pass the format check: " + "; ".join(result.errors))
            images = result.images + result.videos > 0
        with tempfile.TemporaryDirectory() as work:
            bundle = Path(work) / "bundle.tar"
            if images:
                images = write_bundle(path, bundle) > 0
            return self._send(bundle if images else path, name or path.name, images, version_of)

    def upload_images(self, images: Sequence[str | os.PathLike[str]], *, name: str | None = None, timeout: float = 3600,
                      version_of: str | None = None) -> Dataset:
        """Image files (JPEG, PNG) and MP4 videos as one dataset for an inference or RL run's prompts, checked by the
        server before any run is billed: give it to the run with `live.add_images(paths, dataset_id=...)`. Returns
        when the check is done. `name` defaults to "images". With `version_of`, as in `upload` (the version keeps its
        dataset's name, so not with `name`)."""
        from .live import write_media_tar

        _name_or_version(name, version_of)
        sources = {}
        for image in images:
            kind = "video" if str(image).lower().endswith(".mp4") else "image"
            sources[hashlib.sha256(read_media(kind, str(image), Path.cwd(), confine=False)[1]).hexdigest()] = (kind, str(image))
        with tempfile.TemporaryDirectory() as work:
            bundle = Path(work) / "images.tar"
            write_media_tar(sources, bundle)
            dataset = self._send(bundle, name or "images", True, version_of)   # a version: the server keeps its dataset's name
        dataset = self.wait(dataset.id, timeout=timeout)
        if dataset.state != "ready":
            raise NexTronError("the images did not pass their check: " + "; ".join(dataset.errors))
        return dataset

    def _send(self, file: Path, name: str, images: bool, version_of: str | None = None) -> Dataset:
        """Upload a JSONL file, or with `images` a bundle (a tar of image and video files, with or without samples)."""
        body = {"name": name, "bytes": file.stat().st_size} | ({"images": True} if images else {})
        if version_of is not None:   # sent only when asked: a server without versions refuses fields it does not know
            body["version_of"] = version_of
        created = self._client._post("/v1/datasets", body)
        with storage_client(timeout=600) as storage, file.open("rb") as f:
            if "part_urls" in created:
                for url in created["part_urls"]:
                    _put(storage, url, f.read(created["part_bytes"]), {})
            else:
                _put(storage, created["upload_url"], f.read(), created["upload_headers"])
        return Dataset.model_validate(self._client._post(f"/v1/datasets/{created['id']}/complete"))

    def huggingface_splits(self, url: str, *, hf_token: str | None = None) -> builtins.list[dict[str, Any]]:
        """The configs and splits of a Hugging Face dataset, with their rows and sizes."""
        body = {"url": url, "hf_token": hf_token}
        return list(self._client._post("/v1/datasets/huggingface/splits", body)["splits"])

    def import_huggingface(self, url: str, *, config: str = "default", split: str = "train", name: str | None = None,
                           hf_token: str | None = None, version_of: str | None = None) -> Dataset:
        """Import one split of a Hugging Face dataset; `wait` for "ready". With `version_of`, as in `upload`."""
        _name_or_version(name, version_of)
        body = {"url": url, "config": config, "split": split, "name": name, "hf_token": hf_token}
        if version_of is not None:
            body["version_of"] = version_of
        return Dataset.model_validate(self._client._post("/v1/datasets/huggingface", body))

    def versions(self, dataset_id: str) -> builtins.list[Dataset]:
        """Every version of the dataset `dataset_id` is a version of: first the uploads still in progress (uploading,
        importing or checking; no number yet), newest first; then the numbered versions, newest first; last the uploads
        that failed their check (invalid, no number), newest first. Deleted versions, and uploads that expired before
        they were sent (deleted too), are not listed."""
        dataset = self.get(dataset_id)
        if dataset.family is None and not dataset.sample:   # each dataset would look like a history of one version
            raise NexTronError("this server does not report dataset versions: use datasets.get(id)")
        family = dataset.family or dataset.id
        mine = [d for d in self.list() if (d.family or d.id) == family]

        def order(d: Dataset) -> tuple[int, int, float]:
            group = 0 if d.version is None and d.state in _IN_PROGRESS else 1 if d.version is not None else 2
            return group, -(d.version or 0), -d.created

        return sorted(mine, key=order)

    def latest(self, dataset: str) -> Dataset:
        """The newest ready version of a dataset, given the id of any of its versions or its name. A name that several
        of your datasets with a ready version share raises: give an id. `ds_` and 16 hex characters is read as an id,
        never as a name."""
        if _DATASET_ID.fullmatch(dataset):
            versions = self.versions(dataset)
        else:
            named: dict[str, builtins.list[Dataset]] = {}
            for d in self.list():
                if d.name == dataset and not d.sample:
                    named.setdefault(d.family or d.id, []).append(d)
            if not named:
                raise NexTronError(f"no dataset named {dataset!r}")
            usable = {f: v for f, v in named.items() if any(d.state == "ready" and d.version is not None for d in v)}
            if len(usable) > 1:
                raise NexTronError(f"{len(usable)} datasets are named {dataset!r} ({', '.join(sorted(usable))}): give an id")
            versions = next(iter(usable.values())) if usable else [d for v in named.values() for d in v]
        ready = [d for d in versions if d.state == "ready"]
        numbered = [d for d in ready if d.version is not None]
        if not numbered and ready and all(d.sample for d in ready):
            return ready[0]   # a sample dataset has no versions: it is its own latest
        if ready and not numbered:
            raise NexTronError("this server does not report dataset versions: use datasets.get(id)")
        if not numbered:
            raise NexTronError(f"{dataset} has no ready version")
        return max(numbered, key=lambda d: d.version or 0)

    def download_url(self, dataset_id: str) -> str:
        """A 15-minute link to the dataset as training reads it (after any format conversion)."""
        return str(self._client._get(f"/v1/datasets/{dataset_id}/download")["url"])

    def wait(self, dataset_id: str, *, timeout: float | None = 3600, poll_interval: float = 5) -> Dataset:
        """Wait until the format check ends: "ready", or "invalid" with `errors` saying why."""
        return poll(lambda: self.get(dataset_id), lambda d: d.done, timeout, poll_interval)


def _name_or_version(name: str | None, version_of: str | None) -> None:
    if version_of is not None and not version_of.strip():   # an unset shell variable, say: never a new dataset instead
        raise ValueError("version_of is empty: give the id of a version of the dataset")
    if name is not None and version_of is not None:
        raise ValueError("a new version takes its dataset's name: give name or version_of, not both")


def _put(storage: httpx.Client, url: str, data: bytes, headers: dict[str, str], attempts: int = 4) -> None:
    for attempt in range(attempts):
        try:
            storage.put(url, content=data, headers=headers).raise_for_status()
            return
        except (httpx.HTTPError, StorageError):
            if attempt == attempts - 1:
                raise
