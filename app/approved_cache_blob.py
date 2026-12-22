"""Private Azure Blob backend for approved-answer cache records.

Each SHA-256 cache key maps to one JSON blob. The caller validates records
before storing them in SQLite. Azure access stops at the shared cutoff.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Iterator

from app.approved_cache_azure import _MAX_BYTES, before_cutoff

_LOG = logging.getLogger(__name__)
_PREFIX = "approved-v1/"
_KEY = re.compile(r"[0-9a-f]{64}")
_BLOB = re.compile(r"approved-v1/([0-9a-f]{64})[.]json")


def valid_container(name: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9](?:[a-z0-9]|-(?!-)){1,61}[a-z0-9]", name))


def _container(config: tuple[str, str]):
    if not before_cutoff():
        raise RuntimeError("Azure cache cutoff reached")
    from azure.storage.blob import ContainerClient

    return ContainerClient.from_connection_string(
        conn_str=config[0], container_name=config[1],
        connection_timeout=3, read_timeout=4, retry_total=0,
    )


def _close(client) -> None:
    try:
        client.close()
    except Exception:
        pass


def _read(container, key: str) -> dict | None:
    if not before_cutoff():
        return None
    # Limit bytes downloaded even if a blob was replaced with a large object.
    raw = container.download_blob(f"{_PREFIX}{key}.json", offset=0, length=_MAX_BYTES + 1).readall()
    if len(raw) > _MAX_BYTES:
        return None
    record = json.loads(raw)
    if not isinstance(record, dict) or record.get("cache_key") != key:
        return None
    return record


def get(config: tuple[str, str], key: str) -> dict | None:
    if not before_cutoff() or not _KEY.fullmatch(key):
        return None
    client = None
    try:
        client = _container(config)
        return _read(client, key)
    except Exception as exc:
        _LOG.info("Approved blob read unavailable (%s)", type(exc).__name__)
        return None
    finally:
        if client is not None:
            _close(client)


def put(config: tuple[str, str], record: dict) -> bool:
    key = str(record.get("cache_key", ""))
    if not before_cutoff() or not _KEY.fullmatch(key):
        return False
    client = None
    try:
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(raw) > _MAX_BYTES:
            return False
        client = _container(config)
        if not before_cutoff():
            return False
        client.upload_blob(f"{_PREFIX}{key}.json", raw, overwrite=True)
        return True
    except Exception as exc:
        _LOG.info("Approved blob write unavailable (%s)", type(exc).__name__)
        return False
    finally:
        if client is not None:
            _close(client)


def records(config: tuple[str, str]) -> Iterator[dict]:
    """Enumerate only cache blobs for SQLite sync, without downloading other blobs."""
    client = _container(config)
    try:
        pages = client.list_blobs(name_starts_with=_PREFIX, results_per_page=100).by_page()
        count = 0
        while before_cutoff():
            try:
                page = next(pages)
            except StopIteration:
                return
            for item in page:
                if not before_cutoff():
                    raise RuntimeError("Azure cache cutoff reached during sync")
                match = _BLOB.fullmatch(item.name)
                if not match or (getattr(item, "size", 0) or 0) > _MAX_BYTES:
                    continue
                count += 1
                if count > 20_000:
                    raise RuntimeError("Approved blob sync limit exceeded")
                try:
                    record = _read(client, match.group(1))
                except (ValueError, UnicodeError):
                    continue
                except Exception as exc:
                    if getattr(exc, "status_code", None) == 404:
                        continue  # Removed between listing and reading.
                    raise
                if record is not None:
                    yield record
        raise RuntimeError("Azure cache cutoff reached during sync")
    finally:
        _close(client)
