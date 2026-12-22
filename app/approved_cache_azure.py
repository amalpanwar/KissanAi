"""Optional, time-limited Azure Table or Blob mirror for approved answers.

SQLite remains the primary store. No Azure request is started at or after
00:00 IST on 3 January 2027. This module never creates cloud resources.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import sys
from app import azure_cutoff
from typing import Iterator

_LOG = logging.getLogger(__name__)
_PARTITION = "approved-v1"
_MAX_BYTES = 256 * 1024
_PART_SIZE = 20_000


def _setting(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is not None:
        return value.strip()
    streamlit = sys.modules.get("streamlit")
    if streamlit is not None:
        try:
            return str(streamlit.secrets.get(name, default)).strip()
        except Exception:
            pass
    return default


def before_cutoff() -> bool:
    return azure_cutoff.before_cutoff()


def _backend() -> str:
    return _setting("KISAANAI_AZURE_CACHE_BACKEND", "table").lower()


def configuration() -> tuple[str, str] | None:
    if not before_cutoff():
        return None
    if _setting("KISAANAI_AZURE_APPROVED_CACHE", "0").lower() not in {"1", "true", "yes"}:
        return None
    connection = _setting("AZURE_APPROVED_CACHE_CONNECTION_STRING")
    backend = _backend()
    if backend == "blob":
        from app.approved_cache_blob import valid_container

        target = _setting("AZURE_APPROVED_CACHE_CONTAINER", "kisaan-approved-answers")
        return (connection, target) if connection and valid_container(target) else None
    if backend == "table":
        table = _setting("AZURE_APPROVED_CACHE_TABLE", "KisaanApprovedAnswers")
        return (connection, table) if connection and table else None
    return None


def _client(config: tuple[str, str]):
    if not before_cutoff():
        raise RuntimeError("Azure cache cutoff reached")
    from azure.data.tables import TableClient

    return TableClient.from_connection_string(
        conn_str=config[0],
        table_name=config[1],
        connection_timeout=3,
        read_timeout=4,
        retry_total=0,
    )


def _close(client) -> None:
    try:
        client.close()
    except Exception:
        pass


def _decode(entity: dict) -> dict | None:
    try:
        key = str(entity["RowKey"])
        count = int(entity["PayloadParts"])
        if not re.fullmatch(r"[0-9a-f]{64}", key) or not 1 <= count <= 18:
            return None
        encoded = "".join(str(entity[f"Payload{i:02d}"]) for i in range(count))
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > _MAX_BYTES:
            return None
        record = json.loads(raw)
        if not isinstance(record, dict) or record.get("cache_key") != key:
            return None
        return record
    except (KeyError, TypeError, ValueError):
        return None


def get(key: str) -> dict | None:
    config = configuration()
    if config is None or not re.fullmatch(r"[0-9a-f]{64}", key):
        return None
    if _backend() == "blob":
        from app import approved_cache_blob

        return approved_cache_blob.get(config, key)
    client = None
    try:
        client = _client(config)
        if not before_cutoff():
            return None
        return _decode(client.get_entity(partition_key=_PARTITION, row_key=key))
    except Exception as exc:
        _LOG.info("Approved cache read unavailable (%s)", type(exc).__name__)
        return None
    finally:
        if client is not None:
            _close(client)


def put(record: dict) -> bool:
    config = configuration()
    key = str(record.get("cache_key", ""))
    if config is None or not re.fullmatch(r"[0-9a-f]{64}", key):
        return False
    if _backend() == "blob":
        from app import approved_cache_blob

        return approved_cache_blob.put(config, record)
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > _MAX_BYTES:
        return False
    encoded = base64.b64encode(raw).decode("ascii")
    parts = [encoded[i:i + _PART_SIZE] for i in range(0, len(encoded), _PART_SIZE)]
    entity = {"PartitionKey": _PARTITION, "RowKey": key, "PayloadParts": len(parts)}
    entity.update({f"Payload{i:02d}": part for i, part in enumerate(parts)})
    client = None
    try:
        from azure.data.tables import UpdateMode

        client = _client(config)
        if not before_cutoff():
            return False
        client.upsert_entity(entity, mode=UpdateMode.REPLACE)
        return True
    except Exception as exc:
        _LOG.info("Approved cache write unavailable (%s)", type(exc).__name__)
        return False
    finally:
        if client is not None:
            _close(client)


def records(config: tuple[str, str]) -> Iterator[dict]:
    """Read the approved partition before the cutoff for local migration."""
    if _backend() == "blob":
        from app import approved_cache_blob

        yield from approved_cache_blob.records(config)
        return
    client = _client(config)
    try:
        pages = client.query_entities(
            "PartitionKey eq 'approved-v1'", results_per_page=100
        ).by_page()
        while before_cutoff():
            try:
                page = next(pages)
            except StopIteration:
                return
            for entity in page:
                record = _decode(entity)
                if record is not None:
                    yield record
        raise RuntimeError("Azure cache cutoff reached during sync")
    finally:
        _close(client)
