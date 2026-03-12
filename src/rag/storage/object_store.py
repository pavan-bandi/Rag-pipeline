"""MinIO/S3 wrapper. Stores the original document bytes by content-hash key
so the same content uploaded twice maps to the same object — no garbage."""
from __future__ import annotations

from io import BytesIO

from minio import Minio
from minio.error import S3Error

from rag.config import get_settings
from rag.logging import get_logger

log = get_logger(__name__)

_client: Minio | None = None


def get_client() -> Minio:
    global _client
    if _client is None:
        s = get_settings()
        _client = Minio(
            endpoint=s.minio_endpoint,
            access_key=s.minio_access_key,
            secret_key=s.minio_secret_key,
            secure=s.minio_secure,
        )
    return _client


def ensure_bucket() -> None:
    s = get_settings()
    c = get_client()
    if not c.bucket_exists(s.minio_bucket):
        c.make_bucket(s.minio_bucket)
        log.info("minio.bucket.created", bucket=s.minio_bucket)


def put_document(content_sha256: str, data: bytes, content_type: str = "application/octet-stream") -> str:
    """Upload bytes keyed by sha256. Returns the object key. Idempotent."""
    s = get_settings()
    c = get_client()
    key = f"raw/{content_sha256[:2]}/{content_sha256[2:4]}/{content_sha256}"

    try:
        c.stat_object(s.minio_bucket, key)
        return key  # already there
    except S3Error as e:
        if e.code != "NoSuchKey":
            raise

    c.put_object(
        bucket_name=s.minio_bucket,
        object_name=key,
        data=BytesIO(data),
        length=len(data),
        content_type=content_type,
    )
    return key


def get_document(object_key: str) -> bytes:
    s = get_settings()
    c = get_client()
    resp = c.get_object(s.minio_bucket, object_key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()
