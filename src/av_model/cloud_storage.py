from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse


class CloudFetcher(Protocol):
    def ensure_local(self, uri: str) -> Path:
        ...


def is_s3_uri(value: str | None) -> bool:
    raw = str(value or "").strip()
    return raw.startswith("s3://")


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Invalid s3 uri: {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


@dataclass
class S3ClientConfig:
    endpoint_url: str | None = None
    region_name: str | None = None
    access_key_id: str | None = None
    secret_access_key: str | None = None
    session_token: str | None = None

    @classmethod
    def from_env(cls) -> "S3ClientConfig":
        return cls(
            endpoint_url=os.environ.get("PX_S3_ENDPOINT_URL"),
            region_name=os.environ.get("PX_S3_REGION", "eu-west-1"),
            access_key_id=os.environ.get("PX_S3_ACCESS_KEY_ID"),
            secret_access_key=os.environ.get("PX_S3_SECRET_ACCESS_KEY"),
            session_token=os.environ.get("PX_S3_SESSION_TOKEN"),
        )


class S3CacheFetcher:
    def __init__(self, cache_dir: str | Path, config: S3ClientConfig | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or S3ClientConfig.from_env()
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import boto3
        except Exception as exc:
            raise RuntimeError("boto3 is required for S3 cloud storage. Run: pip install boto3") from exc

        kwargs = {
            "service_name": "s3",
            "endpoint_url": self.config.endpoint_url,
            "region_name": self.config.region_name,
            "aws_access_key_id": self.config.access_key_id,
            "aws_secret_access_key": self.config.secret_access_key,
            "aws_session_token": self.config.session_token,
        }
        kwargs = {k: v for k, v in kwargs.items() if v not in {None, ""}}
        self._client = boto3.client(**kwargs)
        return self._client

    def cache_path_for_uri(self, uri: str) -> Path:
        bucket, key = parse_s3_uri(uri)
        safe_parts = [part for part in key.split("/") if part not in {"", ".", ".."}]
        return self.cache_dir / bucket / Path(*safe_parts)

    def ensure_local(self, uri: str) -> Path:
        local_path = self.cache_path_for_uri(uri)
        if local_path.exists() and local_path.is_file():
            return local_path

        bucket, key = parse_s3_uri(uri)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        client = self._get_client()
        client.download_file(bucket, key, str(local_path))
        return local_path


def _is_existing_local_file(path_value: str | None) -> bool:
    if not path_value:
        return False
    return Path(path_value).exists()


def resolve_media_path(
    entry: dict,
    local_field: str,
    cloud_field: str,
    fetcher: CloudFetcher | None = None,
) -> str:
    local_value = str(entry.get(local_field) or "").strip()
    cloud_value = str(entry.get(cloud_field) or "").strip()

    if local_value and not is_s3_uri(local_value) and _is_existing_local_file(local_value):
        return local_value

    cloud_uri = ""
    if local_value and is_s3_uri(local_value):
        cloud_uri = local_value
    elif cloud_value and is_s3_uri(cloud_value):
        cloud_uri = cloud_value

    if cloud_uri:
        if fetcher is None:
            raise FileNotFoundError(
                f"Cloud URI found for {local_field} but cloud fetch is disabled: {cloud_uri}"
            )
        return str(fetcher.ensure_local(cloud_uri))

    if local_value and not is_s3_uri(local_value):
        raise FileNotFoundError(f"Local media file does not exist for {local_field}: {local_value}")

    raise FileNotFoundError(
        f"Missing media path: expected '{local_field}' local file or '{cloud_field}' s3:// URI"
    )
