from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.av_model.cloud_storage import S3CacheFetcher, S3ClientConfig, is_s3_uri


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected object json in {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _iter_sample_files(data_root: Path) -> list[Path]:
    return sorted(data_root.rglob("*.sample.json"))


def _cloud_uri(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key}"


def _object_key(local_path: Path, workspace_root: Path, prefix: str) -> str:
    if local_path.is_relative_to(workspace_root):
        rel = local_path.relative_to(workspace_root).as_posix().lstrip("/")
    else:
        rel = local_path.as_posix().lstrip("/")
    pref = prefix.strip("/")
    return f"{pref}/{rel}" if pref else rel


def _upload_if_needed(client, local_path: Path, bucket: str, key: str, force: bool) -> bool:
    if force:
        client.upload_file(str(local_path), bucket, key)
        return True
    try:
        client.head_object(Bucket=bucket, Key=key)
        return False
    except Exception:
        client.upload_file(str(local_path), bucket, key)
        return True


def _sync_paths_recursive(
    node: dict[str, Any],
    *,
    workspace_root: Path,
    bucket: str,
    prefix: str,
    client,
    dry_run: bool,
    force: bool,
) -> int:
    uploaded = 0

    for key, value in list(node.items()):
        if isinstance(value, dict):
            uploaded += _sync_paths_recursive(
                value,
                workspace_root=workspace_root,
                bucket=bucket,
                prefix=prefix,
                client=client,
                dry_run=dry_run,
                force=force,
            )
            continue

        if not isinstance(value, str):
            continue
        if not key.endswith("_path"):
            continue

        raw = value.strip()
        if not raw or is_s3_uri(raw):
            continue

        local_path = Path(raw)
        if not local_path.is_absolute():
            local_path = (workspace_root / raw).resolve()
        if not local_path.exists() or not local_path.is_file():
            continue

        cloud_key = _object_key(local_path, workspace_root, prefix)
        cloud_uri = _cloud_uri(bucket, cloud_key)
        cloud_key_name = f"{key[:-5]}_cloud_uri" if key.endswith("_path") else f"{key}_cloud_uri"
        node[cloud_key_name] = cloud_uri

        if dry_run:
            continue

        if client is not None and _upload_if_needed(client, local_path, bucket, cloud_key, force=force):
            uploaded += 1

    return uploaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload media referenced by .sample.json files and inject *_cloud_uri fields")
    parser.add_argument("--data-root", type=str, default="data", help="Root where *.sample.json files are discovered")
    parser.add_argument("--workspace-root", type=str, default=".", help="Workspace root for resolving relative paths")
    parser.add_argument("--bucket", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="samples")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-template", action="store_true", help="Also process template sample files")
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).resolve()
    data_root = Path(args.data_root).resolve()
    sample_files = _iter_sample_files(data_root)

    client = None
    if not args.dry_run:
        fetcher = S3CacheFetcher(cache_dir=workspace_root / ".tmp" / "s3_cache", config=S3ClientConfig.from_env())
        client = fetcher._get_client()  # pylint: disable=protected-access

    processed = 0
    uploaded = 0

    for sample_file in sample_files:
        payload = _read_json(sample_file)
        if payload.get("is_template") and not args.include_template:
            continue

        uploaded += _sync_paths_recursive(
            payload,
            workspace_root=workspace_root,
            bucket=args.bucket,
            prefix=args.prefix,
            client=client,
            dry_run=bool(args.dry_run),
            force=bool(args.force),
        )

        if not args.dry_run:
            _write_json(sample_file, payload)
        processed += 1

    print(
        f"Sample cloud sync done. files={processed} uploaded={uploaded} dry_run={bool(args.dry_run)}"
    )


if __name__ == "__main__":
    main()
