from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.av_model.cloud_storage import S3CacheFetcher, S3ClientConfig, is_s3_uri


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for raw in file:
            raw = raw.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _cloud_uri(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key}"


def _object_key(local_path: Path, local_root: Path, prefix: str, sample_id: str, media_type: str) -> str:
    if local_path.is_relative_to(local_root):
        rel = local_path.relative_to(local_root).as_posix()
        rel = rel.lstrip("/")
    else:
        rel = f"{sample_id}/{media_type}/{local_path.name}"
    pref = prefix.strip("/")
    return f"{pref}/{rel}" if pref else rel


def upload_manifest(
    manifest_path: Path,
    out_manifest_path: Path,
    local_root: Path,
    bucket: str,
    prefix: str,
    force: bool,
    dry_run: bool,
) -> None:
    rows = _read_jsonl(manifest_path)
    fetcher = S3CacheFetcher(cache_dir=Path(".tmp/s3_cache"), config=S3ClientConfig.from_env())
    client = fetcher._get_client()  # pylint: disable=protected-access

    uploaded = 0
    rewritten: list[dict] = []

    for row in rows:
        sample_id = str(row.get("sample_id") or "unknown")
        for local_field, cloud_field, media_type in [
            ("audio_path", "audio_cloud_uri", "audio"),
            ("video_path", "video_cloud_uri", "video"),
        ]:
            raw_local = str(row.get(local_field) or "").strip()
            if not raw_local or is_s3_uri(raw_local):
                continue

            local_path = Path(raw_local)
            if not local_path.exists():
                raise FileNotFoundError(f"Missing local file for {sample_id}: {local_field}={local_path}")

            key = _object_key(local_path, local_root, prefix, sample_id, media_type)
            uri = _cloud_uri(bucket, key)
            row[cloud_field] = uri

            if dry_run:
                continue

            if force:
                client.upload_file(str(local_path), bucket, key)
                uploaded += 1
                continue

            try:
                client.head_object(Bucket=bucket, Key=key)
            except Exception:
                client.upload_file(str(local_path), bucket, key)
                uploaded += 1

        rewritten.append(row)

    _write_jsonl(out_manifest_path, rewritten)
    print(
        f"Sync upload done. rows={len(rows)} uploaded={uploaded} out_manifest={out_manifest_path.as_posix()}"
    )


def fetch_manifest(manifest_path: Path, cache_dir: Path, out_manifest_path: Path | None) -> None:
    rows = _read_jsonl(manifest_path)
    fetcher = S3CacheFetcher(cache_dir=cache_dir, config=S3ClientConfig.from_env())

    fetched = 0
    rewritten: list[dict] = []

    for row in rows:
        row_copy = dict(row)
        for local_field, cloud_field in [
            ("audio_path", "audio_cloud_uri"),
            ("video_path", "video_cloud_uri"),
        ]:
            uri = str(row.get(cloud_field) or row.get(local_field) or "").strip()
            if not uri or not is_s3_uri(uri):
                continue
            local_path = fetcher.ensure_local(uri)
            row_copy[local_field] = str(local_path)
            fetched += 1
        rewritten.append(row_copy)

    if out_manifest_path is not None:
        _write_jsonl(out_manifest_path, rewritten)
        print(
            f"Prefetch done. rows={len(rows)} fetched={fetched} out_manifest={out_manifest_path.as_posix()}"
        )
    else:
        print(f"Prefetch done. rows={len(rows)} fetched={fetched}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync dataset media between local workspace and S3-compatible object storage")
    sub = parser.add_subparsers(dest="command", required=True)

    upload = sub.add_parser("upload", help="Upload media referenced by a manifest and write cloud URIs")
    upload.add_argument("--manifest", required=True, type=str)
    upload.add_argument("--out-manifest", required=True, type=str)
    upload.add_argument("--local-root", type=str, default="data")
    upload.add_argument("--bucket", required=True, type=str)
    upload.add_argument("--prefix", type=str, default="samples")
    upload.add_argument("--force", action="store_true", help="Always upload, even if object exists")
    upload.add_argument("--dry-run", action="store_true", help="Compute and write cloud URIs without uploading")

    fetch = sub.add_parser("fetch", help="Prefetch cloud media to local cache from manifest")
    fetch.add_argument("--manifest", required=True, type=str)
    fetch.add_argument("--cache-dir", type=str, default="data/cache/cloud_media")
    fetch.add_argument("--out-manifest", type=str, default="")

    args = parser.parse_args()

    if args.command == "upload":
        upload_manifest(
            manifest_path=Path(args.manifest),
            out_manifest_path=Path(args.out_manifest),
            local_root=Path(args.local_root),
            bucket=args.bucket,
            prefix=args.prefix,
            force=bool(args.force),
            dry_run=bool(args.dry_run),
        )
        return

    out_manifest = Path(args.out_manifest) if str(args.out_manifest).strip() else None
    fetch_manifest(
        manifest_path=Path(args.manifest),
        cache_dir=Path(args.cache_dir),
        out_manifest_path=out_manifest,
    )


if __name__ == "__main__":
    main()
