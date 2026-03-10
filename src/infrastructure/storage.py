import boto3
from botocore.client import Config
from botocore.exceptions import ClientError
import io
from typing import Optional, BinaryIO
from src.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()


class StorageClient:
    def __init__(self):
        self._client = None
        self._bucket = settings.s3_bucket

    def _get_client(self):
        if self._client is None:
            self._client = boto3.client(
                "s3",
                endpoint_url=settings.s3_endpoint,
                aws_access_key_id=settings.s3_access_key,
                aws_secret_access_key=settings.s3_secret_key,
                config=Config(signature_version="s3v4"),
                region_name="us-east-1",
            )
        return self._client

    def ensure_bucket_exists(self) -> None:
        client = self._get_client()
        try:
            client.head_bucket(Bucket=self._bucket)
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                client.create_bucket(Bucket=self._bucket)
                logger.info("Created storage bucket", bucket=self._bucket)
            else:
                raise

    def upload_file(
        self,
        file_data: bytes,
        storage_key: str,
        content_type: str = "image/jpeg",
    ) -> str:
        client = self._get_client()
        client.put_object(
            Bucket=self._bucket,
            Key=storage_key,
            Body=file_data,
            ContentType=content_type,
        )
        return storage_key

    def download_file(self, storage_key: str) -> bytes:
        client = self._get_client()
        response = client.get_object(Bucket=self._bucket, Key=storage_key)
        return response["Body"].read()

    def delete_file(self, storage_key: str) -> None:
        client = self._get_client()
        client.delete_object(Bucket=self._bucket, Key=storage_key)

    def get_presigned_url(self, storage_key: str, expires_in: int = 3600) -> str:
        client = self._get_client()
        return client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": storage_key},
            ExpiresIn=expires_in,
        )

    def file_exists(self, storage_key: str) -> bool:
        client = self._get_client()
        try:
            client.head_object(Bucket=self._bucket, Key=storage_key)
            return True
        except ClientError:
            return False


_storage_client: Optional[StorageClient] = None


def get_storage() -> StorageClient:
    global _storage_client
    if _storage_client is None:
        _storage_client = StorageClient()
    return _storage_client
