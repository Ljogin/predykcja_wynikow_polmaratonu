import os
from dataclasses import dataclass
import boto3

from dotenv import load_dotenv
load_dotenv(override=True)

from botocore.config import Config


@dataclass(frozen=True)
class SpacesConfig:
    key: str
    secret: str
    region: str
    bucket: str
    prefix: str = ""

    @property
    def endpoint_url(self) -> str:
        return f"https://{self.region}.digitaloceanspaces.com"


def get_spaces_config_from_env() -> SpacesConfig:
    required = ["DO_SPACES_KEY", "DO_SPACES_SECRET", "DO_SPACES_REGION", "DO_SPACES_BUCKET"]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise EnvironmentError(f"Missing env vars for Spaces: {', '.join(missing)}")

    return SpacesConfig(
        key=os.environ["DO_SPACES_KEY"].strip(),
        secret=os.environ["DO_SPACES_SECRET"].strip(),
        region=os.environ["DO_SPACES_REGION"].strip(),
        bucket=os.environ["DO_SPACES_BUCKET"].strip(),
        prefix=os.getenv("DO_SPACES_PREFIX", "").strip().lstrip("/"),
    )


def get_s3_client(cfg: SpacesConfig):
    session = boto3.session.Session()
    return session.client(
        "s3",
        region_name="us-east-1",
        endpoint_url=cfg.endpoint_url,
        aws_access_key_id=cfg.key,
        aws_secret_access_key=cfg.secret,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "virtual"},
        ),
    )


def _key(cfg: SpacesConfig, key: str) -> str:
    key = key.strip().lstrip("/")
    if cfg.prefix:
        return f"{cfg.prefix.rstrip('/')}/{key}"
    return key


def download_file(cfg: SpacesConfig, key: str, local_path: str) -> None:
    client = get_s3_client(cfg)
    client.download_file(cfg.bucket, _key(cfg, key), local_path)


def upload_file(cfg: SpacesConfig, local_path: str, key: str, public: bool = False) -> None:
    client = get_s3_client(cfg)
    extra_args = {"ACL": "public-read"} if public else {}
    client.upload_file(local_path, cfg.bucket, _key(cfg, key), ExtraArgs=extra_args)