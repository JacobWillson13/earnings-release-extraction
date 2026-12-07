"""Settings loaded from the environment (and .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

SEC_HARD_LIMIT_RPS = 10.0


@dataclass(frozen=True)
class Settings:
    user_agent: str
    data_root: str
    max_rps: float
    start_date: str
    workers: int
    state_dir: str


def load_settings(require_user_agent: bool = True) -> Settings:
    load_dotenv()
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if require_user_agent and ("@" not in user_agent or len(user_agent.split()) < 2):
        raise SystemExit(
            "SEC_USER_AGENT must look like 'Your Name your.email@example.com' "
            "(SEC fair-access policy). Set it in .env."
        )
    max_rps = float(os.environ.get("SEC_MAX_RPS", "8"))
    if max_rps >= SEC_HARD_LIMIT_RPS:
        raise SystemExit("SEC_MAX_RPS must stay below SEC's 10 requests/second limit; use 8.")
    data_root = os.environ.get("DATA_ROOT", "./data").rstrip("/")
    if os.environ.get("GCP_PROJECT"):
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", os.environ["GCP_PROJECT"])  # read by gcsfs
    return Settings(
        user_agent=user_agent,
        data_root=data_root,
        max_rps=max_rps,
        start_date=os.environ.get("START_DATE", "2023-01-01"),
        workers=int(os.environ.get("CRAWL_WORKERS", "8")),
        state_dir=os.environ.get("STATE_DIR", "./state"),
    )
