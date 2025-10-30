from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from jose import jwt

from .config import settings


ALGORITHM = "HS256"


def create_access_token(subject: str, extra: Dict[str, Any] | None = None) -> str:
    now = datetime.now(timezone.utc)
    expire: datetime = now + settings.access_token_expires

    to_encode: Dict[str, Any] = {"sub": subject, "iat": int(now.timestamp()), "exp": int(expire.timestamp())}
    if extra:
        to_encode.update(extra)
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=ALGORITHM)

