import re
from fastapi import Header, HTTPException


def get_client_id(x_client_id: str | None = Header(None)) -> str:
    if not x_client_id or not x_client_id.strip():
        raise HTTPException(status_code=400, detail="Missing X-Client-Id header")
    cid = x_client_id.strip()
    if len(cid) > 128:
        raise HTTPException(status_code=400, detail="X-Client-Id too long (max 128)")
    if not re.match(r"^[a-zA-Z0-9_-]+$", cid):
        raise HTTPException(status_code=400, detail="X-Client-Id contains invalid characters")
    return cid
