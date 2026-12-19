"""HTTP API of the service."""

import logging

import psycopg
from fastapi import FastAPI, Response, status

from archaeologist import db

logger = logging.getLogger(__name__)

app = FastAPI(title="Code Archaeologist")


@app.get("/health")
def health(response: Response) -> dict[str, str]:
    """Report whether the service can do its job, without revealing internals."""
    try:
        db.server_version()
    except psycopg.OperationalError:
        # Details go to the server log only, the caller gets a generic message.
        logger.exception("Health check failed: database is unavailable")
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "error", "database": "unavailable"}
    return {"status": "ok", "database": "ok"}
