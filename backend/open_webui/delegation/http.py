"""HTTP wiring helpers for the delegation router."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from open_webui.delegation.errors import DelegationError

log = logging.getLogger('open_webui.delegation')


async def delegation_error_handler(_request: Request, exc: DelegationError) -> JSONResponse:
    if exc.http_status >= 500:
        log.error('Delegation error %s: %s', exc.code, exc.message)
    return JSONResponse(
        status_code=exc.http_status,
        content={'detail': exc.message, 'code': exc.code},
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DelegationError, delegation_error_handler)
