"""Finish a rejected HTTP upload without buffering its multimodal body.

Uvicorn stops receiving after a response completes. Responding before a large
POST body has arrived can therefore reset the socket while urllib is sending.
Admission is decided before this function and is never retried after draining.
"""
import asyncio


async def reject_uncommitted_request(request, *, timeout_seconds=120.0):
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse

    try:
        async with asyncio.timeout(timeout_seconds):
            async for _chunk in request.stream():
                pass
    except TimeoutError:
        return JSONResponse({'error': 'Rejected request upload timed out'},
                            status_code=408, headers={'Connection': 'close'})
    except ClientDisconnect:
        # The peer has gone away. This is not a successful 503 qualification.
        return JSONResponse({'error': 'Client disconnected during rejected upload'},
                            status_code=400, headers={'Connection': 'close'})
    return JSONResponse({'error': 'Weights are not committed for generation'},
                        status_code=503)
