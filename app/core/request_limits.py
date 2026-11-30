"""Maximum HTTP request body size, enforced as pure ASGI middleware.

The whole body is checked BEFORE the application is called, so an oversized
request never reaches routing, authentication, a route handler or the
database, including routes that never read their body (such as a DELETE).

1. A ``Content-Length`` header that is not plain ASCII digits, or several
   that differ, is answered with 400.
2. A declared length above the limit is answered with 413 without reading
   the body.
3. The body is then read message by message and counted, whatever
   ``Content-Length`` said (it may be absent or wrong, for example next to
   ``Transfer-Encoding: chunked``). As soon as the total would pass the
   limit, the request is answered with 413 and nothing more is read.
4. Otherwise the buffered body (never more than the limit) is replayed to
   the application in one message, byte for byte; later ``receive`` calls go
   to the server's own ``receive``, so disconnects are still seen. If the
   client disconnects while the body is being collected, the application is
   not called.

The rejections are fixed JSON responses written here, so they do not depend
on the application's exception handlers. Nothing from the request is
logged or repeated in them.

There is no time limit: a body that arrives slowly is waited for.
"""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


# 128 KiB. The largest valid request (every ticket field at its maximum
# length, with each character JSON-escaped as a surrogate pair, 12 bytes)
# is just under 125,000 bytes.
MAX_REQUEST_BODY_BYTES = 131_072

BODY_TOO_LARGE_DETAIL = "Request body is too large."
INVALID_CONTENT_LENGTH_DETAIL = "Invalid Content-Length header."

# HTTP/2 and later forbid the Connection header.
_HTTP_VERSIONS_WITH_CONNECTION_HEADER = frozenset({"1.0", "1.1"})


class RequestSizeLimitMiddleware:
    """Reject HTTP requests whose body is larger than ``max_body_size``."""

    def __init__(
        self,
        app: ASGIApp,
        max_body_size: int = MAX_REQUEST_BODY_BYTES,
    ) -> None:
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = [
            value
            for name, value in scope["headers"]
            if name.lower() == b"content-length"
        ]

        if declared:
            # bytes.isdigit() is true only for a non-empty run of ASCII
            # digits: no sign, space, underscore or comma.
            if not all(value.isdigit() for value in declared) or (
                len(set(declared)) > 1
            ):
                await self._reject(
                    scope, receive, send, 400, INVALID_CONTENT_LENGTH_DETAIL
                )
                return

            if self._exceeds_limit(declared[0]):
                await self._reject(scope, receive, send, 413, BODY_TOO_LARGE_DETAIL)
                return

        body = bytearray()
        more_body = True

        while more_body:
            message = await receive()

            if message["type"] == "http.disconnect":
                return

            chunk = message.get("body", b"")

            # Checked before appending, so the buffer never passes the limit.
            if len(body) + len(chunk) > self.max_body_size:
                await self._reject(scope, receive, send, 413, BODY_TOO_LARGE_DETAIL)
                return

            body += chunk
            more_body = message.get("more_body", False)

        replay: list[Message] = [
            {"type": "http.request", "body": bytes(body), "more_body": False}
        ]
        del body

        async def replay_receive() -> Message:
            if replay:
                return replay.pop()

            return await receive()

        await self.app(scope, replay_receive, send)

    def _exceeds_limit(self, digits: bytes) -> bool:
        """Whether a digits-only length is above the limit.

        The number of digits is compared first, so an arbitrarily long
        header value is never converted to an int.
        """

        significant = digits.lstrip(b"0")

        if len(significant) > len(str(self.max_body_size)):
            return True

        return int(significant or b"0") > self.max_body_size

    async def _reject(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
    ) -> None:
        """Send a fixed JSON error without calling the application.

        On HTTP/1.x the connection is closed too, because part of the body
        may be unread.
        """

        headers = None

        if scope.get("http_version", "1.1") in _HTTP_VERSIONS_WITH_CONNECTION_HEADER:
            headers = {"connection": "close"}

        response = JSONResponse(
            {"detail": detail},
            status_code=status_code,
            headers=headers,
        )

        await response(scope, receive, send)
