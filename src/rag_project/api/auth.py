"""Clerk JWT verification for FastAPI.

Identity always comes from a verified Clerk session token (the ``sub``
claim). Clients never supply a user ID directly. Saved-chat endpoints use
:func:`get_current_user_id`; guest endpoints need no dependency at all.
"""

import inspect
import logging
from typing import Optional

import jwt
from fastapi import Header, HTTPException, Request, status

logger = logging.getLogger(__name__)


class TokenVerifier:
    """Verifies Clerk RS256 session JWTs against the instance JWKS."""

    def __init__(self, jwks_url=None, issuer=None, audience=None, jwk_client=None):
        self.jwks_url = jwks_url
        self.issuer = issuer
        self.audience = audience
        self._jwk_client = jwk_client

    @property
    def jwk_client(self):
        if self._jwk_client is None:
            if not (self.jwks_url and self.issuer):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Authentication is not configured (set CLERK_JWKS_URL and CLERK_ISSUER)",
                )
            # PyJWT renamed the cache TTL param across versions
            # (cache_lifespan -> lifespan); pass whichever this version takes.
            params = inspect.signature(jwt.PyJWKClient.__init__).parameters
            kwargs = {}
            if "lifespan" in params:
                kwargs["lifespan"] = 3600
            elif "cache_lifespan" in params:
                kwargs["cache_lifespan"] = 3600
            self._jwk_client = jwt.PyJWKClient(self.jwks_url, **kwargs)
        return self._jwk_client

    def verify(self, token: str) -> str:
        client = self.jwk_client  # raises 503 when unconfigured
        try:
            signing_key = client.get_signing_key_from_jwt(token)
        except jwt.PyJWTError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        except Exception as exc:
            logger.warning("failed to fetch Clerk signing key: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication is temporarily unavailable",
            )
        try:
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                audience=self.audience or None,
                options={"require": ["exp", "iss", "sub"]},
            )
        except jwt.PyJWTError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user_id = claims.get("sub")
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token has no subject",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return str(user_id)


def _bearer_token(authorization: Optional[str]) -> Optional[str]:
    if authorization is None:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization header must be 'Bearer <token>'",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1]


async def get_current_user_id(
    request: Request, authorization: Optional[str] = Header(default=None)
) -> str:
    settings = request.app.state.settings
    if settings.dev_user_id:
        return settings.dev_user_id
    token = _bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return request.app.state.token_verifier.verify(token)


async def get_optional_user_id(
    request: Request, authorization: Optional[str] = Header(default=None)
) -> Optional[str]:
    """User ID if a valid token is presented, else None. Invalid token -> 401."""
    if authorization is None:
        return request.app.state.settings.dev_user_id or None
    token = _bearer_token(authorization)
    if not token:
        return None
    return request.app.state.token_verifier.verify(token)
