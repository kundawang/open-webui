"""Principal identity for delegation requests.

In the Open WebUI process the router adapts the platform's authenticated
``User`` (JWT or API key) to this small immutable principal.  Standalone
verification apps override the router's principal dependency instead.
"""

from __future__ import annotations

from pydantic import BaseModel


class Principal(BaseModel):
    id: str
    email: str | None = None
    name: str = ''
    role: str = 'user'  # 'admin' | 'user' | ...

    @property
    def is_admin(self) -> bool:
        return self.role in ('admin', 'superadmin')

    @classmethod
    def from_owui_user(cls, user) -> 'Principal':
        return cls(
            id=str(getattr(user, 'id', '')),
            email=getattr(user, 'email', None),
            name=getattr(user, 'name', None) or getattr(user, 'email', '') or str(getattr(user, 'id', '')),
            role=getattr(user, 'role', 'user') or 'user',
        )
