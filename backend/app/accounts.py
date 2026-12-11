"""Account creation, shared by sign-up and the command line: python -m app.accounts you@example.com"""

import sys
from getpass import getpass

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Membership, User, Workspace
from app.db.session import transaction
from app.security import hash_password

MIN_PASSWORD = 10


def create_account(db: Session, email: str, password: str) -> tuple[User, Workspace]:
    """Raises IntegrityError when the email is taken."""
    settings = get_settings()
    user = User(email=email.lower(), password_hash=hash_password(password))
    workspace = Workspace(
        name=f"{email.split('@')[0]}'s workspace"[:120],
        monthly_runs=settings.default_monthly_runs,
        monthly_tokens=settings.default_monthly_tokens,
    )
    db.add_all([user, workspace])
    db.flush()
    db.add(Membership(user_id=user.id, workspace_id=workspace.id))
    return user, workspace


def main(argv: list[str]) -> int:
    try:
        email = TypeAdapter(EmailStr).validate_python(argv[1] if len(argv) == 2 else "")
    except ValidationError:
        print("Usage: python -m app.accounts you@example.com", file=sys.stderr)
        return 2
    password = getpass("Password: ")
    if len(password) < MIN_PASSWORD:
        print(f"Use at least {MIN_PASSWORD} characters.", file=sys.stderr)
        return 1
    try:
        with transaction() as db:
            create_account(db, email, password)
    except IntegrityError:
        print("That email already has an account.", file=sys.stderr)
        return 1
    print(f"Created {email.lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
