
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
import pymongo
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr, Field
from pwdlib import PasswordHash
from pymongo.errors import ConfigurationError, DuplicateKeyError, PyMongoError

# Load environment variables from the project .env file.
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

logger = logging.getLogger("agrigpt.auth")

# ============================================================
# CONFIGURATION
# ============================================================

MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "agrigpt")
JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

# Authentication routes will appear under the Authentication
# section in Swagger UI.
router = APIRouter(prefix="/auth", tags=["Authentication"])

security = HTTPBearer(auto_error=False)
pwd_context = PasswordHash.recommended()

_mongo_client: Optional[pymongo.MongoClient] = None


# ============================================================
# DATABASE UTILITIES
# ============================================================

def get_db():
    """Lazily initialize and return the MongoDB database."""

    global _mongo_client

    if not MONGODB_URI:
        logger.error("MONGODB_URI is not configured.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="MONGODB_URI is not set in the environment variables.",
        )

    try:
        if _mongo_client is None:
            _mongo_client = pymongo.MongoClient(
                MONGODB_URI,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
            )

            # Verify that MongoDB is reachable.
            _mongo_client.admin.command("ping")

            db = _mongo_client[MONGODB_DATABASE]

            # Enforce unique email addresses.
            db.users.create_index("email", unique=True)

        return _mongo_client[MONGODB_DATABASE]

    except (ConfigurationError, PyMongoError) as exc:
        logger.exception("Failed to connect to MongoDB.")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to connect to MongoDB. Check your connection settings.",
        ) from exc


# ============================================================
# PASSWORD HASHING
# ============================================================

def hash_password(password: str) -> str:
    """Hash a password before storing it in MongoDB."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a supplied password against its stored hash."""

    if not hashed_password:
        return False

    try:
        return pwd_context.verify(plain_password, hashed_password)
    except (ValueError, TypeError):
        return False


# ============================================================
# JWT HELPERS
# ============================================================

def create_access_token(
    data: dict[str, Any],
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed JWT access token."""

    if not JWT_SECRET or len(JWT_SECRET) < 32:
        logger.error("JWT_SECRET is missing or too short.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JWT_SECRET must be configured with a long random secret.",
        )

    to_encode = data.copy()

    now = datetime.now(timezone.utc)

    expire = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=JWT_EXPIRE_MINUTES)
    )

    to_encode.update({
        "iat": now,
        "exp": expire,
    })

    return jwt.encode(
        to_encode,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and validate a JWT access token."""

    if not JWT_SECRET or len(JWT_SECRET) < 32:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JWT_SECRET is not configured correctly.",
        )

    try:
        return jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
        )

    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session has expired. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


# ============================================================
# PYDANTIC SCHEMAS
# ============================================================

class UserRegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=100)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: Optional[str] = None
    created_at: Optional[str] = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


# ============================================================
# AUTHENTICATION DEPENDENCY
# ============================================================

def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> dict[str, Any]:
    """Retrieve the authenticated user from a Bearer token."""

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please log in to continue.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)

    email = payload.get("sub")

    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    db = get_db()

    try:
        user = db.users.find_one({"email": email})

    except PyMongoError as exc:
        logger.exception("Failed to retrieve authenticated user.")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to retrieve user information.",
        ) from exc

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "id": str(user["_id"]),
        "email": user["email"],
        "full_name": user.get("full_name"),
        "created_at": user.get("created_at"),
    }


# ============================================================
# REGISTER
# ============================================================

@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
def register_user(request: UserRegisterRequest):
    """Register a new user and return an access token."""

    db = get_db()
    email_clean = str(request.email).strip().lower()

    try:
        existing = db.users.find_one({"email": email_clean})

        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        created_at = datetime.now(timezone.utc).isoformat()

        user_doc = {
            "email": email_clean,
            "password_hash": hash_password(request.password),
            "full_name": (
                request.full_name.strip()
                if request.full_name and request.full_name.strip()
                else None
            ),
            "created_at": created_at,
        }

        result = db.users.insert_one(user_doc)
        user_id = str(result.inserted_id)

    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    except PyMongoError as exc:
        logger.exception("Error while registering user.")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error during registration.",
        ) from exc

    access_token = create_access_token({
        "sub": email_clean,
        "uid": user_id,
    })

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=JWT_EXPIRE_MINUTES * 60,
        user=UserResponse(
            id=user_id,
            email=email_clean,
            full_name=user_doc["full_name"],
            created_at=created_at,
        ),
    )


# ============================================================
# LOGIN
# ============================================================

@router.post("/login", response_model=TokenResponse)
def login_user(request: UserLoginRequest):
    """Authenticate a user using email and password."""

    db = get_db()
    email_clean = str(request.email).strip().lower()

    try:
        user = db.users.find_one({"email": email_clean})

    except PyMongoError as exc:
        logger.exception("Error during login lookup.")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database error during login.",
        ) from exc

    if not user or not verify_password(
        request.password,
        user.get("password_hash", ""),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = str(user["_id"])

    access_token = create_access_token({
        "sub": email_clean,
        "uid": user_id,
    })

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=JWT_EXPIRE_MINUTES * 60,
        user=UserResponse(
            id=user_id,
            email=email_clean,
            full_name=user.get("full_name"),
            created_at=user.get("created_at"),
        ),
    )


# ============================================================
# CURRENT USER PROFILE
# ============================================================

@router.get("/me", response_model=UserResponse)
def get_me(
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """Return the authenticated user's profile."""

    return UserResponse(**current_user)


# ============================================================
# LOGOUT
# ============================================================

@router.post("/logout")
def logout_user(
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """
    Validate the current session and confirm logout.

    The client must delete its locally stored access token.
    This endpoint does not revoke an already issued JWT.
    """

    return {
        "message": "Logout successful. Please clear your saved access token.",
    }
