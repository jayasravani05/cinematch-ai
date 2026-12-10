"""Authentication routes: register, login, current user."""

import sqlite3
from fastapi import APIRouter, Depends, HTTPException, status

from backend import database
from backend.schemas import AuthResponse, UserLoginRequest, UserPublic, UserRegisterRequest
from backend.security import create_access_token, get_current_user, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _to_public(user: dict) -> UserPublic:
    return UserPublic(
        id=user["id"],
        username=user["username"],
        email=user["email"],
        display_name=user["display_name"],
        created_at=user["created_at"],
    )


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegisterRequest):
    existing_username = database.get_user_by_identifier(payload.username)
    if existing_username:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username is already taken.",
        )
    existing_email = database.get_user_by_identifier(payload.email)
    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    pw_hash = hash_password(payload.password)
    try:
        user = database.create_user(
            username=payload.username,
            email=payload.email,
            password_hash=pw_hash,
            display_name=payload.display_name,
            favourite_genres=payload.favourite_genres,
            preferred_languages=payload.preferred_languages,
        )
    except sqlite3.IntegrityError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username or email already exists.",
        ) from e

    token = create_access_token(user["id"], user["username"])
    return AuthResponse(access_token=token, user=_to_public(user))


@router.post("/login", response_model=AuthResponse)
def login(payload: UserLoginRequest):
    user = database.get_user_by_identifier(payload.identifier)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
        )
    token = create_access_token(user["id"], user["username"])
    return AuthResponse(access_token=token, user=_to_public(user))


@router.get("/me", response_model=UserPublic)
def me(current_user: dict = Depends(get_current_user)):
    return _to_public(current_user)
