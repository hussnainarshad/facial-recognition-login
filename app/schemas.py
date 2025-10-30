from pydantic import BaseModel


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    similarity: float


class RegisterResponse(BaseModel):
    username: str
    message: str

