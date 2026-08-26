from fastapi import FastAPI
from pydantic import BaseModel

from src.generation import ask_question


app = FastAPI()


class QuestionRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.post("/ask")
def ask(request: QuestionRequest):
    result = ask_question(request.question)
    return result