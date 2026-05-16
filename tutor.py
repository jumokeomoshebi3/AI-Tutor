import re 
from dataclasses import dataclass, field 
from typing import Literal

TutoringMode = Literal["explain", "example", "debug", "exercise", "feedback"]
INPUT_PRICE_PER_M = 3.00
OUTPUT_PRICE_PER_M = 15.00

# Mode detection
keywords: dict[TutoringMode, list[str]] = {
    "debug": ["error", "traceback", "why doesn", "bug", "fix my", "not work",
             "syntaxerror", "nameerror", "typeerror", "indexerror", "valueerror"],
    "exercise": ["exercise", "practice", "problem", "challenge", "quiz", "give me a task"], 
    "explain": ["explain", "what is", "how does", "what are", "tell me about", "describe", 
                "difference between", "when should i" ],
    "example": ["show me", "example", "demo", "sample", "give me an example"],
    "feedback": ["feedback", "check my", "is this right", "review my", "grade my",
                 "how did i do", "correct my"],
}

code_pattern = re.compile(
    r"(def |for |while |if __|import |from .+ import|print\(|=\s*\[|=\s*{)",
)

def detect_mode(text:str) ->TutoringMode:
    """
    Classify the useer's  message into one of the five tutoring modes.
    
    Priority order: debug > exercise > explain > example > feedback.
    Falls back to 'explain' for general questions.
    """
    lower = text.lower()
    for mode_name in ("debug", "exercise", "example", "feedback"):
        if any(kw in lower for kw in keywords[mode_name]):
            return mode_name
        if code_pattern.search(text):
            return "debug"
    return "explain"