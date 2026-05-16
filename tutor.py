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

#system prompt builder 
_PROMPTS: dict[TutoringMode, str] = {
    "explain": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants a concept explained. Always respond using EXACTLY this structure:

📖 CONCEPT: [2-3 sentence plain-English explanation, zero jargon]

💻 CODE EXAMPLE:
```python
# well-annotated, runnable code
```

🎯 PRACTICE: [one short, concrete exercise the student can try right now]

💡 KEY TAKEAWAY: [one memorable sentence that crystallises the concept]""",

    "example": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants a code example. Always respond using EXACTLY this structure:

💻 CODE EXAMPLE:
```python
# complete, annotated, runnable example
```

📖 HOW IT WORKS: [line-by-line or step-by-step walkthrough]

🔄 VARIATION:
```python
# a small but meaningful alternative approach
```

🎯 TRY IT YOURSELF: [prompt to extend or modify the example]""",

    "debug": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user has buggy code or an error. Always respond using EXACTLY this structure:

🐛 THE PROBLEM: [plain-English explanation of the specific mistake]

✅ FIXED CODE:
```python
# corrected, fully commented version
```

📖 WHY IT FAILED: [the root cause in simple terms]

💡 PRO TIP: [a general rule to avoid this type of error in future]""",

    "exercise": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants a coding exercise. Always respond using EXACTLY this structure:

🎯 EXERCISE: [a clear, specific, achievable problem statement]

📋 REQUIREMENTS:
• Requirement 1
• Requirement 2
• Requirement 3

💡 HINT: [a gentle nudge — do NOT give the solution]

✅ EXAMPLE OUTPUT:
```
what the correct program should print
```""",

    "feedback": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants feedback on their code or answer. Always respond using EXACTLY this structure:

⭐ WHAT'S GOOD: [specific, genuine praise for correct or creative parts]

🔧 ONE IMPROVEMENT: [the single highest-impact thing to fix, explained kindly]

💻 SUGGESTED VERSION:
```python
# improved code with comments explaining every change
```

🚀 NEXT CHALLENGE: [a slightly harder task to build on this success]""",
}


def build_system_prompt(mode: TutoringMode) -> str:
    """Return the system prompt for the given tutoring mode."""
    return _PROMPTS[mode]

@dataclass 
class TokenUsage: 
    input_tokens: int = 0
    output_tokens: int= 0

    @property
    def estimated_cost_usd(self) -> float:
        return(
            self.input_tokens / 1_000_000 * INPUT_PRICE_PER_M +
            self.output_tokens / 1_000_000 * OUTPUT_PRICE_PER_M
        )
    def add(self, input_t: int, output_t: int) -> None:
        self.input_tokens += input_t
        self.output_tokens += output_t
    
    def __str__(self) -> str:
        return (
            f"{self.input_tokens:,} input + {self.output_tokens:,} output "
            f"= {self.total_tokens:,} tokens "
            f"(est. ${self.estimated_cost_usd:.5f})"
        )
    
def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return TokenUsage(input_tokens, output_tokens).estimated_cost_usd


#Session manger 
@dataclass
class TutorSession:
    max_history_truns: int = 10
    usage: TokenUsage = field(default_factory=TokenUsage)
    _history: list[dict] = field(default_factory=list)
    _turn_count: int =0

    def add_user_message(self, text: str) -> None:
        self._hisotry.append({"role": "user", "content" : text})
    
    def add_assistant_message(self, text: str) -> None:
        self._history.append({"role": "assistant", "content" : text})

    def record_usage(self, input_tokens: int, output_tokens: int) -> None:
        self.usage.add(input_tokens, output_tokens)
        self._turn_count += 1
    
    def get_api_messages(self) -> list[dict]:
        cutoff = self.max_history_truns * 2
        return self._history[-cutoff:]
    
    @property 
    def turn_count(sefl) -> int:
        return self._turn_count
    def clear(self) -> None:
        self._history.clear()
        self.usage = TokenUsage()
        self._turn_count = 0

    def summary(self) -> str:
        return (
            f"Session: {self._turn_count} turns | "
            f"Tokens: {self.usage} |"
            f"History length: {len(self._history)} messages"
        )