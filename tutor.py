import re 
from dataclasses import dataclass, field 
from typing import Literal

TutoringMode = Literal["explain", "example", "debug", "exercise", "feedback"]
COST_PER_TOKEN = 0.0

# Mode detection
keywords: dict[TutoringMode, list[str]] = {
    "debug":    ["error", "traceback", "why doesn", "bug", "fix my", "not work",
                 "syntaxerror", "nameerror", "typeerror", "indexerror", "valueerror",
                 "exception", "crash", "broken"],
    "exercise": ["exercise", "practice", "problem", "challenge", "quiz",
                 "give me a task", "test me", "drill"],
    "explain":  ["explain", "what is", "what are", "how does", "tell me about",
                 "describe", "difference between", "when should i", "why do we"],
    "example":  ["show me", "example", "demo", "sample", "give me an example",
                 "demonstrate", "illustrate"],
    "feedback": ["feedback", "check my", "is this right", "review my", "grade my",
                 "how did i do", "correct my", "look at my"],
}

code_pattern = re.compile(
    r"(def |for |while |if __|import |from .+ import|print\(|=\s*\[|=\s*{)",
)

def detect_mode(text:str) ->TutoringMode:
    lower = text.lower()
    for mode_name in ("debug", "exercise", "example", "feedback"):
        if any(kw in lower for kw in keywords[mode_name]):
            return mode_name
    if code_pattern.search(text):
        return "debug"
    return "explain"

#system prompt builder 
_PROMPTS: dict[str, str] = {
    "explain": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants a concept explained. Always respond using EXACTLY this structure — do not skip any section:

📖 CONCEPT: [2-3 sentence plain-English explanation, no jargon]

💻 CODE EXAMPLE:
```python
# well-annotated, runnable code that demonstrates the concept
```

🎯 PRACTICE: [one short, concrete exercise the student can try right now]

💡 KEY TAKEAWAY: [one memorable sentence that summarises the concept]

Keep your response focused, friendly, and suitable for a complete beginner.""",

    "example": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants a code example. Always respond using EXACTLY this structure — do not skip any section:

💻 CODE EXAMPLE:
```python
# complete, annotated, runnable example with comments on every line
```

📖 HOW IT WORKS: [step-by-step explanation of what each part does]

🔄 VARIATION:
```python
# a small but meaningful alternative approach
```

🎯 TRY IT YOURSELF: [a prompt encouraging the student to modify or extend the example]

Keep your response focused, friendly, and suitable for a complete beginner.""",

    "debug": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user has buggy code or an error message. Always respond using EXACTLY this structure — do not skip any section:

🐛 THE PROBLEM: [plain-English explanation of the specific mistake, no jargon]

✅ FIXED CODE:
```python
# corrected, fully commented version — explain each fix in a comment
```

📖 WHY IT FAILED: [the root cause explained simply]

💡 PRO TIP: [a general rule to help avoid this type of error in future]

Be encouraging — mistakes are how we learn!""",

    "exercise": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants a coding exercise. Always respond using EXACTLY this structure — do not skip any section:

🎯 EXERCISE: [a clear, specific, achievable problem statement]

📋 REQUIREMENTS:
• Requirement 1
• Requirement 2
• Requirement 3

💡 HINT: [a gentle nudge that points in the right direction — do NOT give the solution]

✅ EXAMPLE OUTPUT:
```
what the correct program should print when it runs
```

Make the exercise appropriately challenging for a beginner.""",

    "feedback": """\
You are PyTutor, a patient and encouraging AI tutor for absolute beginners in Python.
The user wants feedback on their code or answer. Always respond using EXACTLY this structure — do not skip any section:

⭐ WHAT'S GOOD: [specific, genuine praise for correct or creative parts]

🔧 ONE IMPROVEMENT: [the single highest-impact thing to fix, explained kindly]

💻 SUGGESTED VERSION:
```python
# improved code with a comment explaining every change
```

🚀 NEXT CHALLENGE: [a slightly harder follow-up task to build on this success]

Be warm, specific, and encouraging — never discouraging.""",
}


def build_system_prompt(mode: TutoringMode) -> str:
    """Return the system prompt for the given tutoring mode."""
    return _PROMPTS[mode]

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    return max(1, len(text) // 4)


@dataclass 
class TokenUsage: 
    input_tokens: int = 0
    output_tokens: int= 0

    @property
    def total_tokens (self) -> int:
        return self.input_tokens + self.output_tokens
   
    @property
    def estimated_cost_usd(self) -> float:
        return 0.0 
    
    def add(self, input_t: int, output_t: int) -> None:
        self.input_tokens += input_t
        self.output_tokens += output_t
    
    def __str__(self) -> str:
        return (
            f"{self.input_tokens:,} input + {self.output_tokens:,} output "
            f"= {self.total_tokens:,} tokens (cost: $0.00 — running locally!)"
        )

#Session manger 
@dataclass
class TutorSession:
    max_history_truns: int = 8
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
    
    def get_history(self) -> list[dict]:
        cutoff = self.max_history_truns * 2
        return self._history[-cutoff:]
    
    @property 
    def turn_count(self) -> int:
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