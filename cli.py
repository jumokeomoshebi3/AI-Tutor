import os 
import sys 
import argparse
import ollama
from src.tutor import TutorSession, detect_mode, estimate_tokens, build_system_prompt, TutoringMode 

Model = "llama3.2"
Max_tokens = 1024

BANNER = """
╔══════════════════════════════════════════════════╗
║        🐍  PyTutor AI — Python Tutor             ║
║   Type 'help' for commands, 'quit' to exit       ║
╚══════════════════════════════════════════════════╝
"""
HELP_TEXT = """
Available commands:
  help          Show this help message
  mode <name>   Switch tutoring mode:
                  auto     — detect from your message (default)
                  explain  — concept explainer
                  example  — code examples
                  debug    — error debugger
                  exercise — create exercises
                  feedback — give feedback
  stats         Show token usage and cost
  clear         Clear conversation history
  quit / exit   Exit the tutor

Tip: Paste multi-line code by ending your input with a blank line.
"""
def check_ollama() -> bool:
    try:
        ollama.list()
        return True
    except Exception:
        return False


def list_models() -> list[str]:
    try:
        result = ollama.list()
        models = result.get("models", []) if isinstance(result, dict) \
                 else getattr(result, "models", [])
        names = []
        for m in models:
            name = m.get("name", "") if isinstance(m, dict) else getattr(m, "name", "")
            if name:
                names.append(name)
        return names
    except Exception:
        return []
    

def get_multiline_input(prompt: str = "You: ") -> str:
    print(prompt, ends="", flush=True)
    first = input()
    if not first.strip():
        return ""
    # Detect multi line paste def, for, while or ```
    if any(kw in first for kw in ("def ", "for ", "while ", "```", "import ")):
        lines = [first]
        print(" (multi-line mode: Press Enter twice to send)" )
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        return "\n".join(lines)
    return first

def chat(model: str, default_mode: str = "auto") -> None:
    # Check Ollama is running
    if not check_ollama():
        print("❌ Ollama is not running.")
        print("   1. Download it at: https://ollama.com")
        print("   2. Install and open Ollama")
        print(f"   3. Run: ollama pull {model}")
        sys.exit(1)

    session = TutorSession()
    current_mode = default_mode
    current_model = model

    print(BANNER)
    print(f"Model: {current_model}  |  Mode: {current_mode}")
    print(f"Cost:  $0.00 — running locally!")
    print("─" * 52)

    while True:
        try:
            user_input = get_multiline_input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! Keep coding! 🐍")
            print(session.summary())
            break

        if not user_input:
            continue 

        low = user_input.lower()

        if low in ("quit", "exit"):
            print("\nGoodbye! Keep coding! 🐍")
            print(session.summary())
            break

        if low == "help":
            print(HELP_TEXT)
            continue

        if low == "stats":
            print(f"\n{session.summary()}")
            continue

        if low == "clear":
            session.clear()
            print("✅ Conversation cleared.")
            continue

        if low == "models":
            available = list_models()
            if available:
                print("\nAvailable models:")
                for m in available:
                    marker = " ← current" if m == current_model else ""
                    print(f"  • {m}{marker}")
            else:
                print("No models found. Run: ollama pull llama3.2")
            continue

        if low.startswith("model "):
            new_model = user_input.split(None, 1)[1].strip()
            current_model = new_model
            print(f"✅ Switched to model: {current_model}")
            continue

        if low.startswith("mode "):
            new_mode = user_input.split(None, 1)[1].strip()
            valid = ("auto", "explain", "example", "debug", "exercise", "feedback")
            if new_mode in valid:
                current_mode = new_mode
                print(f"✅ Mode switched to: {current_mode}")
            else:
                print(f"❌ Unknown mode. Valid: {', '.join(valid)}")
            continue

        effective_mode: TutoringMode = (
            detect_mode(user_input) if current_mode == "auto"
            else current_mode
        )
        system = build_system_prompt(effective_mode)
        
        messages = [{"role": "system", "content": system}]
        messages += session.get_history()
        messages.append({"role": "user", "content": user_input})

        in_tokens = estimate_tokens(system + user_input)

        print(f"\n🐍 PyTutor [{effective_mode}] ({current_model}):")
        print("─" * 52)

        try:
            full_reply = ""
            stream = ollama.chat(
                model=current_model,
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                delta = (
                    chunk.get("message", {}).get("content", "")
                    if isinstance(chunk, dict)
                    else getattr(getattr(chunk, "message", None), "content", "")
                )
                if delta:
                    print(delta, end="", flush=True)
                    full_reply += delta

            print()  # newline after streamed response

        except ollama.ResponseError as e:
            if "model" in str(e).lower():
                print(f"\n❌ Model '{current_model}' not found.")
                print(f"   Run: ollama pull {current_model}")
            else:
                print(f"\n❌ Error: {e}")
            continue
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            continue

        out_tokens = estimate_tokens(full_reply)
        print("─" * 52)
        print(f"🔢 ~{in_tokens} input + ~{out_tokens} output = ~{in_tokens + out_tokens} tokens  |  cost: $0.00")

        session.add_user_message(user_input)
        session.add_assistant_message(full_reply)
        session.record_usage(in_tokens, out_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PyTutor AI — Python tutoring powered by Ollama (free & local)"
    )
    parser.add_argument(
        "--model", default= Model,
        help=f"Ollama model to use (default: {Model}). Run 'ollama list' to see available models."
    )
    parser.add_argument(
        "--mode", default="auto",
        choices=["auto", "explain", "example", "debug", "exercise", "feedback"],
        help="Starting tutoring mode (default: auto)"
    )
    args = parser.parse_args()
    chat(model=args.model, default_mode=args.mode)


if __name__ == "__main__":
    main()
