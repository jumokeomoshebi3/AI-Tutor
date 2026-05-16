import os 
import sys 
import argparse
import anthropic 
from src.tutor import TutorSession, detect_mode, build_system_prompt, TutoringMode 

Model = "claude-sonnet-4-20250514"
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

def chat(api_key: str, default_mode: str = "auto") -> None:
    os.environ["ANTHROPIC_API_KEY"]= api_key
    client = anthropic.Anthropic()
    session = TutorSession()
    current_mode = default_mode

    print(BANNER)
    print(f"Mode: {current_mode} | Model: {Model}")
    print("-" * 52)

    while True:
        try:
            user_input = get_multiline_input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting PyTutor. Goodbye!")
            break

        if not user_input:
            continue 

        if user_input.lower() == "help":
            print(HELP_TEXT)
            continue

        if user_input.lower() == "stats":
            print(f"\n{session.summary()}")
            continue

        if user_input.lower() == "clear":
            session.clear()
            print("\nConversation history cleared.")
            continue

        if user_input.lower().startswith("mode "):
            new_mode = user_input.split(None, 1)[1].strip()
            valid = ("auto", "explain", "example", "debug", "exercise", "feedback")
            if new_mode in valid:
                current_mode = new_mode
                print(f"Mode switched to: {current_mode}")
            else:
                print(f"Unkown mode '{new_mode}'. Valid modes: {', '.join(valid)}")
                continue 

        effective_mode: TutoringMode = (
            detect_mode(user_input) if current_mode == "auto"
            else current_mode
        )
        system = build_system_prompt(effective_mode)
        session.add_user_message(user_input)

        print(f"Pytutor [{effective_mode}]:", flush=True)
        print("-" * 52)

        try:
            response = client.messages.create(
                model = Model, 
                max_tokens = Max_tokens,
                system=system,
                messages =session.get_api_messages()
            )
        except anthropic.ApiError as e:
            print(f"API Error: {e}")
            continue

        reply = response.content[0].text
        in_t = response.usage.input_tokens
        out_t = response.usage.output_tokens

        print(reply)
        print("-" * 52)

        session.add_assistant_message(reply)
        session.record_usage(in_t, out_t)

def main() -> None:
    parser = argparse.ArgumentParser(description="PyTutor AI - Interactive Python Tutor CLI")
    parser.add_argument("--api-key", default= os.environ.get("ANTHROPIC_API_KEY", ""),
                        help= "Anthropic API key (can also be set via ANTHROPIC_API_KEY environment variable)") 
    parser.add_argument("--mode", default="auto",
                        choices=["auto", "explain", "example", "debug", "exercise", "feedback"],
                        help="Starting tutoring mode (default: auto)")
    args = parser.parse_args()


    if not args.api_key:
        print("Error: No API key found. Set ANTHROPIC_API_KEY or pass --api-key.")
        sys.exit(1)

    chat(api_key=args.api_key, default_mode=args.mode)

if __name__ == "__main__":    main()
