import streamlit as st
import ollama
import time 
from src.tutor_core import (
    TutorSession, detect_mode, build_system_prompt,
    estimate_tokens, TutoringMode
)

st.set_page_config(
    page_title = "PyTutor AI",
    layout="centered",
)

st.markdown("""
          <style>
.stApp { max-width: 780px; margin: 0 auto; }
.mode-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 6px;
}
.mode-explain  { background:#EAF3DE; color:#3B6D11; }
.mode-example  { background:#E6F1FB; color:#185FA5; }
.mode-debug    { background:#FCEBEB; color:#A32D2D; }
.mode-exercise { background:#FAEEDA; color:#854F0B; }
.mode-feedback { background:#F4C0D1; color:#72243E; }
.token-info { font-size: 11px; color: #888; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)  

Recommended_models = [
    "llama3.2",       # Best overall — recommended
    "llama3.2:1b",   # Smaller/faster — good for 4GB RAM
    "mistral",        # Great for code
    "phi3",           # Very lightweight
    "gemma2",         # Google's open model
]

Modes = {
    "auto": "Auto-detect",
    "explain": "Concept Explainer",
    "example": "Code Examples",
    "debug": "Error Debugger",
    "exercise": "Practice Exercise Creator",
    "feedback": "Feedback Provider",
}

#session state 
if "session" not in st.session_state:
    st.session_state.session = TutorSession()
if "messages" not in st.session_state:
    st.session_state.messages = []

def mode_label(mode: str) -> str:
    return {
        "explain":  "📖 Concept Explainer",
        "example":  "💻 Code Examples",
        "debug":    "🐛 Error Debugger",
        "exercise": "🎯 Exercise Creator",
        "feedback": "⭐ Feedback Provider",
    }.get(mode, mode)


def get_available_models() -> list[str]:
    """Return list of models currently pulled in Ollama."""
    try:
        result = ollama.list()
        # ollama.list() returns an object with a 'models' attribute
        models = result.get("models", []) if isinstance(result, dict) else getattr(result, "models", [])
        names = []
        for m in models:
            name = m.get("name", "") if isinstance(m, dict) else getattr(m, "name", "")
            if name:
                names.append(name)
        return names if names else Recommended_models
    except Exception:
        return Recommended_models


def check_ollama_running() -> bool:
    """Check if Ollama server is reachable."""
    try:
        ollama.list()
        return True
    except Exception:
        return False


def get_response(model: str, user_input: str, mode: str, history: list[dict]):
    """
    Call Ollama chat API with streaming.
    Returns (full_reply, input_tokens, output_tokens, used_mode).
    """
    effective_mode: TutoringMode = (
        detect_mode(user_input) if mode == "auto" else mode  # type: ignore[assignment]
    )
    system = build_system_prompt(effective_mode)

    messages = [{"role": "system", "content": system}]
    messages += history
    messages.append({"role": "user", "content": user_input})

    # Estimate input tokens
    full_prompt = system + " ".join(m["content"] for m in messages)
    in_tokens = estimate_tokens(full_prompt)

    # Stream response
    full_reply = ""
    placeholder = st.empty()

    stream = ollama.chat(
        model=model,
        messages=messages,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.get("message", {}).get("content", "") if isinstance(chunk, dict) \
                else getattr(getattr(chunk, "message", None), "content", "")
        if delta:
            full_reply += delta
            placeholder.markdown(full_reply + "▌")

    placeholder.markdown(full_reply)
    out_tokens = estimate_tokens(full_reply)

    return full_reply, in_tokens, out_tokens, effective_mode

#sidebar
with st.sidebar:
    st.title("PyTutor AI")
    st.markdown('<span class="offline-badge">🖥️ Runs 100% locally — no internet needed</span>',
                unsafe_allow_html=True)

    st.divider()

    ollama_ok = check_ollama_running()
    if ollama_ok:
        st.success("✅ Ollama is running")
    else:
        st.error("❌ Ollama not detected")
        st.markdown("""
        **To fix this:**
        1. Download Ollama at [ollama.com](https://ollama.com)
        2. Install and open it
        3. In your terminal, run: `ollama pull llama3.2`
        4. Refresh this page
        """)

    st.divider()

    mode = st.selectbox(
        "Tutoring Mode",
        options=list(Modes.keys()),
        format_func=lambda k: Modes[k],
        help="Auto-detect picks the right mode based on your message.",
    )

    st.divider()

    available = get_available_models()
    model = st.selectbox(
        "Model",
        options=available,
        help="Select a model you have already pulled with 'ollama pull <name>'",
    )

    st.caption("💡 Recommended: `llama3.2` (best quality) or `llama3.2:1b` (faster/less RAM)")

    if st.button("⬇️ How to pull a model", use_container_width=True):
        st.info("Open a terminal and run:\n\n`ollama pull llama3.2`\n\nThen refresh this page.")

    st.divider()

    session: TutorSession = st.session_state.session
    st.subheader("📊 Session Stats")
    col1, col2 = st.columns(2)
    col1.metric("Turns", session.turn_count)
    col2.metric("Tokens", f"{session.usage.total_tokens:,}")
    st.metric("API Cost", "$0.00 — always free!")
    st.caption(f"Input: {session.usage.input_tokens:,} | Output: {session.usage.output_tokens:,}")

    st.divider()
    st.subheader("💡 Quick Prompts")
    quick_prompts = [
        "Explain what a Python list is",
        "Show me an example of a for loop",
        "Give me an exercise about functions",
        "Why does this error happen: NameError: x is not defined",
        "Explain the difference between a list and a tuple",
        "Show me how to use a while loop",
        "Give me a beginner exercise about dictionaries",
        "Explain what return does in a function",
    ]
    for prompt in quick_prompts:
        if st.button(prompt, use_container_width=True, key=f"qp_{prompt[:20]}"):
            st.session_state["pending_prompt"] = prompt

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session.clear()
        st.rerun()

#main chat 
st.title("🐍 Python AI Tutor")
st.caption("100% free · runs locally · no API key · no internet needed after setup")

st.markdown(
    '<div class="free-banner">✅ Powered by Ollama — completely free, runs on your computer</div>',
    unsafe_allow_html=True
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🐍"):
        if msg["role"] == "assistant":
            if "mode_used" in msg:
                st.markdown(
                    f'<span class="mode-badge mode-{msg["mode_used"]}">'
                    f'{mode_label(msg["mode_used"])}</span>',
                    unsafe_allow_html=True,
                )
            st.markdown(msg["content"])
            if "tokens" in msg:
                in_t, out_t = msg["tokens"]
                st.markdown(
                    f'<div class="token-info">🔢 ~{in_t} input + ~{out_t} output '
                    f'= ~{in_t + out_t} tokens &nbsp;|&nbsp; cost: $0.00</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(msg["content"])

user_input = None
if "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")
else:
    user_input = st.chat_input("Ask about Python, paste code to debug, or request an exercise...")

if user_input:
    if not ollama_ok:
        st.error("⚠️ Ollama is not running. Please start it and refresh the page.")
        st.stop()

    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant", avatar="🐍"):
        try:
            reply, in_tokens, out_tokens, used_mode = get_response(
                model, user_input, mode,
                st.session_state.session.get_history()
            )
        except Exception as e:
            st.error(f"Error: {e}\n\nMake sure Ollama is running and the model '{model}' is pulled.")
            st.stop()

        # Update session
        st.session_state.session.add_user_message(user_input)
        st.session_state.session.add_assistant_message(reply)
        st.session_state.session.record_usage(in_tokens, out_tokens)

        st.markdown(
            f'<span class="mode-badge mode-{used_mode}">{mode_label(used_mode)}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="token-info">🔢 ~{in_tokens} input + ~{out_tokens} output '
            f'= ~{in_tokens + out_tokens} tokens &nbsp;|&nbsp; cost: $0.00</div>',
            unsafe_allow_html=True,
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "mode_used": used_mode,
        "tokens": (in_tokens, out_tokens),
    })

    st.rerun()