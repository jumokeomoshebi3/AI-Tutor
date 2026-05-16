
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.tutor import (
    detect_mode, build_system_prompt, estimate_tokens,
    TokenUsage, TutorSession,
)


# ── detect_mode ───────────────────────────────────────────────────────────────
class TestDetectMode:
    def test_explain_keywords(self):
        assert detect_mode("Explain what a for loop is") == "explain"
        assert detect_mode("What is a dictionary?") == "explain"
        assert detect_mode("How does a function work?") == "explain"
        assert detect_mode("Tell me about variables") == "explain"

    def test_example_keywords(self):
        assert detect_mode("Show me an example of a class") == "example"
        assert detect_mode("Give me an example of recursion") == "example"
        assert detect_mode("Demonstrate how lists work") == "example"

    def test_debug_keywords(self):
        assert detect_mode("I have an error in my code") == "debug"
        assert detect_mode("There's a NameError in my script") == "debug"
        assert detect_mode("Why doesn't my code work?") == "debug"
        assert detect_mode("My code keeps crashing") == "debug"

    def test_debug_code_heuristic(self):
        assert detect_mode("def greet(name):\n    print('Hello' + name") == "debug"
        assert detect_mode("for i in range(10): print(i)") == "debug"
        assert detect_mode("class Dog:\n    pass") == "debug"

    def test_exercise_keywords(self):
        assert detect_mode("Give me an exercise about loops") == "exercise"
        assert detect_mode("I want a practice problem") == "exercise"
        assert detect_mode("Quiz me on dictionaries") == "exercise"
        assert detect_mode("Test me on functions") == "exercise"

    def test_feedback_keywords(self):
        assert detect_mode("Can you give me feedback on my code?") == "feedback"
        assert detect_mode("Check my solution") == "feedback"
        assert detect_mode("Is this right?") == "feedback"
        assert detect_mode("Review my answer") == "feedback"

    def test_fallback_to_explain(self):
        assert detect_mode("Python is interesting") == "explain"
        assert detect_mode("Hello") == "explain"
        assert detect_mode("I want to learn programming") == "explain"

    def test_case_insensitive(self):
        assert detect_mode("EXPLAIN WHAT A LIST IS") == "explain"
        assert detect_mode("EXERCISE ON LOOPS") == "exercise"
        assert detect_mode("SHOW ME AN EXAMPLE") == "example"

    def test_debug_priority_over_explain(self):
        # "explain why error" should detect as debug (debug has priority)
        assert detect_mode("explain why I get this error") == "debug"


# ── build_system_prompt ────────────────────────────────────────────────────────
class TestBuildSystemPrompt:
    def test_all_modes_return_nonempty_string(self):
        for mode in ("explain", "example", "debug", "exercise", "feedback"):
            prompt = build_system_prompt(mode)  # type: ignore
            assert isinstance(prompt, str)
            assert len(prompt) > 100

    def test_explain_has_all_sections(self):
        p = build_system_prompt("explain")
        assert "📖 CONCEPT" in p
        assert "💻 CODE EXAMPLE" in p
        assert "🎯 PRACTICE" in p
        assert "💡 KEY TAKEAWAY" in p

    def test_example_has_all_sections(self):
        p = build_system_prompt("example")
        assert "💻 CODE EXAMPLE" in p
        assert "📖 HOW IT WORKS" in p
        assert "🔄 VARIATION" in p
        assert "🎯 TRY IT YOURSELF" in p

    def test_debug_has_all_sections(self):
        p = build_system_prompt("debug")
        assert "🐛 THE PROBLEM" in p
        assert "✅ FIXED CODE" in p
        assert "📖 WHY IT FAILED" in p
        assert "💡 PRO TIP" in p

    def test_exercise_has_all_sections(self):
        p = build_system_prompt("exercise")
        assert "🎯 EXERCISE" in p
        assert "📋 REQUIREMENTS" in p
        assert "💡 HINT" in p
        assert "✅ EXAMPLE OUTPUT" in p

    def test_feedback_has_all_sections(self):
        p = build_system_prompt("feedback")
        assert "⭐ WHAT'S GOOD" in p
        assert "🔧 ONE IMPROVEMENT" in p
        assert "💻 SUGGESTED VERSION" in p
        assert "🚀 NEXT CHALLENGE" in p

    def test_all_prompts_mention_python(self):
        for mode in ("explain", "example", "debug", "exercise", "feedback"):
            p = build_system_prompt(mode)  # type: ignore
            assert "Python" in p or "python" in p.lower()

    def test_all_prompts_mention_beginner(self):
        for mode in ("explain", "example", "debug", "exercise", "feedback"):
            p = build_system_prompt(mode)  # type: ignore
            assert "beginner" in p.lower()


# ── estimate_tokens ────────────────────────────────────────────────────────────
class TestEstimateTokens:
    def test_empty_string(self):
        assert estimate_tokens("") == 1  # min value

    def test_short_string(self):
        assert estimate_tokens("hi") == 1

    def test_longer_string(self):
        result = estimate_tokens("a" * 400)
        assert result == 100  # 400 / 4

    def test_proportional(self):
        short = estimate_tokens("hello world")
        long  = estimate_tokens("hello world " * 10)
        assert long > short


# ── TokenUsage ────────────────────────────────────────────────────────────────
class TestTokenUsage:
    def test_initial_state(self):
        u = TokenUsage()
        assert u.input_tokens == 0
        assert u.output_tokens == 0
        assert u.total_tokens == 0

    def test_ollama_is_always_free(self):
        u = TokenUsage(input_tokens=999_999, output_tokens=999_999)
        assert u.estimated_cost_usd == 0.0

    def test_add_accumulates(self):
        u = TokenUsage()
        u.add(100, 200)
        u.add(50, 75)
        assert u.input_tokens == 150
        assert u.output_tokens == 275
        assert u.total_tokens == 425

    def test_str_contains_counts(self):
        u = TokenUsage(input_tokens=500, output_tokens=250)
        s = str(u)
        assert "500" in s
        assert "250" in s
        assert "750" in s

    def test_str_mentions_free(self):
        u = TokenUsage()
        assert "free" in str(u).lower() or "$0" in str(u)


# ── TutorSession ──────────────────────────────────────────────────────────────
class TestTutorSession:
    def test_initial_state(self):
        s = TutorSession()
        assert s.turn_count == 0
        assert s.usage.total_tokens == 0
        assert s.get_history() == []

    def test_add_user_message(self):
        s = TutorSession()
        s.add_user_message("Hello")
        hist = s.get_history()
        assert hist[0]["role"] == "user"
        assert hist[0]["content"] == "Hello"

    def test_add_assistant_message(self):
        s = TutorSession()
        s.add_assistant_message("Hi there!")
        hist = s.get_history()
        assert hist[0]["role"] == "assistant"

    def test_record_usage(self):
        s = TutorSession()
        s.record_usage(100, 200)
        assert s.turn_count == 1
        assert s.usage.input_tokens == 100
        assert s.usage.output_tokens == 200

    def test_clear_resets_everything(self):
        s = TutorSession()
        s.add_user_message("test")
        s.add_assistant_message("reply")
        s.record_usage(100, 200)
        s.clear()
        assert s.turn_count == 0
        assert s.usage.total_tokens == 0
        assert s.get_history() == []

    def test_history_truncation(self):
        s = TutorSession(max_history_turns=3)
        for i in range(6):
            s.add_user_message(f"msg {i}")
            s.add_assistant_message(f"reply {i}")
        # Should only return last 3 turns = 6 messages
        assert len(s.get_history()) == 6

    def test_history_truncation_larger(self):
        s = TutorSession(max_history_turns=2)
        for i in range(10):
            s.add_user_message(f"msg {i}")
            s.add_assistant_message(f"reply {i}")
        assert len(s.get_history()) == 4  # max_history_turns * 2

    def test_summary_contains_key_info(self):
        s = TutorSession()
        s.record_usage(100, 200)
        summary = s.summary()
        assert "turn" in summary.lower()
        assert "token" in summary.lower()

    def test_multiple_turns_accumulate(self):
        s = TutorSession()
        s.record_usage(100, 200)
        s.record_usage(150, 300)
        assert s.turn_count == 2
        assert s.usage.input_tokens == 250
        assert s.usage.output_tokens == 500


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
