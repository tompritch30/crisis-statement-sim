import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_commit_msg.py"


def run_hook(tmp_path: Path, message: str) -> subprocess.CompletedProcess[str]:
    msg_file = tmp_path / "COMMIT_EDITMSG"
    msg_file.write_text(message, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(msg_file)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "message",
    [
        "feat(llm): add cached backend\n\nCo-Authored-By: A Person <a@example.com>\n",
        "fix: handle empty repeats",
        "chore!: drop python 3.11",
        "docs(stats): explain the clustered bootstrap",
        "Merge branch 'spike'",
        "# comment line git adds\ntest: cover repeat agreement",
    ],
)
def test_accepts_short_conventional_subjects(tmp_path: Path, message: str) -> None:
    assert run_hook(tmp_path, message).returncode == 0


@pytest.mark.parametrize(
    "message",
    [
        "added stuff",
        "feat add backend",
        "feature: add backend",
        "feat(LLM): uppercase scope",
        "feat: ",
        "",
        "feat: " + "x" * 45,
        "feat: add backend\n\nThis body explains far too much.\n",
        "feat: add backend\n\nWhy: a body line dressed as a trailer.\n",
    ],
)
def test_rejects_long_subjects_bodies_and_non_conventional(tmp_path: Path, message: str) -> None:
    result = run_hook(tmp_path, message)
    assert result.returncode == 1
    assert "commit" in result.stderr
