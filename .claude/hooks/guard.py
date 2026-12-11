#!/usr/bin/env python3
"""PreToolUse guard for agent sessions in this repo. Fires in every permission mode.

Reads the hook payload from stdin; exits 2 with a reason on stderr to block.
Agents don't push: the author commits each reviewed step to main and pushes it.
As a backstop the guard blocks pushes to main, force pushes, GitHub writes other
than `gh pr create`, history rewrites, secrets, data exfiltration and browser or
desktop control.

Fails closed: an unparseable payload blocks the call.
"""

import json
import re
import sys
from typing import Any

I = re.IGNORECASE

GIT_PREFIX = (
    r"\bgit(?:\s+(?:-[cC]\s+\S+|--(?:git-dir|work-tree|namespace|exec-path|config-env)\s+\S+|"
    r"--[\w-]+(?:=\S+)?|-\w+))*\s+"
)
SECRET_FILE = r"(^|[/\\\s'\"])\.env(?!\.example\b)(\.[\w-]+)?\b"
PROTECTED = (
    r"(\.claude[/\\](hooks\b|settings[\w.]*\.json)|\.git[/\\](hooks|config)\b|\.gitconfig|disableAllHooks)"
)
PROTECTED_WHY = (
    "guardrail files (.claude/hooks, .claude/settings*, .git/hooks, .git/config) are the author's to change"
)
SECRET_VALUE = re.compile(r"sk-ant-[\w-]{10,}|ghp_[\w]{20,}|github_pat_[\w]{20,}|AKIA[0-9A-Z]{16}")

BASH_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            GIT_PREFIX + r"(send-email\b|push\b(?!\s+(?:-u\s+|--set-upstream\s+)?origin\s+"
            r"(?!main\b|master\b|HEAD\b)[\w./-]+\s*(?:$|[;&|])))"
        ),
        "agents don't push to main or force-push; the author pushes main",
    ),
    (
        re.compile(
            GIT_PREFIX + r"(commit|merge|rebase|cherry-pick|am|revert)\b[^|;&]*\s(--no-verify\b|-n\b)"
        ),
        "hooks are mandatory: no --no-verify / -n",
    ),
    (
        re.compile(
            GIT_PREFIX + r"(reset\s+[^|;&]*--hard|clean\s+[^|;&]*-[a-zA-Z]*f|branch\s+[^|;&]*-D\b|"
            r"checkout\s+[^|;&]*--\s+\.|restore\s+[^|;&]*\.\s*$|stash\s+(drop|clear)|reflog\s+expire|"
            r"filter-branch|update-ref\s+-d)"
        ),
        "no destructive git (reset --hard, clean -f, branch -D, discarding changes, history rewrites)",
    ),
    (
        re.compile(
            GIT_PREFIX + r"(remote\s+(add|set-url|rename)\b|config\b(?![^|;&]*\s--(get|list|get-regexp)\b)"
            r"[^|;&]*(alias\.|pushurl|insteadof|hookspath|remote\.\S*\.url))",
            I,
        ),
        "no git remotes, push URLs, aliases or hook-path changes",
    ),
    (
        re.compile(
            r"\bgh\s+(?:-\S+\s+)*(?!pr\s+create\b)[\w-]+\s+(create|edit|delete|rename|merge|close|reopen|comment|review|fork|"
            r"sync|archive|set|upload|run|rerun|transfer|ready|deploy)\b|\bgh\s+(secret|variable|ssh-key|gist)\b"
        ),
        "no GitHub writes except `gh pr create`; the author merges",
    ),
    (
        re.compile(
            r"\bgh\s+auth\s+(token|refresh|login|setup-git)\b|\bgit\s+credential\b|\bsecret-tool\b", I
        ),
        "no reading or changing credentials",
    ),
    (
        re.compile(r"(printenv|echo|env\s*\|)[^|;&]*(TOKEN|SECRET|API_?KEY|PASSWORD)", I),
        "never print secrets",
    ),
    (
        re.compile(
            r"(\.ssh[/\\]|\.aws[/\\]|\.netrc|\.git-credentials|\.pypirc|\.credentials\.json|\bid_(rsa|ed25519)\b)",
            I,
        ),
        "no reading credential files",
    ),
    (
        re.compile(r"\b(cat|less|more|head|tail|grep|sed|awk|cp|mv)\b[^|;&]*" + SECRET_FILE, I),
        "no reading or copying .env files",
    ),
    (
        re.compile(r"\brm\s+-[a-zA-Z]*[rR][a-zA-Z]*\s+['\"]?(/|~/?|\$HOME/?|/mnt/c/?|C:\\?)\*?['\"]?(\s|$)"),
        "no recursive delete of roots or home",
    ),
    (
        re.compile(r"(sed\s+-i|\btee\b|\brm\b|\bmv\b|\bcp\b|chmod|truncate|\bln\b|>)[^|;&]*" + PROTECTED, I),
        PROTECTED_WHY,
    ),
    (re.compile(r"linkedin\.com|lnkd\.in", I), "no LinkedIn access"),
    (
        re.compile(
            r"webhook\.site|requestbin|pipedream\.net|ngrok|trycloudflare|pastebin\.com|transfer\.sh|"
            r"0x0\.st|file\.io|discord(app)?\.com/api/webhooks|hooks\.slack\.com",
            I,
        ),
        "paste/webhook/tunnel host: nothing leaves the machine",
    ),
    (
        re.compile(r"\b(twine\s+upload|uv\s+publish|poetry\s+publish|npm\s+publish)\b"),
        "no publishing packages",
    ),
    (re.compile(r"(^|[;&|]\s*)(sudo|su|doas)\b"), "no privilege escalation"),
]


def block(reason: str) -> None:
    print(f"BLOCKED by repo guard: {reason}", file=sys.stderr)
    sys.exit(2)


def check_shell(cmd: str) -> None:
    for rx, why in BASH_RULES:
        if rx.search(cmd):
            block(why)


def check_write(path: str, content: str) -> None:
    if re.search(PROTECTED, path, I):
        block(PROTECTED_WHY)
    if re.search(SECRET_FILE + r"$", path.replace("\\", "/"), I):
        block("no writing .env files: the author sets secrets by hand")
    if SECRET_VALUE.search(content):
        block("content looks like a secret key or token: never write secrets to disk")


def check_read(path: str) -> None:
    if re.search(SECRET_FILE + r"$", path.replace("\\", "/"), I):
        block("no reading .env files")


def main() -> None:
    try:
        payload: dict[str, Any] = json.load(sys.stdin)
        tool = str(payload.get("tool_name") or "")
        inp = payload.get("tool_input") or {}
        if not isinstance(inp, dict):
            raise ValueError("tool_input is not an object")
    except ValueError as exc:
        block(f"unparseable hook payload ({exc}); failing closed")
        return
    if tool in ("Bash", "PowerShell"):
        check_shell(str(inp.get("command") or ""))
    elif tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        content = str(inp.get("content") or "") + str(inp.get("new_string") or "")
        for edit in inp.get("edits") or []:
            if isinstance(edit, dict):
                content += str(edit.get("new_string") or "")
        check_write(str(inp.get("file_path") or inp.get("notebook_path") or ""), content)
    elif tool == "Read":
        check_read(str(inp.get("file_path") or ""))
    elif re.search(r"browser|chrome|computer", tool, I):
        block("no browser or desktop control from this repo")
    sys.exit(0)


if __name__ == "__main__":
    main()
