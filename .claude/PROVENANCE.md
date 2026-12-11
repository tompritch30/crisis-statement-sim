`hooks/guard.py`, wired in `settings.json`, runs before every agent tool call in this repo and blocks destructive git, pushes to main, secrets, data exfiltration and browser or desktop control.
The reusable agent skills used while building (TDD, plan grilling, code review; adapted from [mattpocock/skills](https://github.com/mattpocock/skills), MIT) live outside this repo.
