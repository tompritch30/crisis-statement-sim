# When to Fake

In this repo the only replaced boundary is the LLM backend: tests use `FakeBackend` from `tests/fakes.py`. Randomness is not faked; pass a seeded `np.random.Generator`. The file system is real (`tmp_path`).

Don't mock:

- Your own classes/modules
- Internal collaborators
- Anything you control

## Designing for fakes

At the boundary, design interfaces that are easy to fake:

**1. Use dependency injection**

Pass external dependencies in rather than creating them internally:

```python
# Easy to fake
def run_arm(requests: list[CompletionRequest], backend: Backend) -> list[Completion]:
    return [backend.complete(r) for r in requests]


# Hard to fake
def run_arm(requests: list[CompletionRequest]) -> list[Completion]:
    backend = AnthropicApiBackend()
    return [backend.complete(r) for r in requests]
```

**2. Prefer one narrow, typed operation over a generic fetcher**

`Backend.complete(request) -> Completion` is the whole seam. A fake returns one known shape, with no conditional logic in test setup, and every real backend satisfies the same `Protocol`.
