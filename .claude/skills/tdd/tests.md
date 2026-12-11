# Good and Bad Tests

## Good Tests

**Integration-style**: Test through real interfaces, not mocks of internal parts.

```python
# GOOD: tests observable behaviour
def test_cached_backend_returns_stored_completion_on_repeat(tmp_path: Path) -> None:
    fake = FakeBackend(reply="ok")
    cached = CachedBackend(fake, cache_dir=tmp_path)
    first = cached.complete(request)
    second = cached.complete(request)
    assert second == first
    assert len(fake.requests) == 1
```

Characteristics:

- Tests behaviour users/callers care about
- Uses public API only
- Survives internal refactors
- Describes WHAT, not HOW
- One logical assertion per test

## Bad Tests

**Implementation-detail tests**: Coupled to internal structure.

```python
# BAD: tests implementation details
def test_cached_backend_calls_hash_helper(mocker) -> None:
    spy = mocker.patch("statement_sim.llm._cache_key")
    CachedBackend(fake, cache_dir=tmp).complete(request)
    spy.assert_called_once()
```

Red flags:

- Mocking internal collaborators (`unittest.mock.patch` on our own modules)
- Testing private functions
- Asserting on call counts/order of internals
- Asserting exact prompt wording or other strings that will be tuned
- Test breaks when refactoring without behaviour change
- Test name describes HOW not WHAT
- Verifying through external means instead of interface

```python
# BAD: bypasses interface to verify
def test_cache_writes_json_file(tmp_path: Path) -> None:
    CachedBackend(fake, cache_dir=tmp_path).complete(request)
    assert len(list(tmp_path.glob("*.json"))) == 1


# GOOD: verifies through interface
def test_cache_survives_a_new_instance(tmp_path: Path) -> None:
    CachedBackend(FakeBackend(reply="ok"), cache_dir=tmp_path).complete(request)
    again = CachedBackend(FakeBackend(reply="different"), cache_dir=tmp_path)
    assert again.complete(request).text == "ok"
```

**Tautological tests**: Expected value restates the implementation, so the test passes by construction.

```python
# BAD: expected value is recomputed the way the code computes it
def test_spread() -> None:
    scores = np.array([1.0, 2.0, 3.0])
    assert spread(scores) == np.std(scores, ddof=1)


# GOOD: expected value is an independent, hand-computed literal
def test_spread() -> None:
    assert spread(np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
```
