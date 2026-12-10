# Testing with pytest

**Phase 0.2-0.3** · Related: [[Autograd]] · [[Neural Network (MLP)]] · [[Git Workflow]] · [[Floating-Point Precision]] · Code: `phase0/autograd/test_engine.py`, `phase0/autograd/test_nn.py`

## The one-sentence version
Automated tests state the expected answer in code; one command (`pytest`) runs them all and tells you exactly what broke.

## Basics
- pytest finds files named **`test_*.py`** and runs functions named **`test_*`**
- A test passes if every **`assert`** holds
- Run: `pytest phase0/autograd -v` (`-v` lists each test, `-s` shows `print` output)
- **One check per `assert`**: `assert a and b` can't tell you *which* half failed
- **A test with no asserts always passes**
- **Commented-out tests don't run** (I accidentally left 4 commented out with Ctrl+/)

## `if __name__ == "__main__":`
`__name__` is `"__main__"` when a file is run directly, and the module name when imported. Wrapping demo code in this guard stops it from running when tests `import` the file.

## Comparing against a trusted reference (PyTorch)
```python
def compute(a, b):            # written once, works on BOTH Values and tensors (duck typing)
    ...

a = Value(2.0); out = compute(a, b); out.backward()
ta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
tout = compute(ta, tb); tout.backward()

assert a.grad == pytest.approx(ta.grad.item())
```
- `requires_grad=True`: PyTorch only tracks tensors you ask it to
- `dtype=torch.float64`: PyTorch defaults to float32 (~7 digits) vs. Python's ~16 → would mismatch
- `.item()`: plain number out of a one-number tensor
- **`pytest.approx`**: never compare floats with `==` unless the math is exact; different operation order → last-digit rounding differences

| My engine | PyTorch |
|---|---|
| `Value(2.0)` | `torch.tensor(2.0, requires_grad=True)` |
| `.data` | `.item()` |
| `.grad` | `.grad` |
| `.backward()` | `.backward()` |
| `_backward` sticky note | `.grad_fn` (e.g. `<AddBackward0>`) |

## Tests that can't fail (the big lesson)
- **Passing by luck:** test values like 1 or 0 hide bugs (`* 1` changes nothing); hard-coding the same number as the test (`Value(3)`) passes only for that number. Use distinctive values.
- **Dead ReLU at the end of `compute2`:** output 0 means all grads 0, so `0 == 0` passes no matter what. I proved a broken `__rsub__` still passed. Fix: put the dead ReLU on a side branch so gradients flow through other terms.
- **Coverage gaps:** code no test executes (`__radd__`, `__rsub__`, `__rtruediv__`, ReLU slope 0) is code you're *hoping* works.

### Break it on purpose (mutation testing)
After a test passes, **break the code it covers** and confirm the test fails:
- tanh slope `1 - t**2` → `1 + t**2`: caught ✓
- final `compute2` caught broken `__rsub__`, `__radd__`, `__rtruediv__`, `relu` ✓

## Phase 0.3: testing a neural network (`test_nn.py`)
Four kinds of test, each catching different bugs:
| Test | Checks | Would catch |
|---|---|---|
| `test_parameter_count` | `MLP(3, [4, 4, 1])` has 41 params | wiring bugs in `sizes` / `parameters()` (nested lists) |
| `test_output_shapes` | Layer(3, 4) → 4 outputs, MLP → 1 | structural bugs |
| `test_neuron_math` | overwrite random weights with known ones, compare to `math.tanh(3.5)` | wrong math: missing or tripled bias ✓ (verified) |
| `test_training_lowers_loss` | 20 training steps, final loss < 0.1 | broken forward/backward/update pipeline (**integration test**) |

**Random code can be tested two ways:** replace the randomness with known values (test 3), or fix the seed (test 4).

### Lessons from the PR #3 review
- **Flaky tests:** without `random.seed(...)`, a test can pass on some runs and fail on others, and people learn to ignore failures. Seed it. (`random.seed` is global; `random.Random(0)` gives a private generator if that matters.)
- **Weak assertions:** `losses[-1] < losses[0]` passes even if the loss drops from 7.73 to 7.72. Measure the real result (7.73 → 0.055) and assert something stricter with a safe margin (`< 0.1`).
- **End-to-end tests have blind spots:** deleting the zero-grad step *still passes* the training test, because accumulated gradients act like momentum on an easy problem. A flipped update sign *is* caught (the loss goes up). If a step matters, test it directly.
- **Shapes passing ≠ math correct:** tests 1–2 pass even with a tripled bias. Only test 3 catches it.

## Later
- `@pytest.mark.parametrize`: run one test with several inputs (would remove my duplicated PyTorch tests)
- GitHub Actions: run pytest automatically on every push
- `ruff`: linter/formatter for style

## In my own words
<!-- one sentence, written by me -->
