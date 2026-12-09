import torch
import pytest

from engine import Value


def test_add_forward():
    out = Value(2.0) + Value(3.0)
    assert out.data == 5.0


def test_mul_grads():
    a = Value(2.0)
    b = Value(3.0)
    out = a * b
    out.backward()
    assert a.grad == 3.0
    assert b.grad == 2.0


def test_chain():
    x = Value(2.0)
    a = x * 3
    b = a + 5
    L = b * b
    L.backward()
    assert x.grad == 66


def test_value_used_twice():
    x = Value(3.0)
    out = x * x
    out.backward()
    assert x.grad == 6

def compute(a, b):
    c = 2 * a - b
    d = c / b + a ** 3
    e = d.relu()
    f = (e * 0.1).tanh() * b
    return f
    

def test_against_pytorch():
    a = Value(2.0)
    b = Value(-3.0)
    out = compute(a, b)
    out.backward()

    ta = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)   
    tb = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
    tout = compute(ta, tb)
    tout.backward()

    assert out.data == pytest.approx(tout.item())
    assert a.grad == pytest.approx(ta.grad.item())
    assert b.grad == pytest.approx(tb.grad.item())
