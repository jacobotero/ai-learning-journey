import math
import pytest
import random
from nn import Neuron, Layer, MLP
from engine import Value


def test_parameter_count():
    mlp = MLP(3, [4, 4, 1])
    assert len(mlp.parameters()) == 41


def test_output_shapes():
    layer = Layer(3, 4)
    result = layer([1.0, 2.0, 3.0])
    assert len(result) == 4

    mlp = MLP(3, [4, 4, 1])
    result = mlp([1.0, 2.0, 3.0])
    assert len(result) == 1


def test_neuron_math():
    neuron = Neuron(2)
    neuron.w = [Value(1.0), Value(2.0)]
    neuron.b = Value(0.5)
    result = neuron([1.0, 1.0])
    assert result.data == pytest.approx(math.tanh(3.5))


def test_training_lowers_loss():
    random.seed(0)
    xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    ]
    ys = [1.0, -1.0, -1.0, 1.0]
    mlp = MLP(3, [4, 4, 1])
    
    losses = []
    for step in range(20): 
        ypred = [mlp(x)[0] for x in xs]

        loss = 0
        for yp, yt in zip(ypred, ys):
            loss += (yp - yt) ** 2

        for p in mlp.parameters():
            p.grad = 0.0

        loss.backward()

        for p in mlp.parameters():
            p.data -= 0.05 * p.grad
        losses.append(loss.data)

    assert losses[-1] < losses[0]