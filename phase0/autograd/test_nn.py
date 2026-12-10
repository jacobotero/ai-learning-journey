from nn import Neuron, Layer, MLP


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