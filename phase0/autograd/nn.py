import random
from engine import Value


class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for i in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        total = 0
        for v1, v2 in zip(self.w, x):
            total += v1 * v2
        total += self.b
        return total.tanh()


if __name__ == "__main__":
    n = Neuron(3)
    result = n([1.0, 2.0, 3.0])
    print(result)
        
