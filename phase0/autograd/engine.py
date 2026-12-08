class Value:
    def __init__(self, data, _prev=(), _op=''):
        self.data = data
        self._prev = _prev
        self._op = _op
        self.grad = 0.0
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad

        out._backward = _backward  
        return out

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __radd__(self, other):
        return self + other

    def backward(self):
        topo = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    build(parent)
                topo.append(node)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()  


x = Value(2.0)
a = x * Value(3.0)
b = a + Value(5.0)
L = b * b

L.backward()
print(x.grad)

print(3 * Value(2.0))    # should be 6.0
print(7 + Value(2.0))    # should be 9.0