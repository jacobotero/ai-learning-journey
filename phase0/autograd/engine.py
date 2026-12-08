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
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad

        out._backward = _backward  
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out


x = Value(2.0)
a = x * Value(3.0)
b = a + Value(5.0)
L = b * b

L.grad = 1.0        # start of the backward pass: dL/dL = 1
L._backward()
b._backward()
a._backward()

print(x.grad)