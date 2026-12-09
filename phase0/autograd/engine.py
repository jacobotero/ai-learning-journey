import math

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

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * (self.data ** (other - 1))) * out.grad
        out._backward = _backward
        return out    

    def __truediv__(self, other):
        out = (self * (other ** -1))
        return out

    def __rtruediv__(self, other):
        out = (other * (self ** -1))
        return out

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

    def relu(self):
        out = Value(max(self.data, 0), (self,), 'ReLU')

        def _backward():
            self.grad += (1 if out.data > 0 else 0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - (t **2)) * out.grad
        out._backward = _backward
        return out

if __name__ == "__main__":
    r1 = Value(3.0);  o1 = r1.relu();  o1.backward();  print(o1, r1.grad)
    r2 = Value(-2.0); o2 = r2.relu();  o2.backward();  print(o2, r2.grad)
    h = Value(0.5);   o3 = h.tanh();   o3.backward();  print(o3, h.grad)