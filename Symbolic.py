import numpy as np
import matplotlib.pyplot as plt


class Expression():
    def diff(self, var):
        raise NotImplementedError("Subclass must implement this method")
    
    def to_string(self):
        raise NotImplementedError("Subclass must implement to_string")

    def evaluate(self, env: dict):
        """Evaluate expression to a numeric (or numpy) value.

        env should be a mapping from variable name to numeric value or numpy array.
        """
        raise NotImplementedError("Subclass must implement evaluate")

    def __call__(self, **kwargs):
        # convenience: allow f(x=arr) or f(x=1)
        return self.evaluate(kwargs)

    def __add__(self, other):
        return Addition(self, other)

    def __sub__(self, other):
        return Subtraction(self, other)

    def __mul__(self, other):
        return Multiplication(self, other)

    def __truediv__(self, other):
        return TrueDivision(self, other)

    def __pow__(self, other):
        return Power(self, other)

    def __repr__(self):
        return self.to_string()

    def simplify(self):
        raise NotImplementedError("Not implemented yet")


class Variable(Expression):
    def __init__(self, name):
        self.name = name

    def diff(self, var):
        if self.name == var.name:
            return Constant(1)
        return Constant(0)

    def evaluate(self, env: dict):
        if self.name not in env:
            raise ValueError(f"Variable '{self.name}' not provided in environment")
        return env[self.name]

    def to_string(self):
        return self.name

class TrigFunction(Expression):
    def __init__(self, func_name, argument):
        self.func_name = func_name
        self.argument = argument

    def diff(self, var):
        if self.func_name == 'sin':
            return TrigFunction('cos', self.argument)
        elif self.func_name == 'cos':
            return Constant(-1) * TrigFunction('sin', self.argument)
        elif self.func_name == 'tan':
            return (Constant(1) / (TrigFunction('cos', self.argument) ** Constant(2)))
        else:
            raise NotImplementedError(f"Differentiation for {self.func_name} not implemented")

    def evaluate(self, env: dict):
        arg_val = self.argument.evaluate(env)
        if self.func_name == 'sin':
            return np.sin(arg_val)
        elif self.func_name == 'cos':
            return np.cos(arg_val)
        elif self.func_name == 'tan':
            return np.tan(arg_val)
        else:
            raise NotImplementedError(f"Evaluation for {self.func_name} not implemented")

    def to_string(self):
        return f"{self.func_name}({self.argument.to_string()})"


class Constant(Expression):
    def __init__(self, value):
        self.value = value

    def diff(self, var):
        return Constant(0)

    def evaluate(self, env: dict):
        return self.value

    def to_string(self):
        return str(self.value)


class Addition(Expression):
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def diff(self, var):
        # Differentiation of addition (f(x) + g(x)) is f'(x) + g'(x)
        return self.left.diff(var) + self.right.diff(var)

    def evaluate(self, env: dict):
        return self.left.evaluate(env) + self.right.evaluate(env)

    def to_string(self):
        return f"({self.left.to_string()} + {self.right.to_string()})"


class Subtraction(Expression):
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def diff(self, var):
        # Differentiation of subtraction (f(x) - g(x)) is f'(x) - g'(x)
        return self.left.diff(var) - self.right.diff(var)

    def evaluate(self, env: dict):
        return self.left.evaluate(env) - self.right.evaluate(env)

    def to_string(self):
        return f"({self.left.to_string()} - {self.right.to_string()})"


class Multiplication(Expression):
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def diff(self, var):
        # Product rule: (f'g + fg')
        return (self.left.diff(var) * self.right) + (self.left * self.right.diff(var))

    def evaluate(self, env: dict):
        return self.left.evaluate(env) * self.right.evaluate(env)

    def to_string(self):
        return f"({self.left.to_string()} * {self.right.to_string()})"


class TrueDivision(Expression):
    def __init__(self, top, bottom):
        self.top = top
        self.bottom = bottom

    def diff(self, var):
        if isinstance(self.bottom, Constant) and self.bottom.value == 0:
            raise ZeroDivisionError("Division by Zero is not supported")

               
        # Differentiation of division (f(x) / g(x)) is (f'(x)g(x) - f(x)g'(x)) / (g(x))^2 - Quotient rule
        return ((self.top.diff(var) * self.bottom) - (self.top * self.bottom.diff(var))) / (self.bottom ** Constant(2))

    def evaluate(self, env: dict):
        top_val = self.top.evaluate(env)
        bottom_val = self.bottom.evaluate(env)
        return top_val / bottom_val

    def to_string(self):
        return f"({self.top.to_string()} / {self.bottom.to_string()})"


class Power(Expression):
    def __init__(self, base, exponent):
        self.base = base
        self.exponent = exponent  # Assume constant power (unless I implement ln(base) * base**exponent)

    def diff(self, var):
        if isinstance(self.exponent, Constant):
            n = self.exponent.value
        
            #Differentation of exponent (x**n) is n*x**(n-1) - Power rule
            return Constant(n) * (self.base ** Constant(n-1))
        
        return NotImplementedError("Only constant exponent till I add more. Have to figure out ln")

    def evaluate(self, env: dict):
        base_val = self.base.evaluate(env)
        exp_val = self.exponent.evaluate(env) if isinstance(self.exponent, Expression) else self.exponent
        return base_val ** exp_val

    def to_string(self):
        # safe string of exponent
        exp_str = self.exponent.to_string() if isinstance(self.exponent, Expression) else str(self.exponent)
        return f"({self.base.to_string()}**{exp_str})"


# Usage example:
x = Variable('x')
f = (x * x) + Constant(3) * x + Constant(5) + TrigFunction("cos", x)  # Represents x^2 + 3x + 5 + cos(x)
df_dx = f.diff(x)
print(f"Original function: {f}")
print(f"Derivative: {df_dx}")  # Output will be verbose due to lack of simplification

# Evaluate and plot using numpy
x1_vals = np.linspace(-10, 10, 200)
y1_vals = f.evaluate({'x': x1_vals})

y2_vals = df_dx.evaluate({'x': x1_vals})

x_val = 0
y_eq = Constant(df_dx.evaluate({'x': x_val})) * (x - Constant(x_val)) + Constant(f.evaluate({'x': x_val}))
y_eq_vals = y_eq.evaluate({'x': x1_vals})

plt.rcParams["figure.figsize"] = (10, 7)

plt.plot(x1_vals, y1_vals, label='Original function') # Plot original function
plt.plot(x1_vals, y2_vals, linestyle='--', label=f'Derivative')  # Plot derivative with dashed line
plt.plot(x1_vals, y_eq_vals, linestyle=':', label='Tangent line')  # Plot tangent line with dotted line

plt.grid(True)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.title(f'Plot of f(x) = {f}\n and its derivative f\'(x) = {df_dx}')

plt.xlim(-10, 10)
plt.ylim(-20, 50)

plt.show()