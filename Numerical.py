def simpsons_rule(func, a, b, n):
    """
    Numerically integrates a function using Simpson's Rule.

    Args:
        func: The function to integrate.
        a: The lower limit of integration.
        b: The upper limit of integration.
        n: The number of subintervals (must be even).

    Returns:
        The estimated value of the definite integral.
    """
    if n <= 0 or n % 2 != 0:
        raise ValueError("Number of subintervals 'n' must be a positive even integer for Simpson's Rule.")

    h = (b - a) / n
    integral = func(a) + func(b)

    for i in range(1, n, 2):  # Sum for odd indices (multiplied by 4)
        x_i = a + i * h
        integral += 4 * func(x_i)

    for i in range(2, n - 1, 2):  # Sum for even indices (multiplied by 2)
        x_i = a + i * h
        integral += 2 * func(x_i)

    return (h / 3) * integral

# Example Usage:
def function_simpson(x):
    return x**3+x**2+1

lower_limit_simpson = 0
upper_limit_simpson = 2
num_intervals_simpson = 100000  # Must be even

result_simpsons = simpsons_rule(function_simpson, lower_limit_simpson, upper_limit_simpson, num_intervals_simpson)
print(f"Simpson's Rule Result: {result_simpsons}")