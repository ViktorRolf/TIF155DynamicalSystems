import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

# integration (to double-check results gotten from looking at the streamplot)
def numerical_index(integrand):
    result, error = quad(integrand, 0, 2*np.pi)
    index = round(result/(2*np.pi),4)
    return index

#set meshgrid
x = np.linspace(-1, 1, 100)
y = np.linspace(-1, 1, 100)
X, Y = np.meshgrid(x, y)

# a)
def integrand_a(t):
    f = np.sin(t) - np.cos(t)
    g = np.cos(t)**2

    df = np.cos(t) + np.sin(t)
    dg = -2*np.cos(t)*np.sin(t)
    return (f*dg - g*df)/(f**2 + g**2)

index_a = numerical_index(integrand_a)
print(index_a)

F = Y-X
G = X**2
plt.figure(figsize=(7, 7))
plt.streamplot(
    X, Y, F, G,
    density=2,
    color="blue",
    linewidth=1,
    arrowsize=1.5,
    arrowstyle="->"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Plot for a)")
plt.axis("equal")
plt.show()

# b)
def integrand_b(t):
    f = np.cos(t)
    g = np.sin(t)

    df = -np.sin(t)
    dg = np.cos(t)
    return (f*dg - g*df)/(f**2 + g**2)

index_a = numerical_index(integrand_b)
print(index_a)

F = X
G = Y
plt.figure(figsize=(7, 7))
plt.streamplot(
    X, Y, F, G,
    density=2,
    color="blue",
    linewidth=1,
    arrowsize=1.5,
    arrowstyle="->"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Plot for b)")
plt.axis("equal")
plt.show()


#c)
def integrand_b(t):
    f = np.sin(t)**3
    g = np.cos(t)

    df = 3*np.sin(t)**2*np.cos(t)
    dg = -np.sin(t)
    return (f*dg - g*df)/(f**2 + g**2)

index_a = numerical_index(integrand_b)
print(index_a)

F = Y**3
G = X
plt.figure(figsize=(7, 7))
plt.streamplot(
    X, Y, F, G,
    density=2,
    color="blue",
    linewidth=1,
    arrowsize=1.5,
    arrowstyle="->"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Plot for c)")
plt.axis("equal")
plt.show()
