import numpy as np
import matplotlib.pyplot as plt
from pyswarms.utils.plotters import plot_cost_history
from pyswarms.single.global_best import GlobalBestPSO

# Rosenbrock parametrizada: f(x) = (a - x0)^2 + b*(x1 - x0^2)^2 + c

def rosenbrock_with_args(x, a, b, c=0):
    f = (a - x[:, 0]) ** 2 + b * (x[:, 1] - x[:, 0] ** 2) ** 2 + c
    return f

x_max = 10 * np.ones(2)
x_min = -x_max
bounds = (x_min, x_max)
options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}

optimizer = GlobalBestPSO(n_particles=10, dimensions=2, options=options, bounds=bounds)
cost, pos = optimizer.optimize(rosenbrock_with_args, iters=1000, a=1, b=100, c=0)
print("Mejor costo:", cost, " Mejor posición:", pos)

plot_cost_history(optimizer.cost_history)
plt.title("Historia de costo (log)")
plt.xlabel("Iteración")
plt.ylabel("Costo")
plt.show()