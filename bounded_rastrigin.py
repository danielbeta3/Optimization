import numpy as np
import pyswarms as ps
import matplotlib.pyplot as plt
from pyswarms.utils.functions import single_obj as fx
from pyswarms.utils.plotters import plot_cost_history

max_bound = 5.12 * np.ones(2) #vector de unos con tamaño 2 para quedar [5.12, 5.12]
min_bound = - max_bound #queda [-5.12, -5.12]
bounds = (min_bound, max_bound)

options = {'c1': 0.5, 'c2': 0.3, 'w':0.9}

optimizer = ps.single.GlobalBestPSO(n_particles=10, dimensions=2, options=options, bounds=bounds) #datos a optimizar

cost, pos = optimizer.optimize(fx.rastrigin, iters=1000)

print("Mejor costo:", cost, " Mejor posición:", pos)

#grafica del historial
plot_cost_history(optimizer.cost_history)
plt.title("Historia de costo (log)")
plt.xlabel("Iteración")
plt.ylabel("Costo")
plt.show()