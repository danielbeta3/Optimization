import numpy as np
import pyswarms as ps
import matplotlib.pyplot as plt
from pyswarms.utils.functions import single_obj as fx
from pyswarms.utils.plotters import plot_cost_history


#valores global
options_g = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
optimizer_g = ps.single.GlobalBestPSO(n_particles=10, dimensions=2, options=options_g)
cost_g, pos_g = optimizer_g.optimize(fx.sphere, iters=1000)

#resultados globales
print(" ")
print("Global Best")
print(" ")
print("Costo: ",cost_g)
print("Posicion: ",pos_g)

#grafica del historial global
plot_cost_history(optimizer_g.cost_history)
plt.title("Historia de costo global (log)")
plt.xlabel("Iteración")
plt.ylabel("Costo")
plt.show()



#valores local
# k: número de vecinos p: métrica de vecindad (2 = euclídea)

options_l = {'c1': 0.5, 'c2': 0.3, 'w': 0.9, 'k': 2, 'p': 2}
optimizer_l = ps.single.LocalBestPSO(n_particles=10, dimensions=2, options=options_l)
cost_l, pos_l = optimizer_l.optimize(fx.sphere, iters=1000)

#resultados locales
print(" ")
print("Local Best")
print(" ")
print("Costo: ",cost_l)
print("Posicion: ",pos_l)


#ver el historial de costos
#print("Iteraciones registradas (Global):", len(optimizer_g.cost_history))
#print("Iteraciones registradas (Local): ", len(optimizer_l.cost_history))

#grafica del historial local
plot_cost_history(optimizer_l.cost_history)
plt.title("Historia de costo local (log)")
plt.xlabel("Iteración")
plt.ylabel("Costo")
plt.show()