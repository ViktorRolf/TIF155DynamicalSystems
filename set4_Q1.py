import sympy as sp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# symbols and parameters
x, y, z, sigma, r, b = sp.symbols('x y z sig r b')
x_vec = [x,y,z]

param_values = {sigma: 10,
                b: sp.Rational(8, 3),
                r: 28 }

#Functions xb dot = F
f = sigma*(y - x)
g = r*x - y - x*z
h = x*y - b*z

F  = [f,g,h]
Fn = []

for i in range(3):
    Fn.append(F[i].subs(param_values))

#Fps symbolic and numeric
FPs = sp.solve(F, x_vec)
FPs_n = []
for FP in FPs:
    FPs_n.append([FP[0].subs(param_values), 
                  FP[1].subs(param_values), 
                  FP[2].subs(param_values)])
#a.1)
print(f"The number of FPs is {len(FPs)}")


# Stability matrix
J  = sp.zeros(3,3)
Jn = sp.zeros(3,3)
for i in range(3):
    for j in range(3):
        J[i,j]  = sp.diff(F[i],x_vec[j])
        Jn[i,j] = J[i,j].subs(param_values)


# Stability at FP
for i in range(3):
    FP = FPs_n[i]
    J_at_FP = Jn.subs({x: FP[0],
                       y: FP[1],
                       z: FP[2]})
    eigenvalues = J_at_FP.eigenvals(multiple=True,simplify=True)
    eig_numeric = []
    for eig in eigenvalues:
        eig_numeric.append(round(eig.evalf(),4))
    print(f"For FP {FP} the eigenvalues are {eig_numeric}")

#a.2)
print("All Fps demonstrate some eigenvalues with positive real part => All are unstable")

#c)
print(J)


#define numerical system
Fn_asFuncs = []
for i in range(3):
    Fn_asFuncs.append(sp.lambdify(x_vec, Fn[i]))
def lorenz_system(t,x_vec):
    x = x_vec[0]
    y = x_vec[1]
    z = x_vec[2]

    sol = [Fn_asFuncs[i](x,y,z) for i in range(3)]
    return sol

# Solve the numerical system for one IC
xn_vec0 = [0.2, 0.2, 0.2]
t_span = [0,100]
sol = solve_ivp(
    lorenz_system,
    t_span,
    xn_vec0,
    rtol=1e-9,
    atol=1e-11
)

# cut initial length
cutoff = int(len(sol.y[0,:])*0.2)
traj = sol.y[:,cutoff:]

#b)
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot(traj[0], traj[1], traj[2], linewidth=0.8)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title(f"Trajectory in strange attractor of lorenz system")
plt.show()

#d.1)
#Trace independent of coordinates
trJ = J.trace()
print(f"Trace is {trJ} so independent of coordinates, then lam1+lam2+lam3 = trJ")


