import sympy as sp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# symbols and parameters
r, theta, mu, omega, nu = sp.symbols('r theta mu omega nu')

rdot = r*(mu-r**2)
thetadot = omega + nu*r**2 

#a)
#Radius is clearly sqrt(mu), positive radius driving when r < sqrt(mu) and negative radius driving when r > sqrt(mu)
r0 = sp.sqrt(mu)

# (see physical work)
T = 2*sp.pi/(omega + nu*mu)

# Transform system
X1, X2 = sp.symbols('X1 X2')
F1_mixed_coordinates = (rdot/r)*X1 - X2*thetadot
F2_mixed_coordinates = (rdot/r)*X2 + X1*thetadot

F1_mixed_coordinates = F1_mixed_coordinates.simplify()
F2_mixed_coordinates = F2_mixed_coordinates.simplify()

# Final system (1)
substitution = {r: sp.sqrt(X1**2+X2**2)}
F1_after_transform = F1_mixed_coordinates.subs(substitution)
F2_after_transform = F2_mixed_coordinates.subs(substitution)
print(f"System after transformation (1) is given as:\nF1 = {sp.expand(F1_after_transform)}\nF2 = {sp.expand(F2_after_transform)}")

#System (2)
F1 = sp.Rational(1,10)*X1 - X2**3 - X1*X2**2 - X1**2*X2 - X2 - X1**3
F2 = X1 + sp.Rational(1,10)*X2 + X1*X2**2 + X1**3 - X2**3 - X1**2*X2

#differences as polynomials
eq1 = sp.Poly(sp.expand(F1 - F1_after_transform), X1, X2)
eq2 = sp.Poly(sp.expand(F2 - F2_after_transform), X1, X2)

# For which params are they equal
equations = eq1.coeffs() + eq2.coeffs()
param_solution = sp.solve(equations, [mu, omega, nu], dict=True)[0]

#c)
print(f"The equations are equivalent when mu={round(param_solution[mu],1)}, omega={param_solution[omega]} and nu={param_solution[nu]}")

#Numerical system (2)
Fn = [sp.lambdify((X1,X2),F1),sp.lambdify((X1,X2),F2)]
def system(t,z):
    X1 = z[0]
    X2 = z[1]
    return [Fn[0](X1,X2),Fn[1](X1,X2)]

def solve_system(T_end, IC):
    solution = solve_ivp(system, t_span = [0,T_end], y0=IC, rtol=1e-9, atol=1e-9)
    trajectory = solution.y
    return trajectory


#b) (plotting)
T_end = 20
ICs_outer = [[0,1],[-1,1],[1,1],[1,-1],[-1,-1]]
for IC in ICs_outer:
    trajectory = solve_system(T_end, IC)
    plt.plot(trajectory[0], trajectory[1],color="gray")

T_end = 100
ICs_inner = [[-0.1,-0.1],[0.1,0.1]]
for IC in ICs_inner:
    trajectory = solve_system(T_end, IC)
    plt.plot(trajectory[0], trajectory[1],color="gray")

T_end = 200
IC_LC = [0.5,0.5]
trajectory = solve_system(T_end, IC)
cutoff = int(len(trajectory[0,:])*0.8)
trajectory = trajectory[:,cutoff:]
plt.plot(trajectory[0], trajectory[1],color="red",label="LC")
#plt.plot(0.316,0,"bo") #on LC
plt.xlabel("X1")
plt.ylabel("X2")
plt.title("Representative trajectories and LC for system (2)")
plt.legend()
plt.grid()
#plt.show()
plt.close()

# Stability matrix
J = sp.Matrix([[sp.diff(F1,X1),sp.diff(F1,X2)],
               [sp.diff(F2,X1),sp.diff(F2,X2)]])
Jn = sp.lambdify((X1, X2), J, 'numpy')

# Augmented system with deformation matrix
def augmented_system(t,z):
    X = z[:2]
    M = z[2:].reshape((2,2))

    dx = system(t,X)
    Jx = Jn(X[0],X[1])

    dM = Jx @ M

    return np.concatenate([dx, dM.flatten()])


IC_on_LC = [np.sqrt(0.1),0]
M0 = np.eye(2)
z0 = np.concatenate([IC_on_LC, M0.flatten()])
period_time_numeric = T.subs(param_solution).evalf()
trajectory, times = solve_system(period_time_numeric, IC_on_LC)

solution = solve_ivp(augmented_system, t_span = [0,period_time_numeric], y0=z0, rtol=1e-12, atol=1e-12)

labels = ["X1","X2","M11","M12","M21","M22"]
colors = ["black","gray","red","orange","blue","green"]
for i in range(6):
    plt.plot(solution.t,solution.y[i,:],color=colors[i],label=labels[i])
plt.legend()
plt.grid()
plt.xlabel("Time (t)")
plt.ylabel("Value")
plt.title("All six quantities as functions of t for one period T")
#plt.show()
plt.close()


#e)
trajectory = solution.y[:2,:]
Mflat = solution.y[2:,:]
M_At_T_rounded = [f"{Mij:.4g}" for Mij in Mflat[:,-1]]
print("Numerical M(T) ="+
      f"[[{M_At_T_rounded[0]},{M_At_T_rounded[1]}],"+
      f" [{M_At_T_rounded[2]},{M_At_T_rounded[3]}]]")


#f)
MTn = np.array([[Mflat[0,-1],Mflat[1,-1]],
               [Mflat[2,-1],Mflat[3,-1]]])
eigenvalues = np.linalg.eigvals(MTn)

sigma_tilde = [np.log(eigenvalues[0])/period_time_numeric,
               np.log(eigenvalues[1])/period_time_numeric]
print(f"Numerical sigma_tilde = [{sigma_tilde[0]:.4g},{sigma_tilde[1]:.4g}]")

#g)
exact_IC = [sp.sqrt(sp.Rational(1,10)),0]


#g)
J_in_polar = sp.Matrix([[sp.diff(rdot,r),sp.diff(rdot,theta)],
                        [sp.diff(thetadot,r),sp.diff(thetadot,theta)]])
J_in_polar_on_LC = J_in_polar.subs(param_solution).subs(r,exact_IC[0]) 
print(f"J_in_polar_on_LC={J_in_polar_on_LC} on LC and is constant")
Texact = T.subs(param_solution)
M_in_polar = sp.exp(Texact*J_in_polar_on_LC)
Polar_transform_at_exact_IC = sp.Matrix([[1,0],[0,exact_IC[0]]])

MT = sp.simplify(Polar_transform_at_exact_IC * 
                M_in_polar * 
                Polar_transform_at_exact_IC.inv())
print(f"Exact M(T) = {MT}")

#g)
eigenvalues = MT.eigenvals(multiple=True,simplify=True)
sigma_tilde = [sp.log(eigenvalues[0])/Texact,
               sp.log(eigenvalues[1])/Texact]
print(f"Exact sigma_tilde = [{sigma_tilde[0]},{sigma_tilde[1]}]")