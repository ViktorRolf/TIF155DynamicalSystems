import sympy as sp
from scipy.integrate import solve_ivp
import numpy as np

x, y, u = sp.symbols("x y u")

f = u*x + y -x**2      # xdot
g = -x + u*y + 2*x**2  # ydot
J = sp.Matrix([[sp.diff(f,x),sp.diff(f,y)],[sp.diff(g,x),sp.diff(g,y)]])

FPs = sp.solve([f,g],x,y,dict=True)
FPs_eigenvals    = []
FPs_eigenvectors = []

#For FPs find eigenvalues (and eigenvectors) then print and save them
for FP in FPs:
    J_at_FP = J.subs(FP)
    eigenvals = list(J_at_FP.eigenvals().keys())
    eigenvals = [sp.simplify(eigenvals[0]),sp.simplify(eigenvals[1])]
    FPs_eigenvals.append(eigenvals)
    print(f"\nFP ({FP[x]},{FP[y]}) has eigenvalues\nlambda1 = {eigenvals[0]}\nlambda2 = {eigenvals[1]}\n")

    #Also save eigenvectors for later
    eigenvectors = J_at_FP.eigenvects()
    FPs_eigenvectors.append([eigenvectors[0][2][0], eigenvectors[1][2][0]]) #just eigenvec, eigvalue (0) or multiplicity (1) so take (2). Also unpack list of single eigenvector with [0]

# So FP 1 spiral, FP 2 could be saddle 
FP2_eigs = FPs_eigenvals[1]
u_c = sp.solve([FP2_eigs[0],g],x,y,dict=True)

fn = sp.lambdify((x,y,u),f)
gn = sp.lambdify((x,y,u),g)

def numerical_system(t,z,u):
    xt = z[0]
    yt = z[1]
    return [fn(xt,yt,u),gn(xt,yt,u)]

uvals = np.arange(0,1,0.01)
end_time = 1000

epsilon = 1e-3
FP2_eigvects = FPs_eigenvectors[1]

FP2 = sp.Matrix([FPs[1][x], FPs[1][y]])
initial_conditon_stable   = FP2 - epsilon*FP2_eigvects[0]

condition = False
tolerence = 1e-6
for i in range(len(uvals)):
    y0_forward = np.array(
        initial_conditon_stable.subs(u, uvals[i]),
        dtype=float
        ).flatten()

    sol_forward  = solve_ivp(numerical_system,
                             t_span=[0,-end_time],
                             y0 = y0_forward,
                             atol=tolerence,
                             args=(uvals[i],))


    stable_manifold   = sol_forward.y

    dists = []
    for j in range(stable_manifold.shape[1]):
        coordinate = stable_manifold[:,j]
        dist = np.linalg.norm(np.array(FP2.subs(u, uvals[i]),dtype=float) - coordinate)
        dists.append(dist)

    min_dist = np.min(dists)
    if min_dist < epsilon *0.99:
        print("succes")
        print(uvals[i],min_dist)
        break
    print(uvals[i],min_dist)