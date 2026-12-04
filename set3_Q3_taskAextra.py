# Investigated and plotted for task a)
import sympy as sp
from scipy.integrate import solve_ivp
import numpy as np
import matplotlib.pyplot as plt

#symbols
x, y, u = sp.symbols("x y u")


#symbolic funcs and jacobian
f = u*x + y -x**2      # xdot
g = -x + u*y + 2*x**2  # ydot
J = sp.Matrix([[sp.diff(f,x),sp.diff(f,y)],[sp.diff(g,x),sp.diff(g,y)]])

#numeric funcs
fn = sp.lambdify((x,y,u),f)
gn = sp.lambdify((x,y,u),g)

def numerical_system(t,z,u):
    xt = z[0]
    yt = z[1]
    return [fn(xt,yt,u),gn(xt,yt,u)]


#Find FPs and find eigvals and eigvects
FPs = sp.solve([f,g],x,y,dict=True)
FPs_eigenvals    = []
FPs_eigenvectors = []

for FP in FPs:
    J_at_FP = J.subs(FP)
    eig_tuple = J_at_FP.eigenvects() #eigvalue (0) or multiplicity (1) so take (2).

    #Find, save and print eigenvalues
    eigenvals = [sp.simplify(eig_tuple[0][0]),
                 sp.simplify(eig_tuple[1][0])]
    FPs_eigenvals.append(eigenvals)
    print(f"\nFP ({FP[x]},{FP[y]}) has eigenvalues\nlambda1 = {eigenvals[0]}\nlambda2 = {eigenvals[1]}\n")

    #Also find and save eigenvectors
    eigenvectors = [sp.simplify(eig_tuple[0][2][0]),
                    sp.simplify(eig_tuple[1][2][0])] #unpack list of single eigenvector with [0]
    FPs_eigenvectors.append(eigenvectors)

# So FP 1 spiral/center, FP 2 could be saddle 
# also first eig is the unstable direction, second is the stable direction
eigenvals  = FPs_eigenvals[1]
eigenvects = FPs_eigenvectors[1]

'''
# We see that one eig is always negative and one positive
urange = np.linspace(0,2,100)
l0 = sp.lambdify(u,eigenvals[0], modules='numpy')
l1 = sp.lambdify(u,eigenvals[1], modules='numpy')

plt.plot(urange,l0(urange),color="red")
plt.plot(urange,l1(urange),color="blue")
plt.grid()
plt.show()
'''
if eigenvals[0].subs(u,0.1).evalf() > 0:
    unstable_index = 0
    stable_index = 1
else:
    unstable_index = 1
    stable_index = 0


uvals = np.arange(0.0660,0.0661,0.0001)
end_time = 12
tolerence = 1e-5

#setting symbolic ICs
FP2 = sp.Matrix([FPs[1][x], FPs[1][y]])
epsilon = 1e-3
initial_conditon_unstable_m   = FP2 - epsilon*eigenvects[unstable_index]
initial_conditon_stable_m     = FP2 - epsilon*eigenvects[stable_index]
initial_conditon_unstable_p   = FP2 + epsilon*eigenvects[unstable_index]
initial_conditon_stable_p     = FP2 + epsilon*eigenvects[stable_index]

fig, axs = plt.subplots(1, len(uvals), figsize=(4*len(uvals), 4))
for i in range(len(uvals)):
    #convert ICs to numpy for solve_ivp
    y0_stable_m   = np.array(initial_conditon_stable_m.subs(u, uvals[i]),
                           dtype=float).flatten()
    y0_unstable_m = np.array(initial_conditon_unstable_m.subs(u, uvals[i]),
                           dtype=float).flatten()
    y0_stable_p   = np.array(initial_conditon_stable_p.subs(u, uvals[i]),
                           dtype=float).flatten()
    y0_unstable_p = np.array(initial_conditon_unstable_p.subs(u, uvals[i]),
                           dtype=float).flatten()

    sol_forward_m   = solve_ivp(numerical_system,
                              t_span=[0,end_time],
                              y0 = y0_unstable_m,
                              rtol=tolerence,
                              args=(uvals[i],),)
    '''
    sol_backward_m  = solve_ivp(numerical_system,
                              t_span=[0,-end_time],
                              y0 = y0_stable_m,
                              atol=tolerence,
                              args=(uvals[i],))
    
    sol_forward_p   = solve_ivp(numerical_system,
                              t_span=[0,end_time],
                              y0 = y0_unstable_p,
                              atol=tolerence,
                              args=(uvals[i],),)
    '''
    sol_backward_p  = solve_ivp(numerical_system,
                              t_span=[0,-end_time],
                              y0 = y0_stable_p,
                              rtol=tolerence,
                              args=(uvals[i],))
    
    unstable_trajectory_m = sol_forward_m.y.T
    #stable_trajectory_m   = sol_backward_m.y.T
    #unstable_trajectory_p = sol_forward_p.y.T
    stable_trajectory_p   = sol_backward_p.y.T

    axs[i].plot(unstable_trajectory_m[:,0],
            unstable_trajectory_m[:,1],
            'r-', label='Unstable -')
    '''
    plt.plot(unstable_trajectory_p[:,0],
            unstable_trajectory_p[:,1],
            'r--', label='Unstable +')

    plt.plot(stable_trajectory_m[:,0],
            stable_trajectory_m[:,1],
            'b-', label='Stable -')
    '''
    axs[i].plot(stable_trajectory_p[:,0],
            stable_trajectory_p[:,1],
            'b--', label='Stable +')

    # Fixed point
    fp_numeric = np.array(FP2.subs(u, uvals[i]), dtype=float).flatten()
    axs[i].scatter(fp_numeric[0], fp_numeric[1],
                color='black', s=50, zorder=5, label='Saddle FP')

    axs[i].set_xlabel('x')
    axs[i].set_ylabel('y')
    axs[i].grid()
    axs[i].legend()
    axs[i].set_title(f"mu = {uvals[i]}")
    axs[i].set_xlim(0.3,0.5)
    axs[i].set_ylim(0.1,0.3)
fig.suptitle(f"Graphs showing homoclinical bifn occurs between these two mu, producing required bound")
plt.show()