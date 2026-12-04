import sympy as sp
from scipy.integrate import solve_ivp
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress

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


#Find FPs and set numeric funcs for them
FPs = sp.solve([f,g],x,y,dict=True)
def FP0_numeric_func(u):
    return [0,0]

FP1_x = sp.lambdify(u,FPs[1][x])
FP1_y = sp.lambdify(u,FPs[1][y])
def FP1_numeric_func(u):
    return [float(FP1_x(u)),float(FP1_y(u))]

#find eigvals and eigvects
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
# We see that one eig is 'always' negative and one positive (from this)
urange = np.linspace(-1,2,100)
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

#Started at larger range worked downwards
uvals = np.arange(0.0658,0.0662,0.00001)
end_time = 13
tolerence = 1e-5

#setting symbolic ICs, the correct directions are these since (0,0) is on the left
FP2 = sp.Matrix([FPs[1][x], FPs[1][y]])
epsilon = 1e-3
initial_conditon_unstable_m   = FP2 - 1e-2*eigenvects[unstable_index]
#initial_conditon_stable_m     = FP2 - epsilon*eigenvects[stable_index]
#initial_conditon_unstable_p   = FP2 + epsilon*eigenvects[unstable_index]
initial_conditon_stable_p     = FP2 + epsilon*eigenvects[stable_index]

minimum_dist = 1000
minimum_u = 0
for i in range(len(uvals)):
    #convert ICs to numpy for solve_ivp
    y0_unstable_m = np.array(initial_conditon_unstable_m.subs(u, uvals[i]),
                           dtype=float).flatten()
    y0_stable_p   = np.array(initial_conditon_stable_p.subs(u, uvals[i]),
                           dtype=float).flatten()

    sol_backward_p  = solve_ivp(numerical_system,
                              t_span=[0,-end_time],
                              y0 = y0_stable_p,
                              rtol=tolerence,
                              args=(uvals[i],))
    

    stable_trajectory_p   = sol_backward_p.y.T
    distances = [np.linalg.norm(pi-y0_unstable_m) for pi in stable_trajectory_p]
    new_dist = min(distances)
    if new_dist < minimum_dist:
        minimum_dist = new_dist
        minimum_u = uvals[i]
        kept_homoclinic_trajectory = stable_trajectory_p

rounding_precision = 3
u_crit = round(minimum_u, ndigits=rounding_precision)
print(f"{u_crit} achieves the minimum distance!")



#b)
x_lower, x_upper = (-1,1)
y_lower, y_upper = (-1,1)


u_values = (round(-u_crit*2, ndigits=rounding_precision), 
            0,
            round(u_crit/2, ndigits=rounding_precision), 
            u_crit, 
            round(u_crit*3, ndigits=rounding_precision))
len_u_values = len(u_values)
FP0_labels = ["Stable Spiral FP",
              "Linear Center FP/Hopf bif",
              "Unstable Spiral FP",
              "Unstable Spiral FP",
              "Unstable Spiral FP"]
FP1_labels = ["Saddle-node FP"]*len_u_values

N = 10
x_values = np.linspace(x_lower,x_upper,N)
y_values = np.linspace(y_lower,y_upper,N)

ICs = [[xi,yi] 
       for xi in x_values
       for yi in y_values]

tolerence = 1e-4
end_time = 50

def exit_box(t, z, *args):
    box = 4
    return min(
        z[0] + box,
        box - z[0],
        z[1] + box,
        box - z[1]
    )
exit_box.terminal = True
exit_box.direction = -1



fig, axs = plt.subplots(
    2, 3,
    figsize=(12, 7),
    constrained_layout=True
)
for i in range(len_u_values):
    c1 = i // 3
    c2 = i % 3
    for ic in ICs:
        solution  = solve_ivp(numerical_system,
                              t_span=[0,end_time],
                              y0 = ic,
                              rtol=tolerence,
                              args=(u_values[i],),
                              events=exit_box)

        trajectory = solution.y.T
        axs[c1,c2].plot(trajectory[:,0],trajectory[:,1],color="gray")

    if i == 2: # Plot lc
        solution  = solve_ivp(numerical_system,
                              t_span=[0,100],
                              y0 = [0,0.27],
                              rtol=tolerence,
                              args=(u_values[i],),
                              events=exit_box)

        trajectory = solution.y.T
        axs[c1,c2].plot(trajectory[:,0],trajectory[:,1],color="Blue",label="Limit cycle")

    axs[c1,c2].set_xlabel('x')
    axs[c1,c2].set_ylabel('y')
    axs[c1,c2].grid()      
    axs[c1,c2].set_title(f"mu = {u_values[i]}")
    axs[c1,c2].set_xlim(x_lower,x_upper)
    axs[c1,c2].set_ylim(y_lower,y_upper)
    axs[c1,c2].set_aspect('equal', adjustable='box')
    axs[c1,c2].scatter(FP0_numeric_func(u_values[i])[0],FP0_numeric_func(u_values[i])[1],color="red",marker="o",label=FP0_labels[i])
    axs[c1,c2].scatter(FP1_numeric_func(u_values[i])[0],FP1_numeric_func(u_values[i])[1],color="red",marker="o",label=FP1_labels[i])
    if (c1,c2) == (1,0):
        axs[c1,c2].plot(kept_homoclinic_trajectory[:,0],kept_homoclinic_trajectory[:,1],color="blue",label="Homoclinic Orbit")     
    axs[c1,c2].legend()

axs[1,2].set_aspect('equal', adjustable='box')
fig.suptitle("Phase plots for many mu cases")
plt.show()




#e)
N=100

#Numerically find t1s and convert to gamma
t0s = []
gamma = []
u_fitvals = np.linspace(u_crit*0.995,u_crit*0.999,N)
for ux in u_fitvals:
    solution  = solve_ivp(numerical_system,
                              t_span=[0,100],
                              y0 = [0.1,0.1],
                              rtol=1e-9,
                              args=(ux,),
                              events=exit_box)
    times = solution.t
    trajectory = solution.y.T

    cut_index = int(0.6*len(times))
    times_LC      = times[cut_index:]
    trajectory_LC = trajectory[cut_index:]

    peaks, _ = find_peaks(trajectory_LC[:, 0])

    peak_times = times_LC[peaks]

    periods = np.diff(peak_times)

    if len(periods) > 0:
        t0 = np.mean(periods)
    else:
        t0 = None
    t0s.append(t0)

    #print(float(eigenvals[1].subs(u, ux).evalf()*t0))
    gamma.append(np.exp(-float(eigenvals[1].subs(u, ux).evalf()*t0)))
    '''
    plt.plot(trajectory_LC[:,0],trajectory_LC[:,1],color="gray")
    plt.scatter(FP0_numeric_func(ux)[0],FP0_numeric_func(ux)[1],color="red",marker="o")
    plt.scatter(FP1_numeric_func(ux)[0],FP1_numeric_func(ux)[1],color="blue",marker="o")
    plt.show()
    '''
#Linear fit to 'ln gam   equiv   a ln(abs(u-u_c)) + lnA

X = np.log(np.abs(u_crit- u_fitvals))
Y = np.log(gamma)

fit = linregress(X, Y)

a = fit.slope
A = np.exp(fit.intercept)
print(A)
print(f"Fitted value for a={round(a,4)}")

Tmu = []
for ux in u_fitvals:
    neg_ln_gamma = -np.log(A)+a*np.log(1/np.abs(ux-u_crit))
    Tmu.append(neg_ln_gamma / float(eigenvals[1].subs(u, ux).evalf()))

plt.plot(u_fitvals - u_crit,Tmu,label="Fitted line")
plt.plot(u_fitvals - u_crit,t0s,label="Observed times")
plt.xlabel("u - u_crit")
plt.ylabel("T")
plt.title("Plot of fitted vs observed times")
plt.show()