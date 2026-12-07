import sympy as sp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

def find_lyapunov_exponents_for_lorenz_system(sigma,b,r,max_time,time_step=1e-2):
    # setup system
    x, y, z = sp.symbols('x y z')
    x_vec = [x,y,z]

    #Functions x_vec^dot = F
    f = sigma*(y - x)
    g = r*x - y - x*z
    h = x*y - b*z
    F = [f,g,h]
    Fn = [sp.lambdify(x_vec,Fi) for Fi in F]

    #Stability matrix
    J  = sp.zeros(3,3)
    for i in range(3):
        for j in range(3):
            J[i,j]  = sp.diff(F[i],x_vec[j])
    Jn = sp.lambdify(x_vec,J)

    # Original system
    def lorenz_system(t,X):
        xt = X[0]
        yt = X[1]
        zt = X[2]

        sol = [Fn[i](xt,yt,zt) for i in range(3)]
        return sol

    # Augmented system with deformation matrix
    def augmented_system(t,XM):
        X = XM[:3]
        M = XM[3:].reshape((3,3))

        dx = lorenz_system(t,X)
        Jx = Jn(X[0],X[1],X[2])

        dM = Jx @ M

        return np.concatenate([dx, dM.flatten()])

    #set time periods
    transient_time = max_time*0.2
    measured_time   = max_time - transient_time

    #IC for transient time
    X0 = [0.2, 0.2, 0.2]

    #solve through transient time
    sol = solve_ivp(lorenz_system,
                    t_span=(0, transient_time),
                    y0=X0,
                    atol = 1e-9,
                    rtol = 1e-9)

    # Ic for measurement time
    X = sol.y[:,-1]
    Q = np.eye(3)

    #values to track
    lyapunov_exponents = np.zeros(3)
    elapsed_time = 0
    progress_counter = 0

    lyapunov_exponents_t = ([],[],[]) # to track each lyapunov exponent
    range_t = []

    #solve through measure time
    while elapsed_time + time_step < measured_time:

        XM0 = np.concatenate([X,Q.flatten()])
        sol = solve_ivp(augmented_system,
                        t_span=(elapsed_time, elapsed_time + time_step),
                        y0=XM0,
                        atol = 1e-9,
                        rtol = 1e-9)
        
        X = sol.y[:3, -1]
        M = sol.y[3:, -1].reshape((3, 3))

        Q, R = np.linalg.qr(M)

        #save lyapunov exponent at each step
        for i in range(3):
            lyapunov_exponents_t[i].append(lyapunov_exponents[i]/elapsed_time)
        range_t.append(elapsed_time)

        #increment lyapunov exponent
        lyapunov_exponents += np.log(np.abs(np.diag(R)))

        if progress_counter == 0:
            print(f"\rElapsed time {elapsed_time:.4g}/{measured_time:.4g}", end="", flush=True)
        progress_counter = (progress_counter+ 1) % 100
        
        elapsed_time += time_step      
    print()
    lyapunov_exponents /= elapsed_time
    #print results
    print(f"Sum of Lyapunov exponents {sum(lyapunov_exponents):.2f}")
    print(f"individualy given as [{lyapunov_exponents[0]:.2f},{lyapunov_exponents[1]:.2f},{lyapunov_exponents[2]:.2f}]")

    #plot convergence
    for i in range(3):
        plt.plot(np.log(range_t),lyapunov_exponents_t[i],label=f"lam={lyapunov_exponents[i]:.2f}")
    plt.xlabel("log(t)")
    plt.ylabel("lambda")
    plt.title("Lyapunov exponents agaisnt time (to check convergence)")
    plt.legend()
    plt.show()

    return lyapunov_exponents



sigma1, b1, r1      = (10,8/3,28)
max_time, time_step = (500,1e-3)
#lyapunov_exponents = find_lyapunov_exponents_for_lorenz_system(sigma1,b1,r1,max_time,time_step)

sigma2, b2, r2      = (10,3,28)
max_time, time_step = (500,1e-3)
#lyapunov_exponents = find_lyapunov_exponents_for_lorenz_system(sigma2,b2,r2,max_time,time_step)

sigma3, b3, r3      = (16,5,320)
max_time, time_step = (500,1e-4)
lyapunov_exponents = find_lyapunov_exponents_for_lorenz_system(sigma3,b3,r3,max_time,time_step)