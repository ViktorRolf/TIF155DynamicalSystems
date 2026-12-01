import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

x, y, I, eps, a, b = sp.symbols('x y I eps a b')

xdot = (x-x**3*sp.Rational(1,3)-y+I) / eps
ydot = x + a -b*y

#Question A)
xdotA = xdot.subs(eps, 1)
ydotA = ydot.subs({a: sp.Rational(4,9), b: sp.Rational(5,9)})

y_in_terms_of_x = sp.solve(ydotA, y)[0]

eq1_in_I_and_x = xdotA.subs(y, y_in_terms_of_x)

I_in_terms_of_x = sp.solve(eq1_in_I_and_x, I)[0]

Jacobian = sp.Matrix([[xdotA.diff(x), xdotA.diff(y)],
                      [ydotA.diff(x), ydotA.diff(y)]])

x_star_for_hopf = list(sp.roots(sp.trace(Jacobian)).keys())
x_star_for_hopf_0 = x_star_for_hopf[0]
x_star_for_hopf_1 = x_star_for_hopf[1]

I_candidate_1 = I_in_terms_of_x.subs(x, x_star_for_hopf_0).simplify()
I_candidate_2 = I_in_terms_of_x.subs(x, x_star_for_hopf_1).simplify()

print("Question A)")
print(f"Candidate1: {I_candidate_1},  Candidate2: {I_candidate_2}")
print("0 < Candidate1 < 1,  Candidate2 > 1   => Choose Candidate1")
print(f"I_c = {I_candidate_1}")


#Question B)
resolution = 100
I_vals = np.linspace(0,1,resolution)
real_parts = []
imag_parts = []

eq1 = y_in_terms_of_x - y
for i in range(resolution):
    eq2 = (I_in_terms_of_x- I).subs(I, I_vals[i])

    sols = sp.nsolve((eq1, eq2), (x, y), (0, 0))
    xstar = sols[0]
    ystar = sols[1]

    Jacobian_at_star = Jacobian.subs({x: xstar, y: ystar})
    one_eigenvalue = list(Jacobian_at_star.eigenvals())[0]
    real_part     = sp.re(one_eigenvalue).evalf()
    imag_part = sp.Abs(sp.im(one_eigenvalue)).evalf()

    real_parts.append(real_part)
    imag_parts.append(imag_part)


plt.figure(figsize=(8, 8))
plt.plot(real_parts, imag_parts)
plt.xlabel("real part")
plt.ylabel("imaginary part")
plt.title("Eigenvalues parametrized by I from 0 to 1")


# plotting specific I
I_crit = I_candidate_1
eq2 = (I_in_terms_of_x- I).subs(I, I_crit)

sols = sp.nsolve((eq1, eq2), (x, y), (0, 0))
xstar = sols[0]
ystar = sols[1]

Jacobian_at_star = Jacobian.subs({x: xstar, y: ystar})
one_eigenvalue = list(Jacobian_at_star.eigenvals())[0]
real_part     = sp.re(one_eigenvalue).evalf()
imag_part = sp.Abs(sp.im(one_eigenvalue)).evalf()

plt.plot(real_part, imag_part, "o",label="Critical I")



plt.grid()
plt.legend()
plt.show()

#Question C)
ic_resolution = 20
grid_edge = 3
x_vals = np.linspace(-grid_edge,grid_edge,ic_resolution)
y_vals = np.linspace(-grid_edge,grid_edge,ic_resolution)
ics = []

for ix in x_vals:
    for iy in y_vals:
        if np.abs(ix) > grid_edge*0.9 or np.abs(iy) > grid_edge*0.9:
            ics.append([ix,iy])



def system(t, z, I):
    x, y = z

    a = 4/9
    b = 5/9
    eps = 1

    xdot = (x-x**3/3-y+I) / eps
    ydot = x + a -b*y

    return [xdot, ydot]

t_resolution = 1000
max_time = 100

I_small = I_candidate_1*0.8
I_large = I_candidate_1*1.2


titles = ["I < Ic, No limit cycle", "I > Ic, Limit cycle created (no trajectories reach center)"]
fig, ax = plt.subplots(1,2,figsize=(16, 8))
i = 0
for Ix in [I_small, I_large]:
    for ic in ics:
        sol = solve_ivp(system,
                        t_span=(0,max_time),
                        t_eval=np.linspace(0,max_time,t_resolution),
                        y0=[ic[0],ic[1]],
                        args=(Ix,)
                        )
        xc = sol.y[0]
        yc = sol.y[1]
        ax[i].plot(xc,yc,"k")
    
    ax[i].set_title(titles[i])
    ax[i].set_xlabel("x")
    ax[i].set_ylabel("y")
    ax[i].set_xlim((-grid_edge,grid_edge))
    ax[i].set_ylim((-grid_edge,grid_edge))
    i = 1

plt.show()



#Question D)

#First as in a
xdotD = xdot.subs(eps, sp.Rational(1,100))
ydotD = ydot.subs({a: 1, b: 1})

y_in_terms_of_x = sp.solve(ydotD, y)[0]

eq1_in_I_and_x = xdotD.subs(y, y_in_terms_of_x)

I_in_terms_of_x = sp.solve(eq1_in_I_and_x, I)[0]

Jacobian = sp.Matrix([[xdotD.diff(x), xdotD.diff(y)],
                      [ydotD.diff(x), ydotD.diff(y)]])

x_star_for_hopf = list(sp.roots(sp.trace(Jacobian)).keys())
x_star_for_hopf_0 = x_star_for_hopf[0]
x_star_for_hopf_1 = x_star_for_hopf[1]

I_candidate_1 = I_in_terms_of_x.subs(x, x_star_for_hopf_0).simplify()
I_candidate_2 = I_in_terms_of_x.subs(x, x_star_for_hopf_1).simplify()

print("\nQuestion D)")
print(f"Candidate1: {I_candidate_1},  Candidate2: {I_candidate_2}")
print("0 < Candidate1 < 1,  Candidate2 > 1   => Choose Candidate1")
Ic = I_candidate_1
print(f"I_c = {Ic}")


below_Ic = Ic*0.5
eq1 = xdotD.subs(I, below_Ic)
eq2 = ydotD
sol = sp.nsolve((eq1,eq2),(x,y),(-1,0))
xstar = sol[0].evalf()
ystar = sol[1].evalf()






ic_resolution = 20
grid_edge = 2.2
x_vals = np.linspace(-grid_edge,grid_edge,ic_resolution)
y_vals = np.linspace(-grid_edge,grid_edge,ic_resolution)
ics = [[xstar,ystar-0.5],
       [xstar,ystar-0.1]]


def system(t, z, Iv):
    x, y = z

    a = 1
    b = 1
    eps = 0.01

    xdot = (x-x**3/3-y+Iv) / eps
    ydot = x + a -b*y

    return [xdot, ydot]

t_resolution = 1000
max_time = 3

colors = ["red","blue","green"]
plt.figure(figsize=(8, 8))

for i in range(len(ics)):
    sol = solve_ivp(system,
                    t_span=(0,max_time),
                    t_eval=np.linspace(0,max_time,t_resolution),
                    y0=[ics[i][0],ics[i][1]],
                    args=(below_Ic, )
                    )
    xc = sol.y[0]
    yc = sol.y[1]
    plt.plot(xc,yc,"-",color=colors[i],label=f"ystar={round(ics[i][1],4)}")
    plt.plot(ics[i][0],ics[i][1],"o",color=colors[i])

plt.plot(xstar,ystar,"ko",label="FP")

#Nullclines
x_nullcline = sp.solve(xdotD.subs(I,below_Ic),y)[0]
y_nullcline = sp.solve(ydotD,y)[0]

x_nullcline_vals = []
y_nullcline_vals = []

for ix in x_vals:
    x_nullcline_vals.append( x_nullcline.subs(x, ix).evalf() ) 
    y_nullcline_vals.append( y_nullcline.subs(x, ix).evalf() )
    
plt.plot(x_vals, x_nullcline_vals,  '-',color="gray",  label="xdot = 0")
plt.plot(x_vals, y_nullcline_vals, '-',color="black", label="ydot = 0")


plt.title("Two representative trajectories and nullclines for the system given an I < Ic.")
plt.xlabel("x")
plt.ylabel("y")
plt.xlim((-grid_edge,grid_edge))
plt.ylim((-grid_edge,grid_edge))
plt.legend()
plt.grid()
plt.show()



#Question E)
x_nullcline = sp.solve(xdotD.subs(I,1),y)[0]
y_nullcline = sp.solve(ydotD,y)[0]

print("\nD) ")
print(f"xdot = 0 : y(x) = {x_nullcline}")
print(f"ydot = 0 : y(x) = {y_nullcline}")

x_nullcline_dydx = sp.diff(x_nullcline,x)
print(f"For x nullcline: dy/dx = {x_nullcline_dydx}")
x_for_extreme_points = list(sp.solve(x_nullcline_dydx,x))

ymin = x_nullcline.subs(x,x_for_extreme_points[0])
ymax = x_nullcline.subs(x,x_for_extreme_points[1])

#Find x>0 on the nullcline where y=ymin x(ymin)
sols = list(sp.solve(x_nullcline-ymin,x))
xpos_of_ymin = [ix for ix in sols if ix > 0][0]

print(f"(x(y_min),y_min)=({xpos_of_ymin},{ymin})\n(x_max=x(y_max),y_max)=({x_for_extreme_points[1]},{ymax})")

