# %%
r"""
Rolling Ball on Uneven Street with solve_ivp
============================================

Objectives
----------

- Show a slighly nontrivial way of using SciPy's solve_ivp for event detection.
- Show the use of quaternions to represent the orientation.

Description
-----------

n balls of radii :math:`r_{Dmc}` and masses :math:`m_{Dmc}` roll on an
uneven street, which is smooth so at any time there is exactly one point of
contact with the street. Rolling is without slipping.
They are enclosed by a circular wall of radius :math:`r_W`, whose center is
at the origin of the coordinate system.
Collision forces are modeled using Hunt-Crossley's method.
It is essentially the same as shown here:
https://pydy.org/pst-notebooks/examples/plot_rolling_balls_julia_projection.html
except now **solve_ivp** from SciPy is used for the integration.

Notes
-----

- events, that is a collision between the balls or with the wall are detected
  with solve_ivp's event detection mechanism. Here when a penetration starts,
  event goes from negative to positive (just so defined). As there is some
  penetration, the event gets stuck. The trick is to switch the ''detection
  direction'' after the event is triggered, so that solve_ivp will look for
  the end of the penetration and will not get stuck.
  In addition, this gives the exact times when collisions start and when they
  end.

**States**

- :math:`CPx_i, CPz_i` : coordinates of the contact point of the i-th ball
  with the street.
- :math:`CPux_i, CPUz_i` : velocities of the contact point of the i-th ball
  with the street.
- :math:`q_{ij}` : The j-th component of the unit quaternion representing the
  orientation of the i-th ball.
- :math:`u_{ij}` : :math:`\dot q_{ij}`, the time derivative of the j-th
  component of the unit quaternion representing the orientation of the
  i-th ball.

**Parameters**

- :math:`r_{Dmc}` : radius of the i-th ball.
- :math:`m_{Dmc}` : mass of the i-th ball.
- :math:`r_W` : radius of the circular wall enclosing the balls.
- :math:`k_0` : stiffness constant used in Hunt-Crossley's collision model.
- :math:`k_{0W}` : stiffness constant used in Hunt-Crossley's collision model
  for collisions with the circular wall.
- :math:`c_\tau` : experimental factor used in Hunt-Crossley's collision model.
- :math:`\mu` : coefficient of speed dependent friction between the balls.
- :math:`\mu_W` : coefficient of speed dependent friction between balls and
  the circular wall.

"""
# %%
import sympy.physics.mechanics as me
import sympy as sm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mp
from itertools import permutations
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
from matplotlib import animation
from matplotlib.patches import Circle

# %%
#  Hunt-Crossley's Method
#
#   Reference is this article:
#   https://www.sciencedirect.com/science/article/pii/S0094114X23000782
#
#   This is with dissipation during the collision, the general force is given
#   in (63) as
#
#   :math:`f_n = k_0 \cdot \rho + \chi \cdot \dot \rho`, with :math:`k_0` as
#   below, :math:`\rho` the penetration, and :math:`\dot\rho` the speed of the
#   penetration.
#   The more realistic force (64) below uses :math:`\rho^n`; in the article it
#   is stated that the exponent :math:`n = \frac{3}{2}` is a good choice,
#   it is derived in Hertz' approach. (This exponent :math:`n` has nothing to
#   do with the number
#   of discs :math:`n`.) Of course, :math:`\rho, \dot\rho` must be
#   the signed magnitudes of the respective vectors.
#
#   A more realistic force is given in (64) as:
#   :math:`f_n = k_0 \cdot \rho^n + \chi \cdot \rho^n\cdot \dot \rho`, as this
#   avoids discontinuity at the moment of impact.
#
#   **Hunt and Crossley** give this value for :math:`\chi`, see table 1:
#
#   :math:`\chi = \dfrac{3}{2} \cdot(1 - c_\tau)
#   \cdot \dfrac{k_0}{\dot \rho^{(-)}}`,
#
#   where :math:`c_\tau = -\dfrac{v_1^{(+)} -
#   v_2^{(+)}}{v_1^{(-)} - v_2^{(-)}}`,
#   where :math:`v_i^{(-)}, v_i^{(+)}`
#   are the speeds of :math:`body_i`, before and after the collision, see (45)
#   (the minus sign makes :math:`c_\tau` positive,
#   as the relative speed
#   changes sign during the collision), :math:`\dot\rho^{(-)}` is the speed
#   right at the time the impact starts. :math:`c_\tau` is an experimental
#   factor, apparently around 0.8 for steel.
#
#   Using (64), this results in their expression for the force:
#
#   :math:`f_n = k_0 \cdot \rho^n \left[1 + \dfrac{3}{2} \cdot(1 - c_\tau)
#   \cdot \dfrac{\dot\rho}{\dot\rho^{(-)}}\right]`
#
#   with :math:`k_0 = \frac{4}{3\cdot(\sigma_1 + \sigma_2)} \cdot
#   \sqrt{\frac{R_1
#   \cdot R_2}{R_1 + R_2}}`, where :math:`\sigma_i = \frac{1 - \nu_i^2}{E_i}`,
#   with :math:`\nu_i` = Poisson's ratio, :math:`E_i` = Young's modulus,
#   :math:`R_1, R_2` the radii of the colliding bodies, :math:`\rho` the
#   penetration depth. All is near equations (54) and (61) of this article.
#
#   As per the article, :math:`n = \frac{3}{2}` is always to be used.
#   Strictly, :math:`k_0` and the exponent :math:`\frac{3}{2}` are Hertz'
#   result for spheres.
#
#   *spring energy* = :math:`k_0 \cdot \int_{0}^{\rho} k^{3/2}\,dk =
#   k_0 \cdot\frac{2}{5} \cdot \rho^{5/2}`
#   I assume, the dissipated energy cannot be given in closed form, at
#   least the article does not give one.
#
#   *Notes*
#
# - :math:`c_\tau = 1.0` gives **Hertz's** solution to the impact problem, also
#   described in the article.
# - From the balls' point of view, the wall is concave. I model this by taking
#   :math:`R_2 = -R_W`.
#


# %%
# Used to exit a loop.


class Rausspringen(Exception):
    pass


# %%
# Some control settings.

n = 3       # Number of balls
rumpel = 3   # the higher the number the more 'uneven the street'.
term_info = True  # if True, term info is displayed

if n < 2 or not isinstance(n, int):
    raise ValueError("n must be an integer greater than or equal to 2")

if rumpel < 1 or not isinstance(rumpel, int):
    raise ValueError("rumpel must be an integer greater than or equal to 1")


# %%
# Define the surface and the osculating circles.

x, z = sm.symbols('x, z')
amplitude, frequenz = sm.symbols('amplitude, frequenz')


def gesamt(x, z, amplitude, frequenz):
    strasse = sum([amplitude/j * (sm.sin(j*frequenz * x) +
                                  sm.sin(j*frequenz * z))
                   for j in range(1, rumpel)])
    strassen_form = (frequenz/4. * x)**2 + (frequenz/4. * z)**2
    return strassen_form + strasse


# %%
# Radii of osculating circles in X / Z directions.
r_max_x = (
    (sm.S(1.) + (gesamt(x, z, amplitude, frequenz).diff(x))**2)**sm.S(3/2) /
    gesamt(x, z, amplitude, frequenz).diff(x, 2))
r_max_z = (
    (sm.S(1.) + (gesamt(x, z, amplitude, frequenz).diff(z))**2)**sm.S(3/2) /
    gesamt(x, z, amplitude, frequenz).diff(z, 2))


# %%
# Kane's Equations of Motion
# --------------------------
#
# Set up the geometry.

N = me.ReferenceFrame('N')
O = me.Point('O')
t = me.dynamicsymbols._t
O.set_vel(N, 0)

# %%
# Centers of the balls.
Dmc = [me.Point(f'Dmc{i}') for i in range(n)]

# %%
# Contact points of the balls with the street.
CP = [me.Point(f'CP{i}') for i in range(n)]

# %%
# Particle on each ball.
Pcle = [me.Point(f'Pcle{i}') for i in range(n)]

# %%
# Body fixed frames of the balls.
A = [me.ReferenceFrame(f'A{i}') for i in range(n)]

# %%
# Define the coordinates of the contact points of the balls in the X and Z
# directions.
CPx = me.dynamicsymbols(f'CPx:{n}')
CPz = me.dynamicsymbols(f'CPz:{n}')
CPux = me.dynamicsymbols(f'CPux:{n}')
CPuz = me.dynamicsymbols(f'CPuz:{n}')

# %%
# Rotation of the balls about their body fixed frames, quaternions used.
q = list(me.dynamicsymbols(f'q{i}{j}') for i in range(n)
         for j in range(4))

# %%
# q[i].diff(t) := u[i]
u = list(me.dynamicsymbols(f'u{i}{j}') for i in range(n)
         for j in range(4))

# %%
# Some constants.
mDmc, mPcle, rDmc, rW, g = sm.symbols('mDmc mPcle rDmc rW g')
ctau, k0, k0W = sm.symbols('ctau k0  k0W')
mu, muW = sm.symbols('mu muW')

# %%
# Speeds right before impacts ball with wall.
rhodtwall = me.dynamicsymbols(f'rhodtwall:{n}')

# %%
# Speeds right before impact of ball_i with ball_j.
pairs = list(permutations(range(n), 2))
n_pairs = len(pairs)
rhodtmax = [sm.symbols(f'rhodtmax{i}{j}') for i, j in pairs]

# %%
# Virtual speeds and reaction forces on CP[0].
auxx, auxy, auxz, fx, fy, fz = me.dynamicsymbols('auxx auxy auxz fx fy fz')

# %%
# CP[0] is outside the loop below as the virtual speed auxxy is added.
CP[0].set_pos(O, CPx[0] * N.x +
              gesamt(CPx[0], CPz[0], amplitude, frequenz) * N.y +
              CPz[0] * N.z)
CP[0].set_vel(N, CPux[0] * N.x +
              gesamt(CPx[0], CPz[0], amplitude, frequenz).diff(t) * N.y +
              auxy * N.y +
              CPuz[0] * N.z)

# %%
# Location and speeds of contact points.
for i in range(1, n):
    CP[i].set_pos(O, CPx[i] * N.x +
                  gesamt(CPx[i], CPz[i], amplitude, frequenz) * N.y +
                  CPz[i] * N.z)
    CP[i].set_vel(N, CPux[i] * N.x +
                  gesamt(CPx[i], CPz[i], amplitude, frequenz).diff(t) * N.y +
                  CPuz[i] * N.z)


for i in range(n):
    print(f'Orienting ball {i} with quaternion {q[i*4: (i+1)*4]}')
    A[i].orient_quaternion(N, (q[i*4: (i+1)*4]))

# %%
# If the contact point of :math:`ball_i` is at :math:`P(x_0 / z_0)`
# its center :math:`Dmc_i` is at distance :math:`r_{Dmc}` from it, in direction
# of the normal of the street at this point.


def normal(x, z, amplitude, frequenz):
    # returns the upward normal vector of the surface at (x, z)
    nx = gesamt(x, z, amplitude, frequenz).diff(x)
    nz = gesamt(x, z, amplitude, frequenz).diff(z)
    return (-nx * N.x + N.y - nz * N.z).normalize()


for i in range(n):
    Dmc[i].set_pos(CP[i], rDmc * normal(CPx[i], CPz[i], amplitude, frequenz))
    Pcle[i].set_pos(Dmc[i], rDmc * A[i].z)


# %%
# Use the no slip condition, to get the constraints for CPux, CPuz.

constr_no_slip = []
repl_dict = {i: j for i, j in zip([v.diff(t) for v in CPx + CPz], CPux + CPuz)}
repl_dict.update({i.diff(t): j for i, j in zip(q, u)})
for i in range(n):
    v_1 = me.msubs(Dmc[i].pos_from(O).diff(t, N), repl_dict)
    v_2 = me.msubs(rDmc * A[i].ang_vel_in(N).cross(normal(
        CPx[i], CPz[i], amplitude, frequenz)), repl_dict)
    constr_no_slip.append(v_1 - v_2)

constr_no_slip = sm.Matrix(
    [[c.dot(N.x) for c in constr_no_slip],
     [c.dot(N.z) for c in constr_no_slip]],
)

constr_no_slip = constr_no_slip.reshape(2*n, 1)
print("Constraint matrix for no slip condition:")
constr_no_slip.shape

# %%
# Needed below to get consistent initial velocities for the contact points.
AA, bb = sm.linear_eq_to_matrix(constr_no_slip, CPux + CPuz)
CP_speeds = AA.LUsolve(bb)

# %%
# Quaternion constraints.

constr_quat = []
for i in range(n):
    constr_quat.append(q[i*4]**2 + q[i*4+1]**2 + q[i*4+2]**2 + q[i*4+3]**2 - 1)

constr_quat = sm.Matrix(constr_quat)
constr_quat_dt = constr_quat.diff(t)

print("Quaternion velocity constraints:")
constr_quat_dt

# %%
# Colliding forces between :math:`ball_i` and :math:`ball_j` as per
# Hunt Crossley formula explained above.


def abstand(p1, p2):
    # abstand > 0 means penetration of the balls
    # abstand < 0 means the balls are separated
    distanz = 2 * rDmc - p2.pos_from(p1).magnitude()
    return distanz


def rho_dot_ball(p1, p2):
    # speed of approach of p1 and p2 along the line connecting them
    # v1 > 0 means the balls are approaching each other
    # v1 < 0 means the balls are moving apart
    v1 = (p1.vel(N) - p2.vel(N)).dot(p2.pos_from(p1).normalize())
    return v1


# %%
# Force exerted by the balls colliding with each other.


def HC_disc(P1, P2, ctau, rhodtmax, k0):
    '''
Calculates the contact force **exerted by P1 on P2**, according to the
Hunt-Crossley formula given above.
I assume, that the contact force always acts along the line P1/P2. I think,
this is a fair assumption if the colliding discs are homogeneous.

The variables in the list are

- N is the inertial frame
- P1, P2 are the centers of the two discs
- ctau, the experimental constant needed
- rhodtmax, the speed of approach of P1 and P2, right at the impact time,
  measured in N. It is recorded by the event during the integration.
- k0 is the force constant
    '''
    rho = abstand(P1, P2)  # rho > 0 when penetration takes place
    rhodt = rho_dot_ball(P1, P2)

    # if rho < 0, there is no penetration, so set it to 0 to avoid issues
    # with rho**(3/2)
    rho = sm.Max(rho, sm.S(0))

    kraft = (k0 * rho**(3/2) * (1. + 3./2. * (1 - ctau) *
                                (rhodt/sm.Abs(rhodtmax))) *
             sm.Heaviside(rho, 0.) * P2.pos_from(P1).normalize())

    return kraft


# %%
# Force the wall exerts on the ball.


def abstand_wall(P1):
    """Calculate the distance from a ball to the wall.
    Obviously, the distance from a ball to the wall is along the line from O
    to the ball's center.
    abstand > 0 means penetration of the wall.
    abstand < 0 means the ball is away from the wall.
    """
    richtung = P1.pos_from(O)
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).magnitude()
    abstand = richtung + rDmc - rW
    return abstand


def rho_dot_wall(P1):
    """Calculate the rate of change of the distance from a ball to the wall.
    rho_dot > 0 means the ball is moving towards the wall.
    rho_dot < 0 means the ball is moving away from the wall.
    """
    v = P1.vel(N)
    richtung = P1.pos_from(O)
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).normalize()
    rho_dot = v.dot(richtung)
    return rho_dot, richtung


# %%


def HC_wall(P1, ctau, rhodtwall, k0W):

    '''
Calculates the contact force exerted by the wall on P1, according to the
Hunt-Crossley formula given above. The contact force acts in the direction
normal to the tangent of the wall at the contact point, that is along the
line from the origin through P1, pointing inward.

The variables in the signature are

- N is the inertial frame
- P1 is the center of the disc
- ctau, the experimental constant needed
- rhodtwall, the speed with which P1 moves into the wall right at the impact.
  It is recorded by the event during the integration.
- k0W is the force constant.
    '''
    rho = abstand_wall(P1)
    # positive while the disc moves into the wall
    rhodt, richtung = rho_dot_wall(P1)
    heavi = sm.Heaviside(rho, 0.)
    # if rho < 0, there is no penetration. This avoids problems with rho**(3/2)
    rho = sm.Max(rho, sm.S(0))

    kraft = (k0W * rho**(3/2) * (1. + 3./2. * (1 - ctau) *
                                 (rhodt/sm.Abs(rhodtwall))) *
             heavi * (-richtung))

    return kraft


# %%
# **Friction when a ball hits another ball**
#
# The friction force at the contact point is replaced by a free moment
# :math:`\tau` and a force :math:`F` acting on the mass center of the disc.
#
# This website:
# https://math.stackexchange.com/questions/2195047/solve-the-vector-cross-product-equation
#
# gives: :math:`b = a \times x \rightarrow x = \dfrac{b \times a}{|a|^2}`
#
# This way, one can easily get the force acting on P1
#
# The torque is :math:`\tau = a \times F` with
# :math:`a = \frac{1}{2} \cdot \overrightarrow{P_1 P_2}`, so
# :math:`F = \dfrac{\tau \times a}{|a|^2}`

# %%
def friction_disc(A1, A2, P1, P2, ctau, rhodtmax, k0, mu):
    '''
When two discs collide, their surface speed in general will be different.
By assumption there is a force caused by speed dependent friction.
Here I calculate the force acting on the
contact point CP1 of P1 in direction of the tangent on disc1, whose center
is P1, proportional to Delta v = v(CP2) - v(CP1) and the magnitude of
the collision force.

* v(CP2) - v(CP1)
* the magnitude of the collision force which P2 exerts on P1
* the coefficient of friction mu

The force on CP is equivalent to a force on Dmc
and a torque on A.
This avoids the need to carry around the contact point as a separate point.


Returns [force on P1, torque on A1].
    '''
    CPa, CPb = sm.symbols('CPa, CPb', cls=me.Point)

    abstand = P2.pos_from(P1)
    # contact point, seen as a point of disc 1
    CPa.set_pos(P1, abstand / 2.)
    CPa.v2pt_theory(P1, N, A1)

    # contact point, seen as a point of disc 2
    CPb.set_pos(P2, -abstand / 2.)
    CPb.v2pt_theory(P2, N, A2)
    delta_v = CPb.vel(N) - CPa.vel(N)

    force_coll = HC_disc(P2, P1, ctau, rhodtmax, k0).magnitude()
    force_fric = (force_coll * mu * delta_v)

    heavi = sm.Heaviside(2. * rDmc - abstand.magnitude(), 0.)

    # torque of the friction force about the center P1
    torque = 0.5 * abstand.cross(force_fric) * heavi

    # the component of the friction force perpendicular to abstand, which
    # acts on the center P1: F = (tau x a) / |a|^2 with a = abstand / 2
    kraft = torque.cross(abstand) / (0.5 * me.dot(abstand, abstand))

    return kraft, torque


# %%
# **Friction when a ball hits the wall**
#
# Same idea as above.


def friction_wall(A1, P1, ctau, rhodtwall, k0W, mu):
    '''
When a disc collides with the wall, there will be a force due to friction.
I calculate the force due to friction on the contact point CP1.
This force is parallel to the tangent of the wall at the contact point,
and proportional to

* the speed of CP1
* the magnitude of the collision force
* the coefficient of friction mu

Returns [force on P1, torque on A1].
    '''

    richtung = P1.pos_from(O)
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).normalize()
    # outward unit vector, from the center of the wall through P1
    # n_out = vektor.normalize()
    # penetration, positive during contact
    rho = abstand_wall(P1)
    heavi = sm.Heaviside(rho, 0.)

    # contact point on the disc: at distance r from P1, toward the wall
    CPa = me.Point('CPa')
    CPa.set_pos(P1, rDmc * richtung)
    v_CPa = CPa.v2pt_theory(P1, N, A1)

    # Only the speed component perpendicular to richtung matters for friction
    v_CPa = v_CPa - (v_CPa.dot(richtung)) * richtung

    force_coll = HC_wall(P1, ctau, rhodtwall, k0W).magnitude()
    force_fric = -force_coll * mu * v_CPa

    # torque about P1
    torque0 = CPa.pos_from(P1).cross(force_fric) * heavi
    kraft0 = torque0.cross(richtung) / rDmc

    return [kraft0, torque0]


# %%
# Create the bodies.

bodies = []
inert = 2 / 5 * mDmc * rDmc**2
for i in range(n):
    iXX = me.inertia(A[i], inert, inert, inert)
    bodies.append(me.RigidBody('ball' + str(i), Dmc[i], A[i], mDmc,
                               (iXX, Dmc[i])))
    bodies.append(me.Particle('particle' + str(i), Pcle[i], mPcle))

# %%
# Forces acting on the particles and the bodies.

FL = []

# %%
# Gravitational forces.
for i in range(n):
    FL.append((Dmc[i], -mDmc * g * N.y))
    FL.append((Pcle[i], -mPcle * g * N.y))

# %%
# :math:`\text{ball}_i` hitting :math:`\text{ball}_j`.
for zaehler, (i, j) in enumerate(pairs):
    FL.append((Dmc[i], HC_disc(Dmc[j], Dmc[i], ctau, rhodtmax[zaehler], k0)))

# %%
# :math:`\text{ball}_i` hitting the wall.
for i in range(n):
    FL.append((Dmc[i], HC_wall(Dmc[i], ctau, rhodtwall[i], k0W)))

# %%
# Friction due to :math:`\text{ball}_i` hitting :math:`\text{ball}_j`.
for zaehler, (i, j) in enumerate(pairs):
    kraft, torque = friction_disc(A[i], A[j], Dmc[i], Dmc[j], ctau,
                                  rhodtmax[zaehler], k0, mu)
    FL.append((Dmc[i], kraft))
    FL.append((A[i], torque))

# %%
# Friction due to :math:`\text{ball}_i` hitting the wall
for i in range(n):
    kraft, torque = friction_wall(A[i], Dmc[i], ctau,
                                  rhodtwall[i], k0W, muW)
    FL.append((Dmc[i], kraft))
    FL.append((A[i], torque))

# %%
# Reaction forces on :math:`\text{CP}[0]`.
FL.append((Dmc[0], fx * N.x + fy * N.y + fz * N.z))


# %%
# Velocity constraints.
#
# Add the virtual velocities for CP[0] to its constraints.
constr_no_slip[0] = constr_no_slip[0] + auxx
constr_no_slip[n] = constr_no_slip[n] + auxz

# %%
# Combine the velocity constraints.
speed_constr = constr_no_slip.col_join(constr_quat_dt)

# %%
# Kinematic differential equations.

kd = sm.Matrix([
    *[i.diff(t) - j for i, j in zip(q, u)],
    *[i.diff(t) - j for i, j in zip(CPx + CPz, CPux + CPuz)]
])

# %%
# Kane's Equations.

q_ind = CPx + CPz + q
u_ind = [x for i, x in enumerate(u) if i % 4 != 0]
u_dep = CPux + CPuz + [x for i, x in enumerate(u) if i % 4 == 0]
aux = [auxx, auxy, auxz]

kane = me.KanesMethod(
    N,
    q_ind=q_ind,
    u_ind=u_ind,
    u_dependent=u_dep,
    kd_eqs=kd,
    velocity_constraints=speed_constr,
    u_auxiliary=aux,
)

fr, frstar = kane.kanes_equations(bodies, FL)

# %%
# Substitute reaction forces, virtual velocities and accelerations
# with zero in the forcing vector.
react_dict = ({i: 0 for i in aux} |
              {i.diff(t): 0 for i in aux} |
              {i: 0 for i in [fx, fy, fz]})


react1_dict = {i: 0 for i in aux} | {i.diff(t): 0 for i in aux}

MM = kane.mass_matrix_full
force = me.msubs(kane.forcing_full, react_dict)
react_force = me.msubs(kane.auxiliary_eqs, react1_dict)

if term_info:
    print(f"MM contains {sm.count_ops(MM):,} operations")
    print(f"force contains {sm.count_ops(force):,} operations")
    print(f"react_force contains {sm.count_ops(react_force):,} operations")


# %%
# The reaction forces depend on the accelerations of the generalized
# coordinates. They are replaced by place holders. The numerical values
# will be substituted later.

rhs = [sm.symbols(f"rhs{i}") for i in range(len(CPux + CPuz + u))]
rhs_dict = {i.diff(t): rhs[j] for j, i in enumerate(CPux + CPuz + u)}
react_force = me.msubs(react_force, rhs_dict)

# %%
# The reaction forces are linear in react_force.

A_react, b_react = sm.linear_eq_to_matrix(react_force, [fx, fy, fz])
react = A_react.LUsolve(b_react)

# %%
# Compilation.

in_contact = set()

qL = q_ind + u_ind + u_dep
pL = ([mDmc, mPcle, rDmc, rW, ctau, g, mu, muW, k0, k0W, amplitude, frequenz] +
      rhodtmax + rhodtwall)

MM_lam = sm.lambdify(qL + pL, MM, cse=True)
force_lam = sm.lambdify(qL + pL, force, cse=True)
react_lam = sm.lambdify(qL + rhs + pL, react, cse=True)

# %%
# Fill the events list for solve_ivp.

ic = sm.symbols('ic')


def distanz_ball():
    # distance positive if penetration.
    return 2 * rDmc - Dmc[i].pos_from(Dmc[j]).magnitude()


# %%
# Only i < j are considered, the equal event j < i may 'confuse' solve_ivp,
# as events are investigated consequtively.

event_list_balls = []
for i, j in pairs:
    if i < j:
        event_list_balls.append(sm.lambdify((t, qL, pL, ic), distanz_ball(),
                                            cse=True))


def distance_wall():
    """Calculate the distance from a ball to the wall.
    Obviously, the distance from a ball to the wall is along the line from O
    to the ball's center.
    abstand > 0 means penetration of the wall.
    abstand < 0 means the ball is away from the wall.
    """
    richtung = Dmc[i].pos_from(O)
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).magnitude()
    abstand = richtung + rDmc - rW
    return abstand


event_list_walls = []
for i in range(n):
    event_list_walls.append(sm.lambdify((t, qL, pL, ic), distance_wall(),
                                        cse=True))


event_list = event_list_balls + event_list_walls

# %%
# Calculate rhodtmax, rhodtwall after each event.

speed_dict = {i.diff(t): j for i, j in zip(CPx + CPz + q, CPux + CPuz + u)}


def rho_dot_ball_event():
    # speed of approach of all balls along the line connecting them
    # v1 > 0 means the balls are approaching each other
    # v1 < 0 means the balls are moving apart
    rhodt_list = []
    for i, j in pairs:
        v1 = ((Dmc[i].vel(N) - Dmc[j].vel(N)).dot(Dmc[j].pos_from(Dmc[i]).
                                                  normalize()))
        rhodt_list.append(me.msubs(v1, speed_dict, react1_dict))
    return rhodt_list


def rho_dot_wall_event():
    """Calculate the rate of change of the distance from a ball to the wall.
    rho_dot > 0 means the ball is moving towards the wall.
    rho_dot < 0 means the ball is moving away from the wall.
    """
    rho_list = []
    for i in range(len(Dmc)):
        v = Dmc[i].vel(N)
        richtung = Dmc[i].pos_from(O)
        richtung = ((richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).
                    normalize())
        rho_dot = v.dot(richtung)
        rho_list.append(me.msubs(rho_dot, speed_dict, react1_dict))
    return rho_list


rho_dot_ball_event_lam = sm.lambdify(qL + pL, rho_dot_ball_event(),
                                     cse=True)
rho_dot_wall_event_lam = sm.lambdify(qL + pL, rho_dot_wall_event(),
                                     cse=True)

# %%
# Functions to check the results.

constr_quat = me.msubs(constr_quat, speed_dict)
speed_constr = me.msubs(speed_constr, speed_dict, react_dict)

kin_energy = sum([me.msubs(body.kinetic_energy(N), speed_dict, react1_dict)
                  for body in bodies])
pot_energy = sum([body.masscenter.pos_from(O).dot(N.y) * body.mass * g
                  for body in bodies])

# %%
# Spring energy, due to :math:`\text{ball}_i` colliding
# with :math:`\text{ball}_j`.
#
# If separated :math:`\rho < 0`.
#
# Divided by 2 to account for double counting in the pairwise sum
spring_energy = 0

for i, j in pairs:
    rho = sm.Max(0, 2 * rDmc - Dmc[i].pos_from(Dmc[j]).magnitude())
    spring_energy += k0 * 2 / 5 * rho**(5/2) / 2

# %%
# Due to a ball colliding with the wall.
for i in range(n):
    richtung = Dmc[i].pos_from(O)
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).magnitude()
    rho = sm.Max(0, rDmc + richtung - rW)
    spring_energy += k0W * 2 / 5 * rho**(5/2)

# %%
# Compilation.
constr_quat1 = list(constr_quat)
speed_constr1 = list(speed_constr)
constr_quat_lam = sm.lambdify(qL + pL, constr_quat1, cse=True)
speed_constr_lam = sm.lambdify(qL + pL, speed_constr1, cse=True)

kin_energy_lam = sm.lambdify(qL + pL, kin_energy, cse=True)
pot_energy_lam = sm.lambdify(qL + pL, pot_energy, cse=True)
spring_energy_lam = sm.lambdify(qL + pL, spring_energy, cse=True)


# %%
# Convert EULER angles given in X/Y/Z sequence to the respective quaternion.
# Same for the speeds. Note: :math:`\theta_{ux} = \dfrac{d}{dt} \theta_x`
# Only for the initial conditions.

theta_x, theta_y, theta_z = me.dynamicsymbols('theta_x theta_y theta_z')
theta_ux, theta_uy, theta_uz = me.dynamicsymbols('theta_ux theta_uy theta_uz')


def euler_xyz_to_quaternion(
    theta_x, theta_y, theta_z, theta_ux, theta_uy, theta_uz):
    """
    Unit quaternion for body-fixed Euler angles X-Y'-Z'' in rad:
    rotate about body X, then about the new body Y',
    then about the new body Z''.

    Returns the components (w, x, y, z), scalar part first. Same for the
    time derivatives (wdt, xdt, ydt, zdt).
    """
    cx, sx = sm.cos(theta_x / 2), sm.sin(theta_x / 2)
    cy, sy = sm.cos(theta_y / 2), sm.sin(theta_y / 2)
    cz, sz = sm.cos(theta_z / 2), sm.sin(theta_z / 2)

    w = cx * cy * cz - sx * sy * sz
    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz

    repl_dict = {theta_x.diff(t): theta_ux, theta_y.diff(t): theta_uy,
                 theta_z.diff(t): theta_uz}

    wdt = w.diff(t).subs(repl_dict)
    xdt = x.diff(t).subs(repl_dict)
    ydt = y.diff(t).subs(repl_dict)
    zdt = z.diff(t).subs(repl_dict)
    return w, x, y, z, wdt, xdt, ydt, zdt


euler_lam = sm.lambdify(
    (theta_x, theta_y, theta_z, theta_ux, theta_uy, theta_uz),
    euler_xyz_to_quaternion(
        theta_x, theta_y, theta_z, theta_ux, theta_uy, theta_uz), cse=True)

# %%
# Set initial parameters.

mDmc1 = 1.0
mPcle1 = 1.0
rDmc1 = 1.0
rW1 = 3.5
ctau1 = 0.9
g1 = 9.81
mu1 = 0.1
muW1 = 0.1
amplitude1 = 0.05
frequenz1 = 1.0

# %%
# Calculate :math:`k_0`, :math:`k_{0W}`.
nu = 0.28    # Poisson's ratio for steel.
EY = 2.e5
RW11 = -rW1   # the concave wall is modeled as a disc with negative radius
sigma = (1 - nu**2) / EY
k01 = 4. / (3.0 * (sigma + sigma)) * np.sqrt(rDmc1/2.)
k0W1 = 4. / (3.0 * (sigma + sigma)) * np.sqrt((rDmc1*RW11)/(rDmc1 + RW11))

# %%
# Fill rhodtmax and rhodtwall. Values of no consequence, will be set during
# integration.

rhodtmax1 = [1.0 for _ in range(len(pairs))]
rhodtwall1 = [1.0 for _ in range(n)]

pL_vals = [mDmc1, mPcle1, rDmc1, rW1, ctau1, g1, mu1, muW1, k01, k0W1,
           amplitude1, frequenz1] + rhodtmax1 + rhodtwall1

print(f'k0 = {k01:.1f}')
print(f'k0W = {k0W1:.1f}')

# %%
# Ensure that the surface is smooth enough for the size of the balls.
#
# Just the radii of the curvature in X, Z direction is checked.
# Hopefully good enough.

xort, zort = sm.symbols('xort zort')
r_max_x_ort = r_max_x.subs({x: xort, z: zort})
r_max_z_ort = r_max_z.subs({x: xort, z: zort})
rmax_x_lam = sm.lambdify([xort, zort, amplitude, frequenz], r_max_x_ort,
                         cse=True)
rmax_z_lam = sm.lambdify([xort, zort, amplitude, frequenz], r_max_z_ort,
                         cse=True)


def minimum_auf_gebiet(fun, a, b, c, d, amp, freq):
    """
    Minimum of fun(xort, zort, amp, freq) for a <= xort <= b, c <= zort <= d.
    Only positive radii are interesting = concave parts of the
    street. Returns (minimum, [xort, zort]).
    """

    # First find some approximate minimum on a coarse grid, to avoid
    # local minima far away.
    xg = np.linspace(a, b, 500)
    zg = np.linspace(c, d, 500)
    XG, ZG = np.meshgrid(xg, zg, indexing='ij')
    werte = fun(XG, ZG, amp, freq)

    # Only positive radii are important.
    werte = np.where(werte > 0., werte, np.inf)
    if np.all(np.isinf(werte)):
        return np.inf, None           # no concave region at all

    # best grid point as starting value. np.argmin 'flattens'
    # the array and only returns a single location. np.unravel
    # avoids this.
    i, j = np.unravel_index(np.argmin(werte), werte.shape)
    # initial guess.
    start = np.array([XG[i, j], ZG[i, j]])

    # refine locally, staying inside the rectangle
    res = minimize(lambda v: float(fun(v[0], v[1], amp, freq)), start,
                   bounds=[(a, b), (c, d)], method='L-BFGS-B')
    if res.success and res.fun <= werte[i, j] and res.fun > 0:
        return res.fun, res.x
    return werte[i, j], start


a = -rW1
b = rW1
c = -rW1
d = rW1
r_x_min, ort_x = minimum_auf_gebiet(rmax_x_lam, a, b, c, d,
                                    amplitude1, frequenz1)
r_z_min, ort_z = minimum_auf_gebiet(rmax_z_lam, a, b, c, d,
                                    amplitude1, frequenz1)
print(f'min r_x = {r_x_min:.4f} at {ort_x}')
print(f'min r_z = {r_z_min:.4f} at {ort_z}')
if rDmc1 < min(r_x_min, r_z_min):
    print('ball fits everywhere:', rDmc1 < min(r_x_min, r_z_min))
else:
    raise ValueError('surface not smooth enough. Make amplitude / '
                     'frequenz smaller.')

# %%
# Randomly place the balls within the wall, that is find valid initial
# locations of the contact points.


def ball_to_ball(CPx, CPz, pL):

    abstand = []
    for i, j in pairs:
        if i < j:
            abstand.append(Dmc[i].pos_from(Dmc[j]).magnitude() - 2 * rDmc)
    return abstand


def ball_to_wall(CPx, CPz, pL):
    abstand_list = []
    for i in range(n):
        richtung = Dmc[i].pos_from(O)
        richtung = ((richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).
                    magnitude())
        abstand = rW - rDmc - richtung
        abstand_list.append(abstand)
    return abstand_list


ball_to_ball_lam = sm.lambdify([CPx, CPz, pL], ball_to_ball(CPx, CPz, pL))
ball_to_wall_lam = sm.lambdify([CPx, CPz, pL], ball_to_wall(CPx, CPz, pL))


zaehler = 0
eps = 0.1
found = False
while zaehler < 1000:

    zaehler += 1
    try:
        rng = np.random.default_rng()
        values_x = rng.uniform(-rW1 + rDmc1, rW1 - rDmc1, size=n)
        zmax = np.sqrt((rW1 - rDmc1)**2 - values_x**2)
        values_z = rng.uniform(-zmax, zmax)

        abstand = ball_to_ball_lam(values_x, values_z, pL_vals)
        abstand1 = ball_to_wall_lam(values_x, values_z, pL_vals)

        abstand_np = np.array(abstand + abstand1)

        if np.all(abstand_np > eps):
            raise Rausspringen

    except Rausspringen:
        found = True
        break

if found:
    print(f"Found a valid configuration with {zaehler} attempts")
    CPx1 = values_x
    CPz1 = values_z
else:
    print("No valid configuration found, increase rW1")

print(f"CPx1: {CPx1}")
print(f"CPz1: {CPz1}")
print(abstand_np)

# %%
# Set initial rotations and rotational speeds.

quaternion_list = []
quaternion_rate_list = []
for i in range(n):
    q_init = np.zeros(3)  # all initial Euler angles set to zero.
    rng = np.random.default_rng()
    u_init = rng.uniform(-8.0, 8.0, size=3)  # random initial angular velocity
    quaternions = euler_lam(*q_init, *u_init)
    quaternion_list.append(quaternions[0:4])
    quaternion_rate_list.append(quaternions[4:])

quat_rate = np.array(quaternion_rate_list).flatten()
quat_init = np.array(quaternion_list).flatten()
print(quat_rate)

# %%
# Get consistent initial conditions for the dependent CPux, CPuz.

CP_speeds_lam = sm.lambdify(CPx + CPz + q + u + pL, CP_speeds, cse=True)
CP_speeds_consistent = CP_speeds_lam(*CPx1, *CPz1, *quat_init, *quat_rate,
                                     *pL_vals)

CP_speeds_consistent = CP_speeds_consistent.flatten()
CP_speeds_consistent

# %%
# Assemble the initial vector :math:`y_0`.

q_ind1 = list(CPx1) + list(CPz1) + list(quat_init)
u_ind1 = [x for i, x in enumerate(quat_rate) if i % 4 != 0]
u_dep1 = (list(CP_speeds_consistent) +
          [x for i, x in enumerate(quat_rate) if i % 4 == 0])

y0 = q_ind1 + u_ind1 + u_dep1
y00 = np.array(y0)

print("Initial values:")
for i in range(len(y0)):
    print(f"{qL[i]} = {y0[i]:.3f}")

print("error in quaternion configuration constraint norm: "
      f"{np.linalg.norm(constr_quat_lam(*y0, *pL_vals)):.3e}")
print(f"error in velocity constraint norm: "
      f"{np.linalg.norm(speed_constr_lam(*y0, *pL_vals)):.3e}")

# %%
# Collisions :math:`ball_i / ball_j` and :math:`ball_j / ball_i` are the same.
# There is a danger than solve_ivp gets 'confused' as it evaluates the events
# sequentially. So, only one collision is considered.


def rho_dot_ball_int():
    # speed of approach of all balls along the line connecting them
    # v1 > 0 means the balls are approaching each other
    # v1 < 0 means the balls are moving apart
    rhodt_list = []
    for i, j in pairs:
        if i < j:
            v1 = ((Dmc[i].vel(N) - Dmc[j].vel(N)).dot(Dmc[j].pos_from(Dmc[i]).
                                                      normalize()))
            rhodt_list.append(me.msubs(v1, speed_dict, react1_dict))
    return rhodt_list


def rho_dot_wall_int():
    """Calculate the rate of change of the distance from a ball to the wall.
    rho_dot > 0 means the ball is moving towards the wall.
    rho_dot < 0 means the ball is moving away from the wall.
    """
    rho_list = []
    for i in range(len(Dmc)):
        v = Dmc[i].vel(N)
        richtung = Dmc[i].pos_from(O)
        richtung = ((richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).
                    normalize())
        rho_dot = v.dot(richtung)
        rho_list.append(me.msubs(rho_dot, speed_dict, react1_dict))
    return rho_list


rho_dot_ball_int_lam = sm.lambdify(qL + pL, rho_dot_ball_int(), cse=True)
rho_dot_wall_int_lam = sm.lambdify(qL + pL, rho_dot_wall_int(), cse=True)

# %%
# Numerical Integration
# ---------------------

# %%
intervall = 10.0
max_step = 1.e-3
schritte = 5000

starttime = 0.0
times = np.linspace(0, intervall, schritte)
n_p = len(pL_vals)

# %%
# The right hand side of the differential equation.


def gradient(t, y, args, ic):
    sol = np.linalg.solve(MM_lam(*y, *args), force_lam(*y, *args))
    return np.array(sol).squeeze()


# %%
# Numerical integration.
#
# event direction = **1** means that solve_ivp triggers when a collision
# starts.
# As the balls penetrate numerical errors cause solve_ivp to get stuck.
# So, as soon as a collision has happended event direction is set to **-1**, so
# it will trigger when the objects are separated again.
#
# This function sets the directions of the events based on whether a collision
# has just started or not, see the notes at the top.


def set_directions():
    for k, ev in enumerate(event_list):
        # stop the integration when the event occurs
        ev.terminal = True
        # if $k \in in_contact$, a collision has just started, so direction
        # is set to -1, see above.
        ev.direction = -1 if k in in_contact else 1


# %%
# Store various results from each run.
sol_y_list = []
sol_t_list = []
pL_vals_list = []
event_log_list = []

# %%
# run = 1 is without friction, to see how well the total energy is kept
# constant.

for run in (0, 1):
    y0 = y00.copy()
    if run == 1:
        # no friction
        pL_vals[4] = 1.0
        pL_vals[6] = 0.0
        pL_vals[7] = 0.0

    t_list, y_list, event_log, pL_inner_list = [], [], [], []
    in_contact = set()

    starttime = 0.0
    while True:
        # Switch, for each event k, the direction after a collision just
        # started.
        set_directions()
        sol = solve_ivp(gradient, (starttime, intervall), y0,
                        events=event_list, args=(pL_vals, in_contact),
                        atol=1e-6, rtol=1e-6, max_step=1e-3, method='Radau')

        t_list.append(sol.t)
        y_list.append(sol.y)
        # One copy of the parameters for each entry of sol.t. This must be
        # done before pL_vals is updated below, so the values stored are the
        # ones solve_ivp used during this segment.
        pL_inner_list.extend([pL_vals.copy()] * len(sol.t))

        if sol.status != 1:
            if sol.status == -1:
                print("Solver failed:", sol.message)
            break

        # fired contains the indices of events that have occurred in this step.
        fired = [k for k, te in enumerate(sol.t_events) if te.size > 0]
        # exact time when the event occurred. Start time for the next
        # integration loop.
        starttime = sol.t_events[fired[0]][0]
        # state vector at the exact time of the event
        y0 = sol.y_events[fired[0]][0].copy()
        # compute impact speeds at the event time, needed for the
        # Hunt-Crossley model
        rhodtmaxhere = rho_dot_ball_int_lam(*y0, *pL_vals)
        rhodtwallhere = rho_dot_wall_int_lam(*y0, *pL_vals)

        for k in fired:
            if k in in_contact:
                # As k is in in_contact, the event corresponds to an exit.
                # Remove k from in_contact so solve_ivp will look for an
                # entry event next.
                in_contact.remove(k)
                event_log.append((starttime, k, -1, *rhodtmaxhere,
                                  *rhodtwallhere))
            else:
                # As k is not in in_contact, the event corresponds to an entry.
                # Add k to in_contact so solve_ ivp will look for an exit event
                # next.
                in_contact.add(k)
                event_log.append((starttime, k, 1, *rhodtmaxhere,
                                  *rhodtwallhere))

        # update the impact speed only for contacts which just started
        v_ball = rho_dot_ball_event_lam(*y0, *pL_vals)
        v_wall = rho_dot_wall_event_lam(*y0, *pL_vals)
        for k in fired:
            if k in in_contact:
                if k < n_pairs // 2:
                    # Two balls have collided.
                    i, j = [p for p in pairs if p[0] < p[1]][k]
                    for m in (pairs.index((i, j)), pairs.index((j, i))):
                        pL_vals[12 + m] = v_ball[m]
                else:
                    # A ball has collided with the wall.
                    m = k - n_pairs // 2
                    pL_vals[12 + n_pairs + m] = v_wall[m]

    t_all = np.concatenate(t_list)
    y_all = np.hstack(y_list)

    sol_y_list.append(y_all)
    sol_t_list.append(t_all)
    pL_vals_list.append(pL_inner_list)
    assert len(pL_inner_list) == len(t_all)
    event_log_list.append(event_log)

# %%
# How well are the constraints kept?
#
# run = 0 is with friction, run = 1 is without friction
run = 0
t_all = sol_t_list[run]
times = t_all
y_all = sol_y_list[run]
resultat = y_all.T

pL_run = np.array(pL_vals_list[run]).T

namen = ([f'CPux_{i}' for i in range(n)] + [f'CPuz_{i}' for i in range(n)] +
         [f'u_{i}' for i in range(n)])
config_constr = constr_quat_lam(*[resultat[:, j]
                                  for j in range(resultat.shape[1])], *pL_run)
vel_constr = speed_constr_lam(*[resultat[:, j]
                                for j in range(resultat.shape[1])], *pL_run)
config_constr = np.array(config_constr)
vel_constr = np.array(vel_constr)

fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                       constrained_layout=True)
for i in range(n):
    ax[0].plot(times, config_constr[i], label=f'quaternion constraint {i}')
ax[0].set_title(f'Configuration Constraints, {n} balls, \n'
                rf'c$_\tau$ = {pL_run[4][0]}, $\mu$ = {pL_run[6][0]}, '
                rf'$\mu_W$ = {pL_run[7][0]}')
for i in range(3*n):
    ax[1].plot(times, vel_constr[i], label=namen[i])
ax[1].set_title(f'Velocity Constraints {n} balls, \n'
                rf'c$_\tau$ = {pL_run[4][0]}, $\mu$ = {pL_run[6][0]}, '
                rf'$\mu_W$ = {pL_run[7][0]}')
plt.xlabel('Time Step')
ax[0].legend()
_ = ax[1].legend()

# %%
# Plot the energies.
#
# As expected, the total energy drops if friction is present, that is
#
# :math:`\mu > 0`, or :math:`\mu_W > 0`, or :math:`c_\tau < 1`
#
# Absent any friction the total energy should be constant.

fig, ax = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True,
                       sharex=True)
for i in (0, 1):
    times = sol_t_list[i]
    spalten = sol_y_list[i]
    pL_run = np.array(pL_vals_list[i]).T

    kin_np = kin_energy_lam(*spalten, *pL_run)
    pot_np = pot_energy_lam(*spalten, *pL_run)
    spring_np = spring_energy_lam(*spalten, *pL_run)
    total_np = kin_np + pot_np + spring_np

    ax[i].plot(times, total_np, label='Total Energy')
    ax[i].plot(times, kin_np, label='Kinetic Energy')
    ax[i].plot(times, pot_np, label='Potential Energy')
    ax[i].plot(times, spring_np, label='Spring Energy')
    ax[i].set_title(f'Energy of the system \n'
                    rf'c$_\tau$ = {pL_run[4][0]}, $\mu$ = {pL_run[6][0]}, '
                    rf'$\mu_W$ = {pL_run[7][0]}')
    ax[i].set_xlabel('Time [s]')
    ax[i].set_ylabel('Energy [J]')
    ax[i].legend()
    if (pL_run[4][0] == 1.0 and pL_run[6][0] == 0.0 and
            pL_run[7][0] == 0.0):
        delta = (np.max(total_np - np.min(total_np)) / np.max(total_np)) * 100
        print(f"Max deviation of total energy from constant: {delta:.3e} %")


# %%
# Calculate and plot the reaction forces on CP[0].
# Compare to the spring energy of :math:`ball_0`
#
# Calculate the spring energy of :math:`ball_0`
run = 1
resultat = sol_y_list[run]
pL_run = pL_vals_list[run]    # pL_run[i] belongs to times[i]
times = sol_t_list[run]

spring_energy0 = 0

for i, j in pairs:
    if i == 0:
        rho = sm.Max(0, 2 * rDmc - Dmc[i].pos_from(Dmc[j]).magnitude())
        spring_energy0 += k0 * 2 / 5 * rho**(5/2) / 2

# Due to a ball colliding with the wall.
richtung = Dmc[0].pos_from(O)
richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).magnitude()
rho = sm.Max(0, rDmc + richtung - rW)
spring_energy0 += k0W * 2 / 5 * rho**(5/2)

spring_energy0_lam = sm.lambdify(qL + pL, spring_energy0, cse=True)


# %%
# Calculate the reaction forces on the contact point of :math:`ball_0`.

resultat = resultat.T
RHS_np = np.empty_like(resultat)

for i in range(resultat.shape[0]):
    RHS_np[i] = np.linalg.solve(
        MM_lam(*resultat[i, :], *pL_run[i]),
        force_lam(*resultat[i, :], *pL_run[i]).squeeze())

# The accelerations in RHS_np are sorted like u_ind + u_dep, but react_lam
# expects them sorted like CPux + CPuz + u.
speeds = u_ind + u_dep
acc_idx = [6*n + speeds.index(v) for v in CPux + CPuz + u]

fx_np = np.empty(resultat.shape[0])
fy_np = np.empty(resultat.shape[0])
fz_np = np.empty(resultat.shape[0])
spring_np = np.empty(resultat.shape[0])

for i in range(resultat.shape[0]):
    rhs_subs = RHS_np[i, acc_idx]
    loesung = react_lam(*resultat[i, :], *rhs_subs, *pL_run[i])
    fx_np[i] = loesung[0].squeeze()
    fy_np[i] = loesung[1].squeeze()
    fz_np[i] = loesung[2].squeeze()
    spring_np[i] = spring_energy0_lam(*resultat[i, :], *pL_run[i]).squeeze()


# %%
# Where would the ball lift off the street? The constraints force the balls
# to stay in contact with the street, so the street sometimes has to 'hold'
# the balls. Not very realistic physically.

h = gesamt(x, z, amplitude, frequenz)
slope_lam = sm.lambdify((x, z, amplitude, frequenz),
                        [h.diff(x), h.diff(z)], cse=True)

# contact point of ball 0: CPx[0] is column 0, CPz[0] is column n
hx, hz = slope_lam(resultat[:, 0], resultat[:, n], amplitude1, frequenz1)
norm = np.sqrt(1. + hx**2 + hz**2)

# normal and tangential part of the reaction force
# Fn = dot product of the force vector with the surface normal
# Ft = magnitude of the tangential component of the force
Fn = (-hx * fx_np + fy_np - hz * fz_np) / norm
Ft = np.sqrt(fx_np**2 + fy_np**2 + fz_np**2 - Fn**2)

fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True, layout='constrained')
ax[0].plot(times, fx_np, label='fx')
ax[0].plot(times, fy_np, label='fy')
ax[0].plot(times, fz_np, label='fz')
ax[0].legend()
ax[0].set_title(rf'Forces on contact point of ball$_0$ '
                f'\n '
                rf'c$_\tau$ = {pL_run[0][4]}, $\mu$ = {pL_run[0][6]}, '
                rf'$\mu_W$ = {pL_run[0][7]}')
ax[0].set_ylabel('Forces [N]')
ax[0].grid(True)
ax[1].grid(True)

ax[1].plot(times, spring_np)
ax[-1].set_xlabel('Time')
ax[1].set_title('Spring Energy')
ax[1].set_ylabel('Spring Energy [Nm]')
ax[2].plot(times, Fn, label='normal force')
ax[2].plot(times, Ft, label='tangential force')
ax[2].set_title('The red lines indicate where the normal force is negative '
                '\n'
                r'that is ball$_0$ would lift off the street - if it could')
ax[2].legend()

unten, oben = ax[2].get_ylim()
ax[2].fill_between(times, unten, oben, where=Fn < 0, alpha=0.3, color='red',
                   lw=0.5)

if np.any(Fn < 0):
    print(f'first lift-off at t = {times[np.argmax(Fn < 0)]:.3f} s')

# %%
# Plot the *hysteresis curves* of :math:`\text{ball}_i` when it collides with
# the wall and of :math:`\text{ball}_i` when it collides with
# :math:`\text{ball}_j`, :math:`i < j`.
#
# The force is calculated with the same formula, and the same
# :math:`\dot \rho^{(-)}`, which the solver used: the impact speeds are taken
# from :math:`\text{event\_log\_list}`, where :math:`\text{row}[3 + k]` is
# the impact speed of contact :math:`k`.
#
# Only contacts with at least one completed impact are plotted.
# The numbers on the curves give the time of the start of the impact.

pairs_ij = [(i, j) for i, j in pairs if i < j]      # same order as event_list
names = ([f'ball {i} / ball {j}' for i, j in pairs_ij] +
         [f'ball {i} / wall' for i in range(n)])
stiff = [k01] * len(pairs_ij) + [k0W1] * n


def hysteresis_loops(run):
    """Yields contact index, impact time, penetration, force per impact."""
    t_sol, y_sol = sol_t_list[run], sol_y_list[run]
    pl_sol = np.array(pL_vals_list[run]).T
    start = {}
    for row in event_log_list[run]:
        zeit, k, kind = row[:3]
        if kind == 1:
            # An entry has tqken place, store impact time and initial
            # penetration speed.
            start[k] = (zeit, row[3 + k])
        elif k in start.keys():
            t0, v0 = start.pop(k)
            # this is a mask, True if t0 <= t_sol <= zeit.
            # As row[3] switches between 1 and -1, t0 corresponds to the entry
            # time of the contact and zeit corresponds to the exit time.
            sel = (t_sol >= t0) & (t_sol <= zeit)
            y = y_sol[:, sel]
            pl = pl_sol[:, sel]
            rho = np.maximum(event_list[k](0., y, pl, None), 0.)
            rhodt = (list(rho_dot_ball_int_lam(*y, *pl)) +
                     list(rho_dot_wall_int_lam(*y, *pl)))[k]
            force = stiff[k] * rho**1.5 * (
                1. + 1.5 * (1. - pl[4]) * rhodt / abs(v0))
            yield k, t0, rho, force


loops = list(hysteresis_loops(run=0))
contacts = sorted({k for k, *_ in loops})

# %%
# If len(contacts) == 1, axes will still be a 2D array with shape (1, 1) due
# to squeeze=False. So the loop below will not fail if there is only one
# event.
fig, axes = plt.subplots(len(contacts), 1, figsize=(8, 3*len(contacts)),
                         squeeze=False, layout='constrained')
for ax, k in zip(axes[:, 0], contacts):
    for k1, t0, rho, force in loops:
        if k1 == k:
            line, = ax.plot(rho, force)
            m = np.argmax(force)
            ax.text(rho[m], force[m], f' {t0:.2f} s', color=line.get_color())
    ax.set_title(names[k])
    ax.set_xlabel('penetration (m)')
    ax.set_ylabel('force (N)')

# %%
# Animation
# ---------

run = 1
t_all = sol_t_list[run]
y_all = sol_y_list[run]
# The coordinates do not depend on the impact speeds, so any entry will do.
pL_run = pL_vals_list[run][0]

fps = 10
times = t_all
resultat = y_all.T
sol_vals = interp1d(times, resultat, axis=0)

coordinates = Dmc[0].pos_from(O).to_matrix(N)
for point in Dmc[1:] + Pcle:
    coordinates = coordinates.row_join(point.pos_from(O).to_matrix(N))

coords_lam = sm.lambdify(qL + pL, coordinates, cse=True)

# This is to assign colors of 'plasma' to the discs.
Test = mp.colors.Normalize(0, n)
Farbe = mp.cm.ScalarMappable(Test, cmap='plasma')
farben = [Farbe.to_rgba(l1) for l1 in range(n)]    # color of the discs

fig, ax = plt.subplots(figsize=(8, 8))

# Height of the street, seen from above. Lighter colors = higher position.
# Own symbols, so x, z from above are not touched.
xf, zf = sm.symbols('xf zf')
gesamt_lam = sm.lambdify((xf, zf, amplitude, frequenz),
                         gesamt(xf, zf, amplitude, frequenz))

xg = np.linspace(-rW1, rW1, 300)
XG, ZG = np.meshgrid(xg, xg)
hoehe = gesamt_lam(XG, ZG, amplitude1, frequenz1) * np.ones_like(XG)
# only show the street inside the wall
hoehe = np.where(XG**2 + ZG**2 <= rW1**2, hoehe, np.nan)

flaeche = ax.contourf(XG, ZG, hoehe, levels=50, cmap='gray', alpha=0.7,
                      zorder=0)
cbar = fig.colorbar(flaeche, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('height of the street (Y)')
ax.set_aspect('equal')
ax.set_xlabel('X')
ax.set_ylabel('Z')


# Plot the circular wall
theta = np.linspace(0., 2.*np.pi, 200)
aa = rW1 * np.sin(theta)
bb = rW1 * np.cos(theta)
ax.plot(aa, bb, linewidth=2)

LINE1 = []    # the discs
LINE2 = []    # the observers
LINE3 = []    # the traces of the centers

for i in range(n):
    x0_plot = coords_lam(*sol_vals(0.0), *pL_run)[0, i]
    z0_plot = coords_lam(*sol_vals(0.0), *pL_run)[2, i]
    line1 = Circle((x0_plot, z0_plot), rDmc1)
    ax.add_patch(line1)
    line2, = ax.plot([], [], 'o', markersize=5, color='black')
    line3, = ax.plot([], [], '-', markersize=0, linewidth=0.3)

    LINE1.append(line1)
    LINE2.append(line2)
    LINE3.append(line3)

# Needed for the trace
frames = np.concatenate([np.arange(times[0], times[-1], 1/fps), [times[-1]]])
x_values = np.empty((len(frames), n))
z_values = np.empty((len(frames), n))
for i, tt in enumerate(frames):
    coords = coords_lam(*sol_vals(tt), *pL_run)
    for j in range(n):
        x_values[i, j] = coords[0, j]
        z_values[i, j] = coords[2, j]


def update(t):
    ax.set_title(f'System with {n} bodies, running time {t:.2f} sec' + '\n'
                 f' ctau = {pL_run[4]}, mu = {pL_run[6]}, muW = {pL_run[7]}',
                 fontsize=12)

    coords = coords_lam(*sol_vals(t), *pL_run)
    idx = np.searchsorted(frames, t)
    for i in range(n):
        LINE1[i].set_center([coords[0, i], coords[2, i]])
        LINE1[i].set_color(farben[i])
        LINE2[i].set_data([coords[0, i + n]], [coords[2, i + n]])
        LINE3[i].set_data(x_values[: idx, i],
                          z_values[: idx, i])
        LINE3[i].set_color(farben[i])


# Draw the first frame, so even a static view of the figure shows the discs.
update(frames[0])

ani = animation.FuncAnimation(fig, update, frames=frames, interval=1000/fps)

plt.show()
