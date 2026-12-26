# %%
r"""
Rolling Balls on an Uneven Street, Surrounded by a Circular Wall
================================================================

Objectives
----------

- Show how to use ``DifferentialEquations.jl`` with ``diffeqpy`` for numerical
  integration of a simulation like this. (see notes below)
- Show how to use its ``event handling`` capabilities for the simulation on
  hand.
- Show how to use its ``projection feature`` for handling the constraints of
  this simulation.
- Show how to model collisions using Hunt-Crossley's method.

Description
-----------

n homogenious balls of radius :math:`r_{Dmc}` and mass :math:`m_{Dmc}` are
placed on
an uneven street and are surrounded by a circular wall of radius :math:`r_W`
whose center is the origin.
The horizontal plane is the X/Z plane, gravitiy acts along the negative Y
direction.
They roll without slipping and their collisions with each other and with the
wall are modeled using Hunt-Crossley's method, described below.
A particle of mass :math:`m_{Pcle}` is attached to each ball.
The rotations of the balls are described using quaternions.

Notes
-----

- ``DifferentialEquations.jl`` is a Julia package for solving differential
  equations, and ``diffeqpy`` is its Python interface. With many trials I
  managed to get a very good solution for this simulation. I think, it is a
  powerful package but to really take advantage of it one would need to
  know the julia language, which I do not.
- The ``event`` seems similar to the event with ``solve_ivp`` in scipy, except
  when it happens a used definded function is called, allowing the user to
  do whatever is needed, e.g. update the state of the system, store values
  at the event, etc.
- The ``projection feature`` allows handling constraints by projecting the
  state onto the constraint manifold after each integration step. The
  improvements are quite significant, in this simulation anyway.
  (Here, if q is one of the unit quaternions representing the rotation of a
  ball, it will be projected back onto the unit sphere after each
  integration step: :math:`q \rightarrow \frac{q}{\|q\|}`. Adding such a
  projection in the rhs of solve_ivp will usually not work at all)
- The constancy of the total energy, absent any friction is not always
  improved much by the projection feature, it ranges from virtually no
  improvenent to an improvement by a factor of 100. I do not know why.

**States**

- :math:`q_i` : the unit quaternion representing the rotation of
  :math:`i^{th}` ball.
- :math:`u_i` : :math:`u_i = \dfrac{d q_i}{dt}`
- :math:`CPx_i` : the X-coordinate of the contact point of the :math:`i^{th}`
  ball with the street.
- :math:`CPz_i` : the Z-coordinate of the contact point of the :math:`i^{th}`
  ball with the street.
- :math:`CP_{ux_i}` : the X-component of the velocity of the contact point of
  the :math:`i^{th}` ball with the street.
- :math:`CP_{uz_i}` : the Z-component of the velocity of the contact point of
  the :math:`i^{th}` ball with the street.

**Parameters**

- :math:`m_{Pcle}` : the mass of the particle attached to each ball.
- :math:`k_0` : the stiffness constant used in Hunt-Crossley's method for
  ball to ball collisions.
- :math:`k_{0W}` : the stiffness constant used in Hunt-Crossley's method for
  ball to wall collisions.
- :math:`m_{Dmc}` : the mass of each ball.
- :math:`c_\tau` : the coefficient of restitution used in Hunt-Crossley's
  method.

"""

import os
julia_bin = r"C:\Users\Peter\AppData\Local\julias\julia-1.13\bin"
os.environ["PATH"] = julia_bin + os.pathsep + os.environ["PATH"]
os.environ["PYTHON_JULIAPKG_EXE"] = julia_bin + r"\julia.exe"

# %%
# juliacall (used by diffeqpy) must be imported before the other Python
# packages, not sure why.
from diffeqpy import de
from juliacall import Main as jl
from scipy.optimize import minimize
from matplotlib.patches import Circle

# %%
# **Hunt-Crossley's Method**
#
#   Reference is this article:
#   https://www.sciencedirect.com/science/article/pii/S0094114X23000782
#
#   This is with dissipation during the collision, the general force is given
#   in (63) as
#   :math:`f_n = k_0 \cdot \rho + \chi \cdot \dot \rho`, with :math:`k_0` as
#   below, :math:`\rho` the penetration, and :math:`\dot\rho` the speed of the
#   penetration.
#   The more realistic force (64) below uses :math:`\rho^n`; in the article it
#   is stated that the exponent :math:`n = \frac{3}{2}` is a good choice, it
#   is derived in Hertz' approach. (This exponent :math:`n` has nothing to
#   do with the number of discs :math:`n`.) Of course, :math:`\rho, \dot\rho`
#   must be the signed magnitudes of the respective vectors.
#
#   A more realistic force is given in (64) as:
#   :math:`f_n = k_0 \cdot \rho^n + \chi \cdot \rho^n\cdot \dot \rho`,
#   as this avoids discontinuity at the moment of impact.
#
#   **Hunt and Crossley** give this value for :math:`\chi`, see table 1:
#
#   :math:`\chi = \dfrac{3}{2} \cdot(1 - c_\tau) \cdot \dfrac{k_0}
#   {\dot \rho^{(-)}}`,
#   where :math:`c_\tau = -\dfrac{v_1^{(+)} - v_2^{(+)}}{v_1^{(-)} -
#   v_2^{(-)}}`,
#   where :math:`v_i^{(-)}, v_i^{(+)} ` are the speeds of :math:`body_i`,
#   before
#   and after the collision, see (45) (the minus sign makes :math:`c_\tau`
#   positive, as the relative speed
#   changes sign during the collision), :math:`\dot\rho^{(-)}` is the speed
#   right
#   at the time the impact starts. :math:`c_\tau` is an experimental factor,
#   apparently around 0.8 for steel.
#
#   Using (64), this results in their expression for the force:
#
#   :math:`f_n = k_0 \cdot \rho^n \left[1 + \dfrac{3}{2} \cdot(1 - c_\tau)
#   \cdot \dfrac{\dot\rho}{\dot\rho^{(-)}}\right]`
#
#   with :math:`k_0 = \frac{4}{3\cdot(\sigma_1 + \sigma_2)} \cdot
#   \sqrt{\frac{R_1 \cdot R_2}{R_1 + R_2}}`, where :math:`\sigma_i =
#   \frac{1 - \nu_i^2}{E_i}`,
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
#   I assume, the dissipated energy cannot be given in closed form, at least
#   the article does not give one.
#
#
# - :math:`c_\tau = 1.0` gives **Hertz's** solution to the impact problem, also
#   described in the article.
# - From the balls' point of view, the wall is concave. I model this by taking
#   :math:`R_2 = -R_W`.
#

# %%
import sympy.physics.mechanics as me
import sympy as sm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mp
from itertools import permutations
from scipy.interpolate import interp1d
from matplotlib import animation
# %%
# Used to exit the loop where the balls are placed.


class Rausspringen(Exception):
    pass


# %%
# Some control settings.
n = 4    # Number of balls
rumpel = 2   # the higher the number the more 'uneven the street'.
term_info = True  # if True, some term info is displayed.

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
# Set up Kane's Equations
# -----------------------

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
# Some constants
mDmc, mPcle, rDmc, rW, g = sm.symbols('mDmc mPcle rDmc rW g')
ctau, k0, k0W = sm.symbols('ctau k0  k0W')
mu, muW = sm.symbols('mu muW')

# %%
# Speeds right before impacts ball with wall.
rhodtwall = [sm.symbols(f'rhodtwall{i}') for i in range(n)]

# %%
# Speeds right before impact of ball_i with ball_j.
pairs = list(permutations(range(n), 2))
n_pairs = len(pairs)
rhodtmax = [sm.symbols(f'rhodtmax{i}{j}') for i, j in pairs]

# %%
# Auxiliary speeds and reaction forces for CP[0].
auxx, auxy, auxz, fx, fy, fz = me.dynamicsymbols('auxx auxy auxz fx fy fz')

# %%
# Location and speeds of contact points. CP[0] is handled outside the loop
# below as the virtual speed auxy is added to its real speed.
CP[0].set_pos(O, CPx[0] * N.x +
              gesamt(CPx[0], CPz[0], amplitude, frequenz) * N.y +
              CPz[0] * N.z)
CP[0].set_vel(N, CPux[0] * N.x +
              gesamt(CPx[0], CPz[0], amplitude, frequenz).diff(t) * N.y +
              auxy * N.y +
              CPuz[0] * N.z)

for i in range(1, n):
    CP[i].set_pos(O, CPx[i] * N.x +
                  gesamt(CPx[i], CPz[i], amplitude, frequenz) * N.y +
                  CPz[i] * N.z)
    CP[i].set_vel(N, CPux[i] * N.x +
                  gesamt(CPx[i], CPz[i], amplitude, frequenz).diff(t) * N.y +
                  CPuz[i] * N.z)


# %%
# Check that the quaternions are correctly assigned to each ball's
# reference frame.
for i in range(n):
    print(f'Orienting ball {i} with quaternion {q[i*4 : (i+1)*4]}')
    A[i].orient_quaternion(N, (q[i*4: (i+1)*4]))


# %%
# If the contact point of :math:`ball_i` is at :math:`P(x_0 / z_0)`,
# its center :math:`Dmc_i`
# is at distance :math:`r_{Dmc}` from it, in direction of the normal of the
# street at this point.

def normal(x, z, amplitude, frequenz):
    # returns the upward normal vector of the surface at (x, z)
    nx = gesamt(x, z, amplitude, frequenz).diff(x)
    nz = gesamt(x, z, amplitude, frequenz).diff(z)
    # surface y = f(x, z): upward normal is (-f_x, 1, -f_z)
    return (-nx * N.x + N.y - nz * N.z).normalize()


for i in range(n):
    Dmc[i].set_pos(CP[i], rDmc * normal(CPx[i], CPz[i], amplitude, frequenz))
    Pcle[i].set_pos(Dmc[i], rDmc * A[i].z)


# %%
# Use the no slip condition, to get the constraints for
# :math:`CP_{ux}, CP_{uz}`.
#
# The idea is this: :math:`v_{Dmc} = \dfrac{d}{dt} \overrightarrow{O Dmc}`
#
# As there is no slippage, :math:`v_{Dmc} = {}^{N} \omega^{A}
# \times \overrightarrow{CP Dmc}`, where
#
# - A body fixed frame of Dmc
# - :math:`\omega` its angular velocity
# - :math:`CP` the contact point with the surface
#
# Setting them equal gives the velocity constraints needed.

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

# %%
# Needed below to get consistent initial velocities for the contact points.
AA, bb = sm.linear_eq_to_matrix(constr_no_slip, CPux + CPuz)
CP_speeds = AA.LUsolve(bb)

# %%
# Quaternion constraints: Rotations are unit quaternions.
constr_quat = []
for i in range(n):
    constr_quat.append(q[i*4]**2 + q[i*4+1]**2 + q[i*4+2]**2 + q[i*4+3]**2 - 1)

constr_quat = sm.Matrix(constr_quat)
constr_quat_dt = constr_quat.diff(t)

print("Quaternion velocity constraints:")
constr_quat_dt

# %%
# Colliding forces between :math:`ball_i` and :math:`ball_j` as per Hunt
# Crossley explained above.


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
# Function to calculate the Hunt-Crossley contact force between two balls.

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
    # rho > 0 when penetration takes place. Full overlap, as in Hertz's
    # law F = k0 * rho**(3/2) with k0 = 4/3 E* sqrt(R*), R* = rDmc/2.
    rho = abstand(P1, P2)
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
# Function to calculate the Hunt-Crossley contact force between a ball and
# the wall.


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
                                 (rhodt/sm.Abs(rhodtwall))) * heavi *
             (-richtung))

    return kraft


# %%
# **Friction when a ball hits another ball**
#
# Here for simplicity speed dependent friction is considered.
# The friction force at the contact point is replaced by a free moment
# :math:`\tau` and
# a force :math:`F` acting on the mass center of the disc.
#
# This website:
# https://math.stackexchange.com/questions/2195047/solve-the-vector-cross-product-equation
#
# gives: :math:`b = a \times x \rightarrow x = \dfrac{b \times a}{|a|^2}`
#
# This way, one can easily get the force acting on P1
#
# The torque is :math:`\tau = a \times F` with
# :math:`a = \frac{1}{2} \cdot \overline{P_1 P_2}`, so
# :math:`F = \dfrac{\tau \times a}{|a|^2}`


def friction_disc(A1, A2, P1, P2, ctau, rhodtmax, k0, mu):
    '''
When two discs collide, their surface speed in general will be different.
By assumption there is a force caused by speed dependent friction.
Here I calculate the force acting on the
contact point CP1 of P1 in direction of the tangent on disc1, whose center
is P1, proportional to

* v(CP2) - v(CP1)
* the magnitude of the collision force which P2 exerts on P1
* the coefficient of friction mu

The force on CP is equivalent to a force on Dmc and a torque on A.
Returns [force on P1, torque on A1].
This avoids the need to carry around the contact point as a separate point.
Only the component of the friction force perpendicular to the line P1/P2
is used.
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
    # The projection on the X/Z plane gives the direction toward the wall.
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).normalize()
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
# :math:`ball_i` hitting :math:`ball_j`
for zaehler, (i, j) in enumerate(pairs):
    FL.append((Dmc[i], HC_disc(Dmc[j], Dmc[i], ctau, rhodtmax[zaehler], k0)))

# %%
# :math:`ball_i` hitting the wall
for i in range(n):
    FL.append((Dmc[i], HC_wall(Dmc[i], ctau, rhodtwall[i], k0W)))

# %%
# Friction due to :math:`ball_i` hitting :math:`ball_j`
for zaehler, (i, j) in enumerate(pairs):
    kraft, torque = friction_disc(A[i], A[j], Dmc[i], Dmc[j], ctau,
                                  rhodtmax[zaehler], k0, mu)
    FL.append((Dmc[i], kraft))
    FL.append((A[i], torque))

# %%
# Friction due to :math:`ball_i` hitting the wall
for i in range(n):
    kraft, torque = friction_wall(A[i], Dmc[i], ctau,
                                  rhodtwall[i], k0W, muW)
    FL.append((Dmc[i], kraft))
    FL.append((A[i], torque))

# %%
# Add reaction forces on :math:`CP[0]`
FL.append((CP[0], fx * N.x + fy * N.y + fz * N.z))


# %%
# Velocity constraints.
# Add the virtual speeds to the constraints, see
# https://github.com/sympy/sympy/discussions/30464

constr_no_slip[0] = constr_no_slip[0] + auxx
constr_no_slip[n] = constr_no_slip[n] + auxz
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

MM = kane.mass_matrix_full

# %%
# Substitute auxiliary variables, their derivatives, and the forces with
# zero in the forcing vector.
aux_dict = ({i: 0 for i in aux} | {i.diff(t): 0 for i in aux} |
            {i: 0 for i in [fx, fy, fz]})
force = me.msubs(kane.forcing_full, aux_dict)

# %%
# Noncontributing (reaction) forces on CP[0]
# For some reason the auxiliary speed auxy appears.
reaction_forces = me.msubs(kane.auxiliary_eqs, {i: 0 for i in aux})

# %%
# Print operation counts of the mass matrix, force vector, and reaction forces
if term_info:
    print(f"mass matrix contains {sm.count_ops(MM):,} operations")
    print(f"force vector contains {sm.count_ops(force):,} operations")
    print(f"the reaction forces contain {sm.count_ops(reaction_forces):,} "
          "operations")


# %%
# Remove the auxiliary speeds from the speed constraints: they are used in the
# projection below.

speed_constr = me.msubs(speed_constr, aux_dict)

# %%
# The reaction forces are *linear* in reaction_forces.
#
# The reaction forces depend on the accelerations, so these accelerations are
# replaced by place holders RHS, to be replaced by accelerations when the
# problem is solved.
#

RHS = [sm.symbols(f"RHS{i}") for i in range(len(u_ind + u_dep))]
rhs_dict = {i.diff(t): j for i, j in zip(u_ind + u_dep, RHS)}

AA_react, bb_react = sm.linear_eq_to_matrix(reaction_forces, [fx, fy, fz])
react = me.msubs(AA_react.LUsolve(bb_react), rhs_dict)


# %%
# Compilation.

qL = q_ind + u_ind + u_dep
pL = ([mDmc, mPcle, rDmc, rW, ctau, g, mu, muW, k0, k0W, amplitude, frequenz] +
      rhodtmax + rhodtwall)

MM_lam = sm.lambdify(qL + pL, MM, cse=True)
force_lam = sm.lambdify(qL + pL, force, cse=True)
react_lam = sm.lambdify(qL + RHS + pL, react, cse=True)


# %%
# Functions to check the results.

speed_dict = {i.diff(t): j for i, j in zip(CPx + CPz + q, CPux + CPuz + u)}
constr_quat = me.msubs(constr_quat, speed_dict)
speed_constr = me.msubs(speed_constr, speed_dict)

kin_energy = sum([me.msubs(body.kinetic_energy(N), speed_dict, aux_dict)
                  for body in bodies])
pot_energy = sum([body.masscenter.pos_from(O).dot(N.y) * body.mass * g
                  for body in bodies])

# %%
# Spring energy, due to :math:`ball_i` colliding with :math:`ball_j`.
# If separated rho < 0.
# Divided by 2 to account for double counting in the pairwise sum.
spring_energy = 0

for i, j in pairs:
    rho = sm.Max(0, 2 * rDmc - Dmc[i].pos_from(Dmc[j]).magnitude())
    spring_energy += k0 * 2 / 5 * rho**(5/2) / 2

# %%
# Due to a :math:`ball` colliding with the wall.
for i in range(n):
    richtung = Dmc[i].pos_from(O)
    richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).magnitude()
    rho = sm.Max(0, rDmc + richtung - rW)
    spring_energy += k0W * 2 / 5 * rho**(5/2)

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
# Only used for the initial conditions.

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
rW1 = 5.0
ctau1 = 0.9
g1 = 9.81
mu1 = 0.1
muW1 = 0.1
amplitude1 = 0.05
frequenz1 = 1.0

# %%
# Calculate k0, k0W.
nu = 0.28    # Poisson's ratio for steel.
EY = 2.e5  # For steel 2.e11 This will lead to difficulties in
# numerical calculations, probably too stiff.
RW11 = -rW1   # the concave wall is modeled as a disc with negative radius
sigma = (1 - nu**2) / EY
k01 = 4. / (3.0 * (sigma + sigma)) * np.sqrt(rDmc1/2.)
k0W1 = 4. / (3.0 * (sigma + sigma)) * np.sqrt((rDmc1*RW11)/(rDmc1 + RW11))

# %%
# Fill rhodtmax and rhodtwall. Values of no consequence, will be set during
# integration.

rhodtmax1 = [1.0 for _ in range(len(pairs))]
rhodtwall1 = [1.0 for _ in range(n)]

# %%
# Fill in pL_vals, the array holding the parameters.
pL_vals = [mDmc1, mPcle1, rDmc1, rW1, ctau1, g1, mu1, muW1, k01, k0W1,
           amplitude1, frequenz1] + rhodtmax1 + rhodtwall1

print(f'k0 = {k01:,.1f}')
print(f'k0W = {k0W1:,.1f}')

# %%
# Ensure that the surface is smooth enough for the size of the balls.
# Just the radii of curvature in the X and Z directions are checked.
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

    # Only positive radii are important, they correspond to concave parts of
    # the street.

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
print(f'min r_x = {r_x_min:.4f} at P({ort_x[0]:.2f}/{ort_x[1]:.2f})')
print(f'min r_z = {r_z_min:.4f} at P({ort_z[0]:.2f}/{ort_z[1]:.2f})')
if rDmc1 < min(r_x_min, r_z_min):
    print('ball fits everywhere:', rDmc1 < min(r_x_min, r_z_min))
else:
    raise ValueError('surface not smooth enough. Make amplitude / '
                     'frequenz smaller.')

# %%
# Randomly place the balls within the wall, that is find valid initial
# locations of the contact points. Exit as soon as a valid configuration
# is found.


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
print()
for i in range(n):
    print(f"Contact point of ball {i}: CP_{i}({CPx1[i]:.2f} / {CPz1[i]:.2f})")
print()
for k, (i, j) in enumerate(pairs):
    if i < j:
        print(f"Distance between ball {i} and ball {j}: {abstand_np[k]:.2f}")
print()
for k in range(n):
    print(f"Distance between ball {k} and wall: "
          f"{abstand_np[int(len(pairs)/2) + k]:.2f}")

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

# %%
# Get consistent initial conditions for the dependent :math:`CP_{ux}, CP_{uz}`.

CP_speeds_lam = sm.lambdify(CPx + CPz + q + u + pL, CP_speeds, cse=True)
CP_speeds_consistent = CP_speeds_lam(*CPx1, *CPz1, *quat_init, *quat_rate,
                                     *pL_vals)

CP_speeds_consistent = CP_speeds_consistent.flatten()

# %%
# Assemble the initial vector :math:`y_0`.

# Copy of their definitions, so no errors occur.
#
# - q_ind = CPx + CPz + q
# - u_ind = [x for i, x in enumerate(u) if i % 4 != 0]
# - u_dep = CPux + CPuz + [x for i, x in enumerate(u) if i % 4 == 0]
# - qL = q_ind + u_ind + u_dep

q_ind1 = list(CPx1) + list(CPz1) + list(quat_init)
u_ind1 = [x for i, x in enumerate(quat_rate) if i % 4 != 0]
u_dep1 = (list(CP_speeds_consistent) +
          [x for i, x in enumerate(quat_rate) if i % 4 == 0])

y0 = q_ind1 + u_ind1 + u_dep1

print("Initial values:")
for i in range(len(y0)):
    print(f"{qL[i]} = {y0[i]:.3f}")
print()
print("error in quaternion configuration constraint norm: "
      f"{np.linalg.norm(constr_quat_lam(*y0, *pL_vals)):.3e}")
print(f"error in velocity constraint norm: "
      f"{np.linalg.norm(speed_constr_lam(*y0, *pL_vals)):.3e}")


# %%
# **Numerical Integration** starts from here.

intervall = 10.0
max_step = 1.e-3
schritte = 5000

times = np.linspace(0, intervall, schritte)

n_p = len(pL_vals)


# %%
# The gradient as would be used in, say, solve_ivp. This is used below
# in the rhs for diffeqpy.


def gradient(t, y, args):
    sol = np.linalg.solve(MM_lam(*y, *args), force_lam(*y, *args))
    return np.array(sol).squeeze()


# %%
# Function called by Julia.
# They are in-place: du is a Julia array, filled element by element
# similar to scikit's odes IDA.
# p is the Julia parameter vector p_jl, its entries corresponding to rhodtmax,
# rhodtwall are updated during an event by the function **affect** below.

dim = len(y0)


def f_jl(du, u, p, t):
    # the drift
    y = [float(u[l1]) for l1 in range(dim)]
    args = [float(p[l1]) for l1 in range(n_p)]
    res = gradient(float(t), y, args)
    for l1 in range(dim):
        du[l1] = float(res[l1])


# %%
# **The event**
#
# There are n_pairs + n possible contacts: one for each ordered pair of
# discs (same order as *pairs* and *rhodtmax*), and one for each disc with
# the wall.
#
# - *condition* fills *out* with the penetration of each contact. It is
#   negative if there is no contact, and positive if there is a contact.
#   The solver checks it after every step, and if one
#   of them changed sign, it finds the exact time of the crossing.
#
# - *affect* is called by the solver only when it detected an event, with the
#   contacts whose penetration changed sign.
#   The event also fires when a disc *leaves* a contact (crossing from
#   above). Then the speed of approach is negative, and nothing is stored, as
#   of no interest here.
#
# Each pair of discs has two entries, (i, j) and (j, i). Both fire at the
# same time.
#
# All impacts are also collected in the list *impacts*, so the hysteresis
# plots below can use the values the solver used.

impacts = []    # entries: (time, contact index, stored impact speed)

# %%
# Just redefined as here rho > 0 for an impact is needed.
# Also, for simplicity (at the expense of speed), collisions of ball_i
# with ball_j and ball_j with ball_i are treated separately.


def ball_to_ball_event():
    abstand = []
    for i, j in pairs:
        abstand.append(2 * rDmc - Dmc[i].pos_from(Dmc[j]).magnitude())
    return abstand


def ball_to_wall_event():
    abstand_list = []
    for i in range(n):
        richtung = Dmc[i].pos_from(O)
        richtung = ((richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).
                    magnitude())
        abstand = me.msubs(rDmc + richtung - rW, aux_dict)
        abstand_list.append(abstand)
    return abstand_list


ball_to_ball_event_lam = sm.lambdify([CPx + CPz, pL],
                                     ball_to_ball_event(), cse=True)
ball_to_wall_event_lam = sm.lambdify([CPx + CPz, pL],
                                     ball_to_wall_event(), cse=True)


def condition(out, u, t, integrator):
    # the array out has one entry for every event (here: disc_i collides with
    # disc_j, or disc_i collides with the boundary)
    # out[k] > 0 means contact k is active (penetration), <= 0 means no contact
    # The solver compares each entry of out to the entry of the previous step
    # to detect zero crossings = event has happened.
    # Then the solver fills in idx, with len(idx) = len(out), like this:
    # idx[k] = 0 no event has happened for contact k
    # idx[k] = 1 event has happened for contact k: crossing was from negative
    # to positive. Penetration has started, see the definition of rho.
    # idx[k] = -1 event has happened for contact k: crossing was from positive
    # to negative. Objects are separated again.
    # The solver determines the exact time the event has happened. This is
    # important here: the speed of approach is read at exactly that time.

    # Put the distances between balls in out.
    out[0: n_pairs] = ball_to_ball_event_lam(u[0: 2*n], pL_vals)
    # Put the distances of balls to wall in out.
    out[n_pairs:] = ball_to_wall_event_lam(u[0: 2*n], pL_vals)


# %%
# Create *affect*. Below described what it does.


def event_indices(idx):
    # returns a list of 0-based (Python style) indices of all contacts which
    # fired / an empty list if no contact took place)
    # It is called by affect only.
    return [k for k in range(len(idx)) if bool(idx[k])]


def rho_dot_ball_event():
    # speed of approach of all balls along the line connecting them
    # v1 > 0 means the balls are approaching each other
    # v1 < 0 means the balls are moving apart
    rhodt_list = []
    for i, j in pairs:
        v1 = (me.msubs(
            (Dmc[i].vel(N) - Dmc[j].vel(N)).dot(Dmc[j].pos_from(Dmc[i]).
                                                normalize()), aux_dict))
        rhodt_list.append(v1.subs(speed_dict))
    return rhodt_list


def rho_dot_wall_event():
    # Calculate the rate of change of the distance from a ball to the wall.
    # rho_dot > 0 means the ball is moving towards the wall.
    # rho_dot < 0 means the ball is moving away from the wall.

    rho_list = []
    for i in range(len(Dmc)):
        v = Dmc[i].vel(N)
        richtung = Dmc[i].pos_from(O)
        richtung = ((richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).
                    normalize())
        rho_dot = v.dot(richtung)
        rho_list.append(rho_dot.subs(speed_dict))
    return rho_list


rho_dot_ball_event_lam = sm.lambdify(qL + pL, rho_dot_ball_event(),
                                     cse=True)
rho_dot_wall_event_lam = sm.lambdify(qL + pL, rho_dot_wall_event(),
                                     cse=True)


def affect(integrator, idx):
    # affect will be called every time the solver detects an event.
    # The user is free to put anything the logic requires or he wants to know
    # about the event happened.
    # Here,
    # - the value of rhodtmax / rhodtwall will be updated in integrator.p,
    #   to be used by the solver to calculate the correct impactforces as per
    #   the H-C model.
    # - the impacts list will be updated with the time, contact index, and
    #   impact speed for later plotting.

    status = integrator.u  # This holds the current state vector.
    speed_ball = rho_dot_ball_event_lam(*status, *pL_vals)
    speed_wall = rho_dot_wall_event_lam(*status, *pL_vals)
    speeds = speed_ball + speed_wall

    for k in event_indices(idx):
        # Only store when entering the contact, not when leaving it.
        rhodt = speeds[k]
        if rhodt > 0.:
            integrator.p[12 + k] = rhodt          # 0-based index from Python
            impacts.append((float(integrator.t), k, rhodt))


# %%
# **Create Events**
#
# This function tells the solver that events may happen.
#
# - condition is described above
# - affect is described above
# - n_pairs + n gives the number of possible events = len(out)
# - save_positions=(False, False) means the solver does not
#   save extra points at the events, so the solution contains exactly the
#   points given by saveat.

cb = de.VectorContinuousCallback(condition, affect, n_pairs + n,
                                 save_positions=(False, False))

# %%
# **Manifold projection**
#
# The solver integrates all speeds, including the dependent ones. The
# constraints are only enforced at the acceleration level, so they drift
# After every accepted step the state projected back
# onto the constraint manifold to improve accuracy:
#
# 1. *Configuration*: each quaternion is divided by its norm, so
#    :math:`|q_i| = 1` again. This is the closest point on the unit sphere.
# 2. *Velocity*: all velocity constraints (no slip and
#    :math:`\frac{d}{dt}|q_i|^2 = 0`) are linear in the speeds,
#    :math:`A(q) \cdot u = b`. With the already corrected :math:`q`, the
#    speeds are replaced by the closest point satisfying them:
#
#    :math:`u \rightarrow u - A^T (A A^T)^{-1} (Au - b)`.
#
# The configuration part comes first, because :math:`A` depends on :math:`q`.
# The sizes of the corrections are stored in *projection_log*, so one can
# see how much the solver drifted between two projections.
#
# Comment on :math:`u \rightarrow u - A^T (A A^T)^{-1} (Au - b)`
#
# The numerical solution :math:`u` will violate the constraints a bit.
# One needs a corrected speed :math:`\hat{u}` such that:
#
# - :math:`A \cdot \hat u = b`. where :math:`A \cdot \hat u` - b =
#   speed constraints.
#
# - :math:`\dfrac{1}{2}|| \hat u - u ||^2` should be minimal.
#
# That is :math:`\hat u` should fulfill the constraints and be as close as
# possible to the calculated solution :math:`u`
#
# Apparently the standard way to find :math:`\hat u` is like this:
#
# - :math:`L = \dfrac{1}{2} \left(\hat u - u \right)^T \left(\hat u - u \right)
#   + \lambda^T \left( A \cdot \hat u - b \right)`
#
# and find a stationary point for :math:`L` for :math:`\hat u` and
# :math:`\lambda`
#
# :math:`\dfrac{\partial{L}}{\partial{\hat u}} = \hat u - u + A^T\lambda = 0
# \longrightarrow \hat u = u - A^T \lambda`     (*)
#
# :math:`\left( \dfrac{\partial{L}}{\partial{\lambda}}
# \text{  just yields the speed constraints}\right)`
#
# Plug this into the constraint:
#
# So :math:`b = A \hat u = Au - AA^T\lambda \longrightarrow \lambda =
# \left(AA^T \right)^{-1} \left( Au - b \right)`
#
# Put this into (*) to get:
#
# :math:`\hat u = u - A^T \left(AA^T \right)^{-1} \left(Au - b \right)`
#

u_all = u_ind + u_dep
A_vel, b_vel = sm.linear_eq_to_matrix(speed_constr, u_all)

A_vel_lam = sm.lambdify(q_ind + pL, A_vel, cse=True)
b_vel_lam = sm.lambdify(q_ind + pL, list(b_vel), cse=True)

n_qi = len(q_ind)                 # number of coordinates in the state
quat_start = 2 * n                # q_ind = CPx + CPz + quaternions

projection_log = []    # entries are: (time, |q correction|, |u correction|)


def project(y, args):
    '''Returns the state y projected onto the constraint manifold, and the
    sizes of the corrections of the coordinates and of the speeds.'''
    y_neu = np.array(y, dtype=float)

    # 1. configuration constraints: normalize the quaternions
    for i in range(n):
        s = slice(quat_start + 4*i, quat_start + 4*(i+1))
        y_neu[s] = y_neu[s] / np.linalg.norm(y_neu[s])

    # 2. velocity constraints, with the corrected coordinates
    A = np.asarray(A_vel_lam(*y_neu[:n_qi], *args), dtype=float)
    b = np.asarray(b_vel_lam(*y_neu[:n_qi], *args), dtype=float)
    speeds = y_neu[n_qi:]
    speeds = speeds - A.T @ np.linalg.solve(A @ A.T, A @ (speeds) - b)
    y_neu[n_qi:] = speeds

    dq = np.linalg.norm(y_neu[:n_qi] - np.asarray(y[:n_qi], dtype=float))
    du = np.linalg.norm(y_neu[n_qi:] - np.asarray(y[n_qi:], dtype=float))
    return y_neu, dq, du

# %%
# Like with event above, affect_projection will be called by the solver after
# every accepted step. As above, the user is free to do whatever logic
# or his needs require. Here
#
# - the state vector will be replaced by the one correted by project.
# - the projection log will be updated with the time and the sizes of
#   the corrections to be plotted below.


def affect_projection(integrator):
    y = [float(integrator.u[ll]) for ll in range(dim)]
    args = [float(integrator.p[ll]) for ll in range(n_p)]
    y_neu, dq, du = project(y, args)
    for ll in range(dim):
        integrator.u[ll] = float(y_neu[ll])
    projection_log.append((float(integrator.t), dq, du))


def condition_projection(u, t, integrator):
    # True: project after every step accepted by the solver.
    return True


# Same as cb above, but for projection.
cb_projection = de.DiscreteCallback(condition_projection, affect_projection,
                                    save_positions=(False, False))


# Check: the initial state must already be on the manifold.
_, dq0, du0 = project(y0, pL_vals)
print(f'initial corrections: q: {dq0:.2e}, u: {du0:.2e}')


# %%
# Better to convert :math:`u_0` and the parameters to Julia vectors.

u0 = jl.convert(jl.Vector[jl.Float64], [float(v) for v in y0])
# integrator.p contains exactly the values of pL_vals. Its last
# n_pairs + n entries (rhodtmax and rhodtwall) are overwritten by the
# affect function defined above.
p_jl = jl.convert(jl.Vector[jl.Float64], [float(v) for v in pL_vals])
tspan = (0., float(intervall))

# %%
# Numerical integration.
#
# Four runs:
#
# 1. With projection active, :math:`c_\tau < 1`, :math:`\mu, \mu_{W} > 0`
# 2. No projection, :math:`c_\tau < 1`, :math:`\mu, \mu_{W} > 0`
# 3. With projection active, :math:`c_\tau = 1`, :math:`\mu, \mu_{W} = 0`
# 4. No projection, :math:`c_\tau = 1`, :math:`\mu, \mu_{W} = 0`
#
# - 1 + 2 to compare how well the constraints are kept
# - 3 + 4 to compare how constant the total energy is in absence of friction
#

# start with empty lists, also when this cell is run again
resultat_list = []
impacts_list = []
projection_log_list = []
pL_vals_list = []

for i in range(4):
    impacts.clear()
    projection_log.clear()

    if i == 0:
        # event and projection.
        # CallbackSet allows to collect the callbacks.
        callbacks = de.CallbackSet(cb, cb_projection)
    elif i == 1:
        # Only event, no projection
        callbacks = de.CallbackSet(cb)
    elif i == 2:
        # Event and projection with modified parameters, so total energy
        # should be constant
        callbacks = de.CallbackSet(cb, cb_projection)
        pL_vals[4] = 1.0  # ctau
        pL_vals[6] = 0.0  # mu
        pL_vals[7] = 0.0  # muW
        p_jl = jl.convert(jl.Vector[jl.Float64], [float(v) for v in pL_vals])
    else:
        callbacks = de.CallbackSet(cb)
        pL_vals[4] = 1.0  # ctau
        pL_vals[6] = 0.0  # mu
        pL_vals[7] = 0.0  # muW
        p_jl = jl.convert(jl.Vector[jl.Float64], [float(v) for v in pL_vals])

    prob = de.ODEProblem(f_jl, u0, tspan, p_jl)
    # Tells how to compute the jacobians.
    fd = de.AutoFiniteDiff()
    alg = de.AutoTsit5(de.Rodas5P(autodiff=fd))
    sol = de.solve(prob,
                   alg,
                   callback=callbacks,  # impacts + projection
                   saveat=times,
                   abstol=1.e-6,
                   reltol=1.e-6,
                   dtmax=max_step)

    print('return code:', sol.retcode)
    times = np.array(sol.t)
    resultat = np.array([[float(sol.u[k][ll]) for ll in range(dim)]
                         for k in range(len(sol.u))])
    print(resultat.shape)
    print(f'{len(impacts)} impacts were recorded')
    resultat_list.append(resultat)
    impacts_list.append(list(impacts))
    projection_log_list.append(list(projection_log))
    pL_vals_list.append(list(pL_vals))

times = np.array(sol.t)


# %%
# How well are the constraints kept?

namen = ([f'CPux_{i}' for i in range(n)] + [f'CPuz_{i}' for i in range(n)] +
         [f'u_{i}' for i in range(n)])

fig, ax = plt.subplots(4, 1, figsize=(8, 14), sharex=True,
                       constrained_layout=True)

msg_list = ["Using projection;", "Without projection:"]


def msg1_list(norm_constr, norm_vel):
    return [
        f"With projection: norm of the {n} configuration constraints over the "
        f"interval [0, {intervall}] is    {norm_constr:.3e}",
        f"With projection: norm of the {3*n} velocity constraints over the "
        f"interval [0, {intervall}] is         {norm_vel:.3e}",
        f"Without projection: norm of the {n} configuration constraints over "
        f"the interval [0, {intervall}] is {norm_constr:.3e}",
        f"Without projection: norm of the {3*n} velocity constraints over the "
        f"interval [0, {intervall}] is "
        f"     {norm_vel:.3e}"
    ]


for k in (0, 1):
    resultat = resultat_list[k]
    msg = msg_list[k]
    config_constr = constr_quat_lam(*[resultat[:, j]
                                      for j in range(resultat.shape[1])],
                                    *pL_vals)
    vel_constr = speed_constr_lam(*[resultat[:, j]
                                    for j in range(resultat.shape[1])],
                                  *pL_vals)
    config_constr = np.array(config_constr)
    vel_constr = np.array(vel_constr)
    norm_constr = np.linalg.norm((np.linalg.norm(config_constr, axis=1)))
    norm_vel = np.linalg.norm((np.linalg.norm(vel_constr, axis=1)))
    print(msg1_list(norm_constr, norm_vel)[0 + 2*k])
    print(msg1_list(norm_constr, norm_vel)[1 + 2*k])
    for i in range(n):
        ax[0 + 2*k].plot(times, config_constr[i],
                         label='quaternion constraint')
        ax[0 + 2*k].set_title(f'{msg} Configuration Constraint')
    for i in range(3*n):
        ax[1 + 2*k].plot(times, vel_constr[i], label=namen[i])
        ax[1 + 2*k].set_title(f'{msg} Velocity Constraint')
ax[-1].set_xlabel('Time')
for i in range(len(ax)):
    ax[i].legend()

# %%
# Size of the corrections made by the projection after each step. They show
# how far the solver drifts from the constraint manifold within one step.
#
projection_log = projection_log_list[0]
pL_vals = pL_vals_list[0]
proj = np.array(projection_log) if projection_log else np.empty((0, 3))

fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
ax.set_yscale('log')
ax.plot(proj[:, 0], proj[:, 1] + 1e-20, label='coordinates (quaternions)')
ax.plot(proj[:, 0], proj[:, 2] + 1e-20, label='speeds')
ax.set_title(f'Corrections by the manifold projection ({len(proj):,} steps) \n'
             rf'c$_\tau$ = {pL_vals_list[0][4]}, $\mu$ = {pL_vals_list[0][6]},'
             rf' $\mu_W$ = {pL_vals_list[0][7]}')
ax.set_xlabel('Time [s]')
ax.set_ylabel('norm of correction')
_ = ax.legend()


# %%
# Plot the energies.
#
# If there is friction in the system, that is :math:`(c_{\tau} < 1.0)
# \lor (\mu > 0.0) \lor (\mu_W > 0.0)` the total energy should drop.
#
# Absent any friction, the constancy of the total energy is likely a measure
# of the accuracy of the solution.

msg_list = ["With projection   :", "Without projection:"]
fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True, layout='constrained')
zaehler = -1
for i in (0, 2, 3):
    zaehler += 1
    resultat = resultat_list[i]
    pL_vals = pL_vals_list[i]
    spalten = resultat.T

    kin_np = kin_energy_lam(*spalten, *pL_vals)
    pot_np = pot_energy_lam(*spalten, *pL_vals)
    spring_np = spring_energy_lam(*spalten, *pL_vals)
    total_np = kin_np + pot_np + spring_np

    ax[zaehler].plot(times, total_np, label='Total Energy')
    ax[zaehler].plot(times, kin_np, label='Kinetic Energy')
    ax[zaehler].plot(times, pot_np, label='Potential Energy')
    ax[zaehler].plot(times, spring_np, label='Spring Energy')
    ax[zaehler].set_title(rf"Energy of the system, c$_\tau$ = {pL_vals[4]}, "
                          rf"$\mu$ = {pL_vals[6]}, $\mu_W$ = {pL_vals[7]}")
    ax[zaehler].set_xlabel('Time [s]')
    ax[zaehler].set_ylabel('Energy [J]')

    if pL_vals[4] == 1.0 and pL_vals[6] == 0.0 and pL_vals[7] == 0.0:
        delta = ((np.max(np.abs(total_np)) - np.min(np.abs(total_np))) /
                 np.max(np.abs(total_np)))
        if i == 2:
            msg = msg_list[0]
        elif i == 3:
            msg = msg_list[1]
        else:
            msg = "Unknown case:"
        print(f"{msg} max. deviation of total energy from being constant = "
              f"{delta * 100:.3e} %")


_ = [a.legend() for a in ax]


# %%
# Calculate the spring energy of :math:`ball_0`

spring_energy = 0

for i, j in pairs:
    if i == 0:
        rho = sm.Max(0, 2 * rDmc - Dmc[i].pos_from(Dmc[j]).magnitude())
        spring_energy += k0 * 2 / 5 * rho**(5/2) / 2

# Due to a ball colliding with the wall.
richtung = Dmc[0].pos_from(O)
richtung = (richtung.dot(N.x) * N.x + richtung.dot(N.z) * N.z).magnitude()
rho = sm.Max(0, rDmc + richtung - rW)
spring_energy += k0W * 2 / 5 * rho**(5/2)

spring_0_lam = sm.lambdify(qL + pL, spring_energy)


# %%
# Calculate the reaction forces on :math:`\text{ball}_0`
#
# As expected, the times of the jumps of the spring energy and the time of the
# jumps of the reaction force at least visually match quite well, due to the
# no slip condition.

run_no = 2
resultat = resultat_list[run_no]
pL_vals = pL_vals_list[run_no]
RHS_np = np.empty((resultat.shape[0], resultat.shape[1]))

# Get the accelerations needed for
for i in range(resultat.shape[0]):
    RHS_np[i, :] = np.linalg.solve(
        MM_lam(*resultat[i, :], *pL_vals),
        force_lam(*resultat[i, :], *pL_vals).squeeze(axis=1))

fx_np = np.empty(resultat.shape[0])
fy_np = np.empty(resultat.shape[0])
fz_np = np.empty(resultat.shape[0])

for i in range(resultat.shape[0]):
    rhs = RHS_np[i, 6*n:]
    fx_np[i] = react_lam(*resultat[i, :], *rhs, *pL_vals)[0].squeeze()
    fy_np[i] = react_lam(*resultat[i, :], *rhs, *pL_vals)[1].squeeze()
    fz_np[i] = react_lam(*resultat[i, :], *rhs, *pL_vals)[2].squeeze()

spring_np = spring_0_lam(*resultat.T, *pL_vals)

fig, ax = plt.subplots(2, 1, figsize=(8, 4), sharex=True, layout='constrained')
ax[0].plot(times, fx_np, label='fx')
ax[0].plot(times, fy_np, label='fy')
ax[0].plot(times, fz_np, label='fz')
ax[-1].set_xlabel('Time [s]')
ax[0].set_ylabel('Force [N]')
ax[0].grid(True)
ax[0].set_title("Reaction forces on the contact point with the street "
                r"of ball$_0$")
ax[0].legend()
ax[1].plot(times, spring_np, label='Spring Energy')
ax[1].set_title(r'Spring energy of ball$_0$')
ax[1].set_ylabel('Energy [Nm]')
_ = ax[1].grid(True)

# %%
# Plot the *hysteresis curve* of :math:`\text{disc}_i` when it collides with
# the wall and of :math:`\text{disc}_i` when it collides with
# :math:`\text{disc}_j`, :math:`i < j`.
#
# The force is calculated with exactly the same formula, and the same
# :math:`\dot \rho^{(-)}`, which the solver used: the impact speeds are taken
# from the list *impacts*, which the event filled. For every saved time, the
# impact speed of the most recent impact of this contact is used.
#
# I only plot, if an impact did take place.
# The black numbers on the curves give the time of the impact.
#
# Recall: impacts is a list of length = number of impacts, where each element
# is  [time, contact_index, impact_speed]. If there are no impacts,
# it is an empty array.

impacts = impacts_list[2]
resultat = resultat_list[2]
pL_vals = pL_vals_list[2]

imp = (np.array(impacts, dtype=float) if len(impacts) > 0
       else np.empty((0, 3)))

spalten = resultat.T


def als_array(liste):
    # lambdify returns a list. Make it a 2D array of shape
    # (len(liste), len(times)), even if an entry happens to be a scalar.
    return np.array([np.broadcast_to(np.asarray(w, dtype=float),
                                     (len(times),)) for w in liste])


# %%
# rho_ball_all holds all the distances between balls for all time steps.
# rho_wall_all holds all the distances between balls and the wall
# for all time steps.

rho_ball_all = als_array(ball_to_ball_event_lam(spalten[0:2*n],
                                                pL_vals))
rho_wall_all = als_array(ball_to_wall_event_lam(spalten[0:2*n], pL_vals))

# %%
# All speeds at all time steps are stored in rhodt_ball_all and rhodt_wall_all.
rhodt_ball_all = als_array(rho_dot_ball_event_lam(*spalten, *pL_vals))
rhodt_wall_all = als_array(rho_dot_wall_event_lam(*spalten, *pL_vals))


def impact_speed_series(k):
    # Returns, for every saved time, the impact speed of the most recent
    # impact of contact k (NaN before the first impact).
    sel = imp[imp[:, 1] == k]
    if sel.shape[0] == 0:
        return np.full(len(times), np.nan)
    sel = sel[np.argsort(sel[:, 0])]
    idx = np.searchsorted(sel[:, 0], times, side='right') - 1
    speeds = sel[np.clip(idx, 0, None), 2]
    speeds[idx < 0] = np.nan
    return speeds


def annotate_impacts(ax, rho, kraft, mask):
    # Writes the time of each impact at the tip of its hysteresis loop
    # (the point of maximum contact force of this impact).
    starts = []
    ends = []
    for i in range(len(mask)):
        in_contact_now = mask[i]
        in_contact_before = mask[i - 1] if i > 0 else False
        in_contact_after = mask[i + 1] if i < len(mask) - 1 else False
        if in_contact_now and not in_contact_before:
            starts.append(i)
        if in_contact_now and not in_contact_after:
            ends.append(i)

    for s, e in zip(starts, ends):
        abschnitt = kraft[s:e+1]
        if np.all(np.isnan(abschnitt)):
            continue        # no impact speed recorded for this contact
        m = s + np.nanargmax(abschnitt)
        ax.text(rho[m], kraft[m], f' {times[s]:.2f}', color='black',
                fontsize=9, va='bottom')


# %%
# Collisions of ball_l1 with the wall. Contact index: n_pairs + l1
for l1 in range(n):
    rho = rho_wall_all[l1]
    mask = rho >= 0.
    if not mask.any():
        continue

    rhodt = rhodt_wall_all[l1]
    speed = impact_speed_series(n_pairs + l1)
    rho_c = np.clip(rho, 0., None)
    # exactly the formula of HC_wall
    kraft = k0W1 * rho_c**1.5 * (1. + 1.5 * (1 - ctau1) *
                                 (rhodt / np.abs(speed)))

    # NaN outside of the contacts, so separate impacts are not connected:
    # matplotlib 'ignores NaN values when plotting.
    rho_plot = np.where(mask, rho, np.nan)
    kraft_plot = np.where(mask, kraft, np.nan)
    # sphinx_gallery_multi_image_block = "single"
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    ax.plot(rho_plot, kraft_plot)
    ax.set_xlabel('penetration depth (m)')
    ax.set_ylabel('contact force (N)')
    ax.set_title(rf'hysteresis curves of successive impacts of ball$_{l1}$'
                 f' with the wall, \n'
                 rf'c$_\tau$ = {ctau1}, '
                 rf'$\mu$ = {mu1}, $\mu_W$ = {muW1}')
    annotate_impacts(ax, rho_plot, kraft_plot, mask)


# %%
# Collisions of ball_l1 with ball_l2, for l1 < l2 only; (l2, l1) gives the
# same curve. Contact index: k, same order as pairs and rhodtmax.
for k, (l1, l2) in enumerate(pairs):
    if l1 >= l2:
        continue

    rho = rho_ball_all[k]
    mask = rho >= 0.
    if not mask.any():
        continue

    rhodt = rhodt_ball_all[k]
    speed = impact_speed_series(k)
    rho_c = np.clip(rho, 0., None)
    kraft = k01 * rho_c**1.5 * (1. + 1.5 * (1 - ctau1) *
                                (rhodt / np.abs(speed)))

    rho_plot = np.where(mask, rho, np.nan)
    kraft_plot = np.where(mask, kraft, np.nan)
    # sphinx_gallery_multi_image_block = "single"
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    ax.plot(rho_plot, kraft_plot, color='red')
    ax.set_xlabel('penetration depth (m)')
    ax.set_ylabel('contact force (N)')
    ax.set_title(rf'hysteresis curves of successive impacts of ball$_{l1}$ '
                 rf'with ball$_{l2}$'
                 f'\n'
                 rf' c$_\tau$ = {ctau1}, $\mu$ = {mu1}, $\mu_W$ = {muW1}')
    annotate_impacts(ax, rho_plot, kraft_plot, mask)

# %%
# Animation
# ---------
fps = 10

resultat = resultat_list[2]
pL_vals = pL_vals_list[2]
sol_vals = interp1d(times, resultat, axis=0)

coordinates = Dmc[0].pos_from(O).to_matrix(N)
for point in Dmc[1:] + Pcle:
    coordinates = coordinates.row_join(point.pos_from(O).to_matrix(N))

coords_lam = sm.lambdify(qL + pL, coordinates, cse=True)

# This is to assign colors of 'plasma' to the discs.
Test = mp.colors.Normalize(0, n)
Farbe = mp.cm.ScalarMappable(Test, cmap='plasma')
farben = [Farbe.to_rgba(ll) for ll in range(n)]    # color of the discs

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
wall_x = rW1 * np.sin(theta)
wall_z = rW1 * np.cos(theta)
ax.plot(wall_x, wall_z, linewidth=2)

LINE1 = []    # the discs
LINE2 = []    # the observers
LINE3 = []    # the traces of the centers

for i in range(n):
    # own names, so the initial state vector y0 is not overwritten
    x_start = coords_lam(*sol_vals(0.0), *pL_vals)[0, i]
    z_start = coords_lam(*sol_vals(0.0), *pL_vals)[2, i]
    line1 = Circle((x_start, z_start), rDmc1)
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
    coords = coords_lam(*sol_vals(tt), *pL_vals)
    for j in range(n):
        x_values[i, j] = coords[0, j]
        z_values[i, j] = coords[2, j]


def update(t):
    ax.set_title(f'System with {n} bodies, running time {t:.2f} sec' + '\n'
                 rf' c$_\tau$ = {pL_vals[4]}, $\mu$ = {pL_vals[6]}, '
                 rf'$\mu_W$ = {pL_vals[7]}', fontsize=12)

    coords = coords_lam(*sol_vals(t), *pL_vals)
    idx = np.searchsorted(frames, t)
    for i in range(n):
        LINE1[i].set_center([coords[0, i], coords[2, i]])
        LINE1[i].set_color(farben[i])
        LINE2[i].set_data([coords[0, i + n]], [coords[2, i + n]])
        LINE3[i].set_data(x_values[: idx, i],
                          z_values[: idx, i])
        LINE3[i].set_color(farben[i])


ani = animation.FuncAnimation(fig, update, frames=frames, interval=1000/fps)

plt.show()
