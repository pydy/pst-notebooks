# %%
r"""
Colliding Discs Driven by White Noise
=====================================

Objectives
----------

- Show how to simulate collisions modeled by Hunt-Crossley's approach.
- Show how to numerically integrate the system with noise using
  Julia's ``DifferentialEquations.jl`` package with its ``diffeqpy``
  Python interface.
- Show how to use an *event* (a ``VectorContinuousCallback`` of
  ``DifferentialEquations.jl``) to record the penetration speed right at the
  moment of impact, which Hunt-Crossley's method needs.

Description
-----------

n discs of mass :math:`m_0` and radius :math:`r_0` are sliding without
friction on the horizontal X/Z plane within a circular boundary defined by a
wall of radius :math:`R_W` and center at the origin. A particle of mass
:math:`m_o` is attached to each disc.
Initially, they are at rest, but then white noise forces act on their
center of mass and white noise torque also acts on them.
Collisions between the discs and with the wall are modeled using
Hunt-Crossley's approach. This approach is explained below.

The collision force between two discs is always on the line
:math:`\overline{Dmc_i, Dmc_j}, 0 \le i, j \le n-1, i \neq j`.
The collision force between a disc and the wall is on the line from the
origin through :math:`Dmc_i`, as this line is perpendicular to the tangent of
the circular wall at the contact point.

There is speed-dependent friction between discs, with coefficient
:math:`m_u`, and between wall and discs, with coefficient :math:`m_{uW}`.
The friction force is proportional to the slip speed times the normal force.

Notes
-----

- There is a stochastic integration library ``sdeint`` but it has been
  dormant for over 4 years. ``DifferentialEquations.jl`` with ``diffeqpy``
  seems to be active. It is based on Julia, and to really take advantage
  of its speed, knowledge of Julia (which I do not have) is helpful.
  ``diffeqpy`` works fine, but probably slower.
- Modeling collisions using Hunt-Crossley requires the penetration speed
  right before the impact, :math:`\dot\rho^{(-)}`. It is recorded with an
  *event*: the solver watches the penetration of every possible contact. When
  a penetration crosses zero from below (= the moment of impact), the solver
  finds the exact time of the crossing, and calls a Python function
  which stores the current penetration speed in the parameter vector. This
  value then stays constant during the whole contact, until the next impact.

Hunt-Crossley's Method
----------------------

Reference is this article:
https://www.sciencedirect.com/science/article/pii/S0094114X23000782

This is with dissipation during the collision, the general force is given in
(63) as
:math:`f_n = k_0 \cdot \rho + \chi \cdot \dot \rho`, with :math:`k_0` as
below, :math:`\rho` the penetration, and :math:`\dot\rho` the speed of the
penetration.
The more realistic force (64) below uses :math:`\rho^n`; in the article it is
stated that the exponent :math:`n = \frac{3}{2}` is a good choice, it is
derived in Hertz' approach. (This exponent :math:`n` has nothing to do with
the number of discs :math:`n`.) Of course, :math:`\rho, \dot\rho` must be
the signed magnitudes of the respective vectors.

A more realistic force is given in (64) as:
:math:`f_n = k_0 \cdot \rho^n + \chi \cdot \rho^n\cdot \dot \rho`, as this
avoids discontinuity at the moment of impact.

**Hunt and Crossley** give this value for :math:`\chi`, see table 1:

.. math::

    \chi = \dfrac{3}{2} \cdot(1 - c_\tau) \cdot \dfrac{k_0}{\dot \rho^{(-)}},

where :math:`c_\tau = -\dfrac{v_1^{(+)} - v_2^{(+)}}{v_1^{(-)} - v_2^{(-)}}`,
where :math:`v_i^{(-)}, v_i^{(+)}` are the speeds of :math:`body_i`, before
and after the collision, see (45) (the minus sign makes :math:`c_\tau`
positive, as the relative speed changes sign during the collision),
:math:`\dot\rho^{(-)}` is the speed right at the time the impact starts.
:math:`c_\tau` is an experimental factor, apparently around 0.8 for steel.

Using (64), this results in their expression for the force:

.. math::

    f_n = k_0 \cdot \rho^n \left[1 + \dfrac{3}{2} \cdot(1 - c_\tau) \cdot
    \dfrac{\dot\rho}{\dot\rho^{(-)}}\right]

with
:math:`k_0 = \frac{4}{3\cdot(\sigma_1 + \sigma_2)} \cdot
\sqrt{\frac{R_1 \cdot R_2}{R_1 + R_2}}`,
where :math:`\sigma_i = \frac{1 - \nu_i^2}{E_i}`,
with :math:`\nu_i` = Poisson's ratio, :math:`E_i` = Young's modulus,
:math:`R_1, R_2` the radii of the colliding bodies, :math:`\rho` the
penetration depth. All is near equations (54) and (61) of this article.

As per the article, :math:`n = \frac{3}{2}` is always to be used.

*spring energy* =
:math:`k_0 \cdot \int_{0}^{\rho} k^{3/2}\,dk =
k_0 \cdot\frac{2}{5} \cdot \rho^{5/2}`.
I assume, the dissipated energy cannot be given in closed form, at least the
article does not give one.

*Notes*

- :math:`c_\tau = 1.0` gives **Hertz's** solution to the impact problem, also
  described in the article.
- From the discs' point of view, the wall is concave. I model this by taking
  :math:`R_2 = -R_W`. I did not check whether this is correct.

Contact with the Wall
---------------------

The wall is a circle of radius :math:`R_W` with center at the origin. Hence
the point of the wall closest to the center :math:`Dmc_i` of a disc is always
on the radial line from the origin through :math:`Dmc_i`:

.. math::

    CP_i = R_W \cdot \dfrac{\vec{x}_i}{|\vec{x}_i|}

So the penetration of :math:`disc_i` into the wall is

.. math::

    \rho_i = |\vec{x}_i| + r_0 - R_W

and the normal of the wall at the contact point is radial.

Variables
---------

- :math:`n` : number of discs
- :math:`q_0...q_{n-1}` : generalized coordinates for the rotation of the
  discs
- :math:`u_0...u_{n-1}` : the angular speeds
- :math:`x_i, z_i` : the coordinates, in the inertial frame :math:`N`, of the
  center of the i-th disc
- :math:`ux_i, uz_i` : their speeds
- :math:`N` : frame of inertia
- :math:`P_0` : point fixed in N
- :math:`A_i`: body fixed frame of the i-th disc
- :math:`m_0`: mass of the discs
- :math:`m_o`: mass of the observer (particle) on each disc
- :math:`Dmc_i`: center of the i-th disc
- :math:`Po_i`: observer (particle) on i-th disc
- :math:`\alpha_i`: distance of observer on i-th disc, as a fraction of
  :math:`r_0`
- :math:`r_0, R_W, k_0`: radius of the discs, radius of the wall, contact
  stiffness of the discs (calculated from Young's modulus and Poisson's
  ratio)
- :math:`k_{0W}`: contact stiffness for the collision of a disc with the wall
- :math:`i_{YY}`: moment of inertia of the discs
- :math:`m_u`: coefficient of friction between discs.
- :math:`m_{uW}`: coefficient of friction between disc and wall.
- :math:`c_\tau`: the experimental constant needed for Hunt-Crossley
- :math:`rhodt_{max}`: the collision speeds of the discs right at impact,
  recorded by the event during integration, needed for Hunt-Crossley
- :math:`rhodt_{wall}`: the collision speeds when :math:`disc_i` hits the
  wall, also recorded by the event.
- :math:`FR_{x_i}` : the x-component of the random force on the i-th disc
- :math:`FR_{z_i}` : the z-component of the random force on the i-th disc
- :math:`TR_{i}` : the random torque on the i-th disc

"""

# %%
# Julia setup: must run before juliacall/diffeqpy is imported.
# (I installed it with the help of AI)
import os
julia_bin = r"C:\Users\Peter\AppData\Local\julias\julia-1.13\bin"
os.environ["PATH"] = julia_bin + os.pathsep + os.environ["PATH"]
os.environ["PYTHON_JULIAPKG_EXE"] = julia_bin + r"\julia.exe"

# %%
# juliacall (used by diffeqpy) must be imported before the other Python
# packages, not sure why.
from diffeqpy import de
from juliacall import Main as jl


# %%
# Import necessary Python packages.
import sympy.physics.mechanics as me
import sympy as sm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mp
from itertools import permutations
from scipy.interpolate import interp1d
from opty.utils import MathJaxRepr
from matplotlib import animation


# %%
# This is needed to exit a loop, when a feasible initial location of the discs
# within the limitations of the wall was found.


class Rausspringen(Exception):
    pass


# %%
# Set number of discs, and verify it is an integer larger than 1.
n = 4

if isinstance(n, int) is False or n < 2:
    raise Exception('n must be an integer larger than 1')

# %%
# All ordered pairs (i, j), :math:`i \neq j`, of discs. This list is used
# at several places.
pairs = list(permutations(range(n), r=2))
n_pairs = len(pairs)

# %%
# Define the generalized coordinates and the velocities of the discs.
q_list = me.dynamicsymbols(f'q:{n}')      # rotation angles of the discs
u_list = me.dynamicsymbols(f'u:{n}')      # angular speeds
x_list = me.dynamicsymbols(f'x:{n}')      # x-coordinates of the centers
z_list = me.dynamicsymbols(f'z:{n}')      # z-coordinates of the centers
ux_list = me.dynamicsymbols(f'ux:{n}')    # their speeds in x-direction
uz_list = me.dynamicsymbols(f'uz:{n}')    # their speeds in z-direction

# %%
# List of random forces.
FR_list = [(me.dynamicsymbols(f'FR_x{i}'), me.dynamicsymbols(f'FR_z{i}'))
           for i in range(n)]
TR_list = list(me.dynamicsymbols(f'TR:{n}'))

# %%
# Strength of the random forces: 2 forces and 1 torque per disc.
sigma_list = list(sm.symbols(f'sigma:{3*n}'))

# %%
# Define the disc/disc penetration speeds and the wall penetration speeds at
# the moment of impact. They are parameters of the equations of motion,
# stored in p_jl; their numerical values are set by the event during the
# integration.
rhodtmax = [sm.symbols('rhodtmax' + str(i) + str(j)) for i, j in pairs]
rhodtwall = list(sm.symbols(f'rhodtwall:{n}'))

# %%
# Constants of the system.
m0, mo, r0, RW, k0, k0W, iYY, ctau, mu, muW = sm.symbols(
    'm0, mo, r0, RW, k0, k0W, iYY, ctau, mu, muW')

# %%
# Define the reference frame, body fixed frames and points for the system.
# Create the bodies.
N = me.ReferenceFrame('N')
P0 = me.Point('P0')      # the origin, also the center of the wall
P0.set_vel(N, 0)

t = me.dynamicsymbols._t

A_list = sm.symbols(f'A:{n}', cls=me.ReferenceFrame)
Dmc_list = sm.symbols(f'Dmc:{n}', cls=me.Point)
Po_list = sm.symbols(f'Po:{n}', cls=me.Point)
alpha_list = sm.symbols(f'alpha:{n}')

Body1 = []      # the discs
Body2 = []      # the observers (particles) on the discs
for i in range(n):
    # The discs rotate about the vertical N.y axis.
    A_list[i].orient_axis(N, q_list[i], N.y)
    A_list[i].set_ang_vel(N, u_list[i] * N.y)

    # Center of the disc and its velocity.
    Dmc_list[i].set_pos(P0, x_list[i]*N.x + z_list[i]*N.z)
    Dmc_list[i].set_vel(N, ux_list[i]*N.x + uz_list[i]*N.z)

    # The observer is fixed on the disc, at distance alpha * r0 from its
    # center.
    Po_list[i].set_pos(Dmc_list[i], r0 * alpha_list[i] * A_list[i].x)
    Po_list[i].v2pt_theory(Dmc_list[i], N, A_list[i])

    I_disc = me.inertia(A_list[i], 0, iYY, 0)
    body = me.RigidBody('body' + str(i), Dmc_list[i], A_list[i], m0,
                        (I_disc, Dmc_list[i]))
    teil = me.Particle('teil' + str(i), Po_list[i], mo)
    Body1.append(body)
    Body2.append(teil)
BODY = Body1 + Body2

# %%
# **Colliding force between discs**
#
# This function returns the force, as given by Hunt-Crossley, which :math:`P_1`
# exerts on :math:`P_2`.
#
# The relevant speed is only the speed component in :math:`\overline{P_1 P_2}`
# direction.
#
# ``sm.Heaviside(2. * r - abstand, 0)`` ensures, that there is a
# force only during the collision.
#
# :math:`\dot\rho^{(-)}` is recorded by the event during integration. It is
# stored as a positive number (the speed of approach), so
# :math:`\dfrac{-\dot\rho}{|\dot\rho^{(-)}|}` is +1 at the moment of impact,
# zero at maximum penetration and negative during the rebound.


def HC_disc(N, P1, P2, r, ctau, rhodtmax, k0):
    '''
Calculates the contact force **exerted by P1 on P2**, according to the
Hunt-Crossley formula given above.
I assume, that the contact force always acts along the line P1/P2. I think,
this is a fair assumption if the colliding discs are homogeneous.

The variables in the list are

- N is the inertial frame
- P1, P2 are the centers of the two discs
- r is the radius of the discs
- ctau, the experimental constant needed
- rhodtmax, the speed of approach of P1 and P2, right at the impact time,
  measured in N. It is recorded by the event during the integration.
- k0 is the force constant
    '''
    vektorP1P2 = P2.pos_from(P1)
    abstand = vektorP1P2.magnitude()
    richtung = vektorP1P2.normalize()
    rho = (2.*r - abstand)/2.0  # rho > 0 when penetration takes place
    # rate of change of the distance: negative while the discs approach.
    geschw = vektorP1P2.diff(t, N)
    # Only the component of the relative velocity along the line connecting
    # the centers matters for the contact force.
    rhodt = me.dot(geschw, richtung)

    # if rho < 0, there is no penetration, so we set it to 0 to avoid issues
    # with rho**(3/2)
    rho = sm.Max(rho, sm.S(0))

    kraft = (k0 * rho**(3/2) * (1. + 3./2. * (1 - ctau) *
                                (-rhodt/sm.Abs(rhodtmax))) *
             sm.Heaviside(2. * r - abstand, 0.) * richtung)

    return kraft


# %%
# **Collision force between disc and the wall**
#
# The penetration is
# :math:`\rho = |\vec{x}_{Dmc}| + r_0 - R_W`, and the force acts along the
# radial line, pointing inward.


def HC_wall(N, P1, P0, r, RW, ctau, rhodtwall, k0W):

    '''
Calculates the contact force exerted by the wall on P1, according to the
Hunt-Crossley formula given above. The contact force acts in the direction
normal to the tangent of the wall at the contact point, that is along the
line from the origin through P1, pointing inward.

The variables in the signature are

- N is the inertial frame
- P1 is the center of the disc
- P0 is the center of the circular wall, the origin
- r is the radius of the disc
- RW is the radius of the wall
- ctau, the experimental constant needed
- rhodtwall, the speed with which P1 moves into the wall right at the impact.
  It is recorded by the event during the integration.
- k0W is the force constant.
    '''
    vektor = P1.pos_from(P0)
    abstand = vektor.magnitude()
    # inward normal of the wall at the contact point
    richtung = -vektor.normalize()
    # penetration. Positive if the disc is in collision with the wall
    rho = abstand + r - RW
    # speed component in direction of the inward normal:
    # negative while the disc moves into the wall
    rhodt = me.dot(P1.vel(N), richtung)
    heavi = sm.Heaviside(rho, 0.)
    # if rho < 0, there is no penetration. This avoids problems with rho**(3/2)
    rho = sm.Max(rho, sm.S(0))

    kraft0 = (k0W * rho**(3/2) * (1. + 3./2. * (1 - ctau) *
                                  (-rhodt/sm.Abs(rhodtwall))) *
              heavi * richtung)

    return kraft0


# %%
# **Friction when a disc hits another disc**
#
# The friction force at the contact point is replaced by a free moment
# :math:`\tau` and
# a force :math:`F` acting on the mass center of the disc.
#
# This website:
# https://math.stackexchange.com/q/2195047
#
# gives: :math:`b = a \times x \rightarrow x = \dfrac{b \times a}{|a|^2}`
#
# This way, one can easily get the force acting on P1
#
# The torque is :math:`\tau = a \times F` with
# :math:`a = \frac{1}{2} \cdot \overline{P_1 P_2}`, so
# :math:`F = \dfrac{\tau \times a}{|a|^2}`


def friction_disc(N, A1, A2, P1, P2, r, ctau, rhodtmax, k0, mu):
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

    force_coll = HC_disc(N, P2, P1, r, ctau, rhodtmax, k0).magnitude()
    force_fric = (force_coll * mu * delta_v)

    heavi = sm.Heaviside(2. * r - abstand.magnitude(), 0.)

    # torque of the friction force about the center P1
    torque = 0.5 * abstand.cross(force_fric) * heavi

    # the component of the friction force perpendicular to abstand, which
    # acts on the center P1: F = (tau x a) / |a|^2 with a = abstand / 2
    kraft = torque.cross(abstand) / (0.5 * me.dot(abstand, abstand))

    return [kraft, torque]


# %%
# **Friction when a disc hits the wall**
# Same idea as above.


def friction_wall(N, A1, P1, P0, r, RW, ctau, rhodtwall, k0W, mu):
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
    vektor = P1.pos_from(P0)
    # outward unit vector, from the center of the wall through P1
    n_out = vektor.normalize()
    # penetration, positive during contact
    rho = vektor.magnitude() + r - RW
    heavi = sm.Heaviside(rho, 0.)

    # contact point on the disc: at distance r from P1, toward the wall
    CPa = me.Point('CPa')
    CPa.set_pos(P1, r * n_out)
    CPa.v2pt_theory(P1, N, A1)

    force_coll = HC_wall(N, P1, P0, r, RW, ctau, rhodtwall, k0W).magnitude()
    force_fric = -force_coll * mu * CPa.vel(N)

    # torque about P1
    torque0 = CPa.pos_from(P1).cross(force_fric) * heavi
    kraft0 = torque0.cross(n_out) / r

    return [kraft0, torque0]


# %%
# **Force from the collision of discs with discs and discs with the wall**
#
# With the list *pairs* I get all possible forces of
# :math:`disc_j` on :math:`disc_i`, :math:`0 \le i, j \le n-1`,
# :math:`i \neq j`
#
# This is not the most efficient way to do it, as for example
# :math:`F^{disc_i \space \backslash \space disc_j} =
# -F^{disc_j \space \backslash \space disc_i}`,
# but this way seems easier to keep it all 'straight'.
FL = []

# %%
# Hunt-Crossley type collision forces between discs and between disc and
# wall.
for zaehler, (i, j) in enumerate(pairs):
    FL.append((Dmc_list[i], HC_disc(N, Dmc_list[j], Dmc_list[i], r0, ctau,
                                    rhodtmax[zaehler], k0)))

for i in range(n):
    FL.append((Dmc_list[i], HC_wall(N, Dmc_list[i], P0, r0, RW, ctau,
                                    rhodtwall[i], k0W)))

# %%
# Friction forces between discs.
# friction_disc is called only once per pair, :math:`i < j`. It returns the
# force and the torque on :math:`disc_i`. :math:`disc_j` gets the opposite
# force and the same
# torque (both the friction force and its lever arm change sign).
for zaehler, (i, j) in enumerate(pairs):
    if i > j:
        continue    # each pair only once, (j, i) is handled with (i, j)
    kraft, torque = friction_disc(N, A_list[i], A_list[j], Dmc_list[i],
                                  Dmc_list[j], r0, ctau, rhodtmax[zaehler],
                                  k0, mu)
    FL.append((Dmc_list[i], kraft))
    FL.append((Dmc_list[j], -kraft))
    FL.append((A_list[i], torque))
    FL.append((A_list[j], torque))

# %%
# Friction forces between disc and wall.
for i in range(n):
    kraft, torque = friction_wall(N, A_list[i], Dmc_list[i], P0, r0, RW, ctau,
                                  rhodtwall[i], k0W, muW)
    FL.append((Dmc_list[i], kraft))
    FL.append((A_list[i], torque))

# %%
# Add the random forces and torques.
for i in range(n):
    FL.append((Dmc_list[i], FR_list[i][0] * N.x))
    FL.append((Dmc_list[i], FR_list[i][1] * N.z))
    FL.append((A_list[i], TR_list[i] * N.y))

# %%
# Kane's equations.
kd = [i - sm.Derivative(j, t) for i, j in zip(u_list + ux_list + uz_list,
                                              q_list + x_list + z_list)]

q_ind = x_list + z_list + q_list
u_ind = ux_list + uz_list + u_list

KM = me.KanesMethod(N, q_ind=q_ind, u_ind=u_ind, kd_eqs=kd)
fr, frstar = KM.kanes_equations(BODY, FL)

MM = KM.mass_matrix_full
print('MM shape', MM.shape)
print('MM DS', me.find_dynamicsymbols(MM))
print('MM free symbols', MM.free_symbols)
print(f'MM contains {sm.count_ops(MM):,} operations \n')

force = KM.forcing_full
print('force DS', me.find_dynamicsymbols(force), '\n')
print('force free symbols', force.free_symbols, '\n')
print(f'force contains {sm.count_ops(force):,} operations')

# %%
# Separate out the random forces and torques:
#
# The equations of motion created above are of the form:
#
# - :math:`M \ddot{q} = f(q, \dot{q}, .., \text{random forces})`
#
# The random forces are linear in :math:`f(...)` and needed is this form:
#
# .. math::
#
#     M \ddot{q} = \overrightarrow{\text{drift vector}(q, \dot{q},...)} +
#     \text{diffusion matrix}\cdot \overrightarrow{\text{random forces}}
#
# to get a stochastic differential equation:
#
# .. math::
#
#     du = M^{-1} \cdot \text{drift } dt + M^{-1} \cdot \text{diffusion}
#     \cdot \Sigma \cdot dW
#
# :math:`\Sigma` is the 'strength' of the random excitation, :math:`W` is
# Brownian motion.
random_forces = [x for pair in FR_list for x in pair] + TR_list

# %%
# linear_eq_to_matrix returns AA, bb with force = AA * random_forces - bb
AA, bb = sm.linear_eq_to_matrix(force, random_forces)

# %%
# get the drift vector.
force = -bb

# %%
# Get the diffusion matrix.
diffusion = AA * sm.diag(*sigma_list)
print('diffusion matrix')
MathJaxRepr(diffusion)

# %%
# Here various **functions** are defined, which are needed later.
#
# - *Dmc_distanz*: Holds the distance between :math:`disc_j` and
#   :math:`disc_i`, :math:`0 \le i, j \le n-1`, :math:`i \neq j`. Needed to
#   find valid initial positions.
# - *kin_energie*: calculates the kinetic energy of the bodies and
#   particles.
# - *spring_energie*: calculates the spring energy of the colliding bodies.
#
Dmc_distanz = [Dmc_list[i].pos_from(Dmc_list[j]).magnitude()
               for i, j in pairs]

kin_energie = sum([body.kinetic_energy(N) for body in BODY])

spring_energie = 0.

# %%
# Collisions of discs. Each pair only once, hence i < j.
for i in range(n-1):
    for j in range(i+1, n):
        distanz = Dmc_list[i].pos_from(Dmc_list[j]).magnitude()
        rho = sm.Max((2.*r0 - distanz)/2.0, sm.S(0.))
        rho = rho**(5/2)
        spring_energie += (2. * k0 * 2./5. * rho *
                           sm.Heaviside(2.*r0 - distanz, 0.))

# %%
# Collision of discs with the wall.
for i in range(n):
    # distance of the center of disc_i from the center of the wall
    abstand = Dmc_list[i].pos_from(P0).magnitude()
    # penetration. Positive if the disc is in collision with the wall
    rho_w = abstand + r0 - RW
    # if rho < 0., rho**(5/2) will give problems
    rho = sm.Max(rho_w, sm.S(0))
    rho = rho**(5/2)
    spring_energie += k0W * 2./5. * rho * sm.Heaviside(rho_w, 0.)

# %%
# Compilation.
qL = q_ind + u_ind
# The event function below uses these indices:
# pL[2] = r0, pL[3] = RW, rhodtmax start at index 10 + n,
# rhodtwall start at index 10 + n + n_pairs.
# They are so stored in integrator.p
pL = ([m0, mo, r0, RW, k0, k0W, iYY, ctau, mu, muW] +
      list(alpha_list) + rhodtmax + rhodtwall)
pL2 = [m0, mo, r0, RW, k0, k0W, iYY, ctau, mu, muW] + list(alpha_list)

MM_lam = sm.lambdify(qL + pL, MM, cse=True)
force_lam = sm.lambdify(qL + pL, force, cse=True)

diffusion_lam = sm.lambdify(qL + pL + sigma_list, diffusion, cse=True)

Dmc_distanz_lam = sm.lambdify(x_list + z_list, Dmc_distanz, cse=True)

kin_lam = sm.lambdify(qL + pL2, kin_energie, cse=True)
spring_lam = sm.lambdify(qL + pL2, spring_energie, cse=True)

# %%
# **Set initial conditions and parameters**
#
# 1. The discs are randomly placed within the walls, such that they do not
#    touch the walls (the gap is :math:`r_0` on the coordinate axes, smaller
#    in between), and they have a distance of at least :math:`r_0` from one
#    another. If this cannot be found after 2000 trials an exception is
#    raised. As soon as a good placement is found, the loop is left.
#
# 2. Assign arbitrary non-zero values to rhodtmax and rhodtwall. They will be
#    overwritten by the event at the first impact of each contact, so their
#    values do not matter. They only must not be zero, as they appear in the
#    denominator.
#
# 3. Calculate :math:`k_0` and :math:`k_{0W}`. The wall is modeled as a disc
#    with :math:`r_W = -R_W`. All discs have same radius :math:`r_0`, so
#    :math:`\sqrt{\frac{r_0 \cdot r_0}{r_0 + r_0}} = \sqrt{\frac{r_0}{2}}`
#    for collisions between discs.
#    I make the assumption, that the material constants of discs and walls
#    are the same.
#
# If I set Young's modulus, :math:`E_Y`, much larger than :math:`10^3`
# the numerical integration runs very long, or even aborts.
# I use :math:`2\cdot 10^3`.
r01 = 1.0    # radius of each disc
RW1 = 5.0    # Radius of the border circle
m01 = 1.0    # mass of each disc
mo1 = 1.0    # mass of the observer

mu1 = 0.1     # friction between discs
muW1 = 0.1    # friction between disc and wall
ctau1 = 0.9   # experimental constant, about 0.8 for steel per the article

# %%
# Strengths of the random forces in N.x, N.z direction on each Dmc.
#
# Random torques in N.y direction on each disc.
sigmaF1 = 2.0         # strength of the random forces
sigmaT1 = 1.0         # strength of the random torques

# %%
# Order must match random_forces =
# [FR_x0, FR_z0, FR_x1, FR_z1, ..., TR0, TR1, ...]
sigma_list1 = [sigmaF1 for _ in range(2*n)] + [sigmaT1 for _ in range(n)]

# %%
# Initial conditions for the rotation of each disc.
q_list1 = [0. for _ in range(len(q_list))]

# %%
# Location of the observers.
alpha_list1 = [0.99 for _ in range(len(alpha_list))]

# %%
# Randomly place the discs as described above.
zaehler = 0
gefunden = False
while zaehler < 2000:
    zaehler += 1
    try:
        x_listen = []
        z_listen = []
        for i in range(n):
            x_listen.append(np.random.choice(
                np.linspace(-RW1 + 2.*r01, RW1 - 2.*r01, 100)))
            z_listen.append(np.random.choice(
                np.linspace(-np.sqrt(RW1**2 - x_listen[-1]**2) + 2.*r01,
                            np.sqrt(RW1**2 - x_listen[-1]**2) - 2.*r01, 100)))
        test = np.all(
            np.array(Dmc_distanz_lam(*x_listen, *z_listen)) - 3.*r01 > 0.)
        x_list1 = x_listen
        z_list1 = z_listen

        if test:
            raise Rausspringen
    except Rausspringen:
        gefunden = True
        break

if gefunden:
    print(f'it took {zaehler} rounds to get valid initial conditions')
    for zaehler, (i, j) in enumerate(pairs):
        if i < j:
            print(
                f'distance between disc_{i} and disc_{j} is '
                f'{Dmc_distanz_lam(*x_list1, *z_list1)[zaehler] - 2.*r01:.2f}')
else:
    raise Exception(' no good location for discs found, make RW1 larger.')

# %%
# Initial speeds.
epsilon = 0.0
ux_list1 = [epsilon for _ in range(n)]
uz_list1 = [epsilon for _ in range(n)]
u_list1 = [epsilon for _ in range(n)]

# %%
# Assign non-zero values to rhodtmax and rhodtwall. Of no importance, they will
# be overwritten by the event at the first impact.
rhodtmax1 = [1. for _ in range(n_pairs)]
rhodtwall1 = [1. for _ in range(n)]

# %%
# Calculate k01 and k0W1
nu = 0.28    # Poisson's ratio for steel.
# units: N/m^2, Young's modulus, around 2*10^11 for steel
EY = 2.e3
RW11 = -RW1   # the concave wall is modeled as a disc with negative radius
sigma = (1 - nu**2) / EY
k01 = 4. / (3.0 * (sigma + sigma)) * np.sqrt(r01/2.)
k0W1 = 4. / (3.0 * (sigma + sigma)) * np.sqrt((r01*RW11)/(r01 + RW11))

iYY1 = 0.5 * m01 * r01**2       # disc about its axis of symmetry, N.y

y0 = x_list1 + z_list1 + q_list1 + ux_list1 + uz_list1 + u_list1
pL_vals = ([m01, mo1, r01, RW1, k01, k0W1, iYY1, ctau1, mu1, muW1] +
           alpha_list1 + rhodtmax1 + rhodtwall1)
pL2_vals = ([m01, mo1, r01, RW1, k01, k0W1, iYY1, ctau1, mu1, muW1] +
            list(alpha_list1))
print('parameters are:')
for zahl, (i, j) in enumerate(zip(pL, pL_vals)):
    if zahl < 14:
        print(f'{i}: {j:.2f}')

# %%
# Numerical Integration
# ----------------------
#
# **Noise**
#
# The equations are integrated as an Itô SDE with Julia's
# *DifferentialEquations.jl* (via *diffeqpy*):
#
# .. math::
#
#     d\mathbf{y} = M^{-1}(\mathbf{y})\, \mathbf{f}(\mathbf{y}, t)\, dt +
#     M^{-1}(\mathbf{y})\, A\, \Sigma \, d\mathbf{W}
#
# - diffusion: a :math:`6n \times 3n` matrix, so the noise is non-diagonal,
#   hence ``noise_rate_prototype`` must be given.
# - ``LambaEM`` is an adaptive Euler-Maruyama method that works with
#   non-diagonal noise.
#
# **Penetration speed at impact**
#
# :math:`\dot \rho^{(-)}` is recorded by an event, as described at the top.
# The parameters are kept in a Julia vector *p_jl*, which the solver owns.
# The event changes the entries of *p_jl* belonging to rhodtmax and
# rhodtwall, and the drift and diffusion functions read their parameters from
# *p_jl*.
#
# I use *max_step* (= dtmax) so the solver does not take too large steps
# during the short contacts.
intervall = 10.0
max_step = 1.e-2
schritte = 5000

times = np.linspace(0, intervall, schritte)

# %%
# Indices into the parameter vector, see the remark at pL above.
i_rhomax = 10 + n                  # index of the first rhodtmax
i_rhowall = 10 + n + n_pairs       # index of the first rhodtwall
n_p = len(pL_vals)                 # number of parameters

# %%
# There is a minute chance of the following to happen:
# the speed right before the impact, :math:`\dot{\rho}^{(-)} \approx 0` that is
# the two objects barely hit each other.
#
# Then a random impulse pushes the disc in the direction of the other disc or
# the wall.
#
# :math:`\dfrac{\dot \rho}{\dot{\rho}^{(-)}}` will become very large.
#
# To avoid this physically probably unreasonable result
# :math:`\dot{\rho}^{(-)} \geq v_{min}` is enforced in *affect*.
v_min = 1.e-3

# %%
# Drift: solves :math:`M \cdot \dot y = f` for :math:`\dot y`.


def gradient(t, y, args):
    sol = np.linalg.solve(MM_lam(*y, *args), force_lam(*y, *args))
    return np.array(sol).squeeze()


# %%
# Diffusion: :math:`M^{-1} \cdot (A \cdot \text{diag}(\sigma))`, has shape
# :math:`(6n, 3n)`.


def diffusion_np(t, y, args):
    MM_np = MM_lam(*y, *args)
    B = diffusion_lam(*y, *args, *sigma_list1)
    return np.linalg.solve(MM_np, B)


# %%
# Functions called by Julia.
# They are in-place: du is a Julia array, filled element by element
# similar to scikit's odes IDA.
# p is the Julia parameter vector p_jl, its entries corresponding to rhodtmax,
# rhodtwall are updated during an event by the function affect below.
dim = len(y0)
dimW = len(sigma_list1)


def f_jl(du, u, p, t):
    # the drift
    y = [float(u[l]) for l in range(dim)]
    args = [float(p[l]) for l in range(n_p)]
    res = gradient(float(t), y, args)
    for l in range(dim):
        du[l] = float(res[l])


def g_jl(du, u, p, t):
    # the diffusion
    y = [float(u[l]) for l in range(dim)]
    args = [float(p[l]) for l in range(n_p)]
    G = diffusion_np(float(t), y, args)
    for ll in range(dim):
        for k in range(dimW):
            du[ll, k] = float(G[ll, k])


# %%
# **The event**
#
# There are n_pairs + n possible contacts: one for each ordered pair of
# discs (same order as *pairs* and *rhodtmax*), and one for each disc with
# the wall.
#
# - *condition* fills *out* with the penetration of each contact. It is
#   negative if there is no contact, and positive if there is a contact.
#
#   The solver checks it after every step, and if one
#   of them changed sign, it finds the exact time of the crossing.
#
# - *affect* is called by the solver only when it detected an event, with the
#   contacts whose penetration changed sign.
#   The event also fires when a disc *leaves* a contact (crossing from
#   above). Then the speed of approach is negative, and nothing is stored.
#
# Each pair of discs has two entries, (i, j) and (j, i). Both fire at the
# same time.
#
# All impacts are also collected in the list *impacts*, so the hysteresis
# plots below can use exactly the values the solver used.
impacts = []    # entries: (time, contact index, stored impact speed)


def get_xv(u):
    # Positions and velocities of the centers of the discs, as (n, 2) arrays.
    # Order of the state: x, z, q, ux, uz, u, each n entries long.
    x = np.array([[float(u[i]), float(u[n + i])] for i in range(n)])
    v = np.array([[float(u[3*n + i]), float(u[4*n + i])] for i in range(n)])
    return x, v


def condition(out, u, t, integrator):
    # the array out has one entry for every event (here: disc_i collides with
    # disc_j, or disc_i collides with the boundary)
    # out[k] > 0 means contact k is active (penetration), <= 0 means no contact
    # The solver compares each entry of out to the entry of the previous step
    # to detect zero crossings = event has happened.
    # Then the solver fill in idx, with len(idx) = len(out), like this:
    # idx[k] = 0 no event has happened for contact k
    # idx[k] = 1 event has happened for contact k: crossing was from negative
    # to positive
    # idx[k] = -1 event has happened for contact k: crossing was from positive
    # to negative
    # The solver determines the exact time the event has happened. This is
    # important here: the speed of approach is read at exactly that time.
    x, _ = get_xv(u)
    r = float(integrator.p[2])      # r0
    RWp = float(integrator.p[3])    # RW
    # look at disc_i colliding with disc_j.
    for k, (i, j) in enumerate(pairs):
        out[k] = 2.*r - np.linalg.norm(x[i] - x[j])
    # look at disc_i colliding with the boundary.
    for i in range(n):
        out[n_pairs + i] = np.linalg.norm(x[i]) + r - RWp


# %%
def event_indices(idx):
    # returns a list of 0-based (Python style) indices of all contacts which
    # fired / an empty list if no contact took place)
    # It is called by affect only.
    return [k for k in range(len(idx)) if bool(idx[k])]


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

    x, v = get_xv(integrator.u)
    for k in event_indices(idx):
        if k < n_pairs:
            # disc i hits disc j
            i, j = pairs[k]
            # unit vector from the center of disc j to the center of disc i
            e = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
            rhodt = -np.dot(v[i] - v[j], e)     # speed of approach, > 0
            slot = i_rhomax + k
        else:
            # disc i hits the wall
            i = k - n_pairs
            e = x[i] / np.linalg.norm(x[i])     # outward radial unit vector
            rhodt = np.dot(v[i], e)             # speed into the wall, > 0
            slot = i_rhowall + i

        # Only store when entering the contact, not when leaving it.
        if rhodt > 0.:
            wert = max(rhodt, v_min)
            integrator.p[slot] = wert           # 0-based index from Python
            impacts.append((float(integrator.t), k, wert))


# %%
# **Create Events**
#
# This function tells the solver that events may happen.
#
# - *condition* is described above
# - *affect* is described above
# - ``n_pairs + n`` gives the number of possible events.
# - ``save_positions=(False, False)`` means the solver does not
#   save extra points at the events, so the solution contains exactly the
#   points given by *saveat*.
cb = de.VectorContinuousCallback(condition, affect, n_pairs + n,
                                 save_positions=(False, False))

# %%
# Better to convert :math:`u_0` and the parameters to Julia vectors.
u0 = jl.convert(jl.Vector[jl.Float64], [float(v) for v in y0])
# integrator.p contains exactly the values of pL_vals. Its last
# n_pairs + n entries (rhodtmax and rhodtwall) are overwritten by the
# affect function defined above.
p_jl = jl.convert(jl.Vector[jl.Float64], [float(v) for v in pL_vals])
tspan = (0., float(intervall))

# %%
# By default SDEProblem assumes diagonal noise, that is each state variable
# has its own independent Wiener process.
#
# If the noise is not diagonal, it must be told so.
# Here the noise is non-diagonal, (6n x 3n).
proto = jl.zeros(dim, dimW)

prob = de.SDEProblem(f_jl, g_jl, u0, tspan, p_jl, noise_rate_prototype=proto)

sol = de.solve(prob,
               de.LambaEM(),
               callback=cb,
               saveat=times,
               abstol=1.e-4,
               reltol=1.e-4,
               maxiters=10**8,
               dtmax=max_step,
               save_noise=True
               )

print('return code:', sol.retcode)
times = np.array(sol.t)
resultat = np.array([[float(sol.u[k][ll]) for ll in range(dim)]
                     for k in range(len(sol.u))])
print(resultat.shape)
print(f'{len(impacts)} impacts were recorded')

# %%
# Plot the random excitations.
#
# Thinking about how Brownian Motion originated historically:
# molecules striking a pollen,
# it becomes understandable that dW is an impulse. Formally
# :math:`dW = \xi(t)dt`,
# where :math:`\xi(t)` is a random force (white noise).
#
# The dashed curves :math:`\varphi(t) = \sigma \sqrt{2 t \ln(\ln(t))}` come
# from the
# law of the iterated logarithm. They only bound the paths for
# :math:`t \rightarrow \infty`; on this short interval the paths may well
# cross them.
W_t = np.array([float(tt) for tt in sol.W.t])
W = np.array([[float(w[k]) for k in range(dimW)] for w in sol.W.u])

sig = np.array(sigma_list1)
J_cum = W * sig  # cumulative random impulse σ·W(t)
dJ = np.diff(J_cum, axis=0)  # impulse applied in each solver step

Jx = J_cum[:, 0:2*n:2]  # cumulative impulse in N.x direction on disc i
Jz = J_cum[:, 1:2*n:2]  # cumulative impulse in N.z direction on disc i
JT = J_cum[:, 2*n:3*n]  # cumulative angular impulse about N.y on disc i

fig, axes = plt.subplots(6, 1, sharex=True, figsize=(8, 12),
                         layout='constrained')
for i in range(n):
    axes[0].plot(W_t, Jx[:, i], label=f'disc {i}')
    axes[1].plot(W_t, Jz[:, i])
    axes[2].plot(W_t, JT[:, i])
axes[0].set_ylabel('∫FR_x dt (N s)')
axes[1].set_ylabel('∫FR_z dt (N s)')
axes[2].set_ylabel('∫TR dt (N m s)')
axes[0].set_title(
    'Cumulative random impulses applied by the SDE solver\n'
    r'$\varphi(t)$ is the Brownian envelope for $t \rightarrow \infty$'
)
axes[0].legend()

axes[3].plot(W_t[1:], dJ[:, 0])
axes[3].set_title('Impulses on the first disc in x-direction')
axes[4].plot(W_t[1:], dJ[:, 1])
axes[4].set_title('Impulses on the first disc in z-direction')
axes[5].plot(W_t[1:], dJ[:, 2*n])
axes[5].set_title('Angular impulses on the first disc about the y-axis')
_ = axes[-1].set_xlabel('time (sec)')

XX = np.linspace(np.exp(1), W_t[-1], 1000)
phi = sigmaF1 * np.sqrt(2 * XX * np.log(np.log(XX)))
axes[0].plot(XX, phi, 'k--',
             label=r'$φ(t) = \sigma_F \sqrt{2 t \ln(\ln(t))}$',
             lw=0.75)
axes[0].plot(XX, -phi, 'k--', lw=0.75)
axes[0].legend()
axes[1].plot(XX, phi, 'k--',
             label=r'$φ(t) = \sigma_F \sqrt{2 t \ln(\ln(t))}$',
             lw=0.75)
axes[1].plot(XX, -phi, 'k--', lw=0.75)
axes[1].legend()

phi = sigmaT1 * np.sqrt(2 * XX * np.log(np.log(XX)))
axes[2].plot(XX, phi, 'k--',
             label=r'$φ(t) = \sigma_T \sqrt{2 t \ln(\ln(t))}$',
             lw=0.75)
axes[2].plot(XX, -phi, 'k--', lw=0.75)
_ = axes[2].legend()

# %%
# Plot some generalized coordinates and speeds.
#
# Theoretically:
#
# - forces, modeled as white noise :math:`\xi(t)` act on the bodies, so
# - the speeds should be continuous but not differentiable,
#   Brownian motion :math:`W(t)`.
# - the paths should be :math:`\in C^{1}`
#
# The plots at least do not seem to contradict completely.
N2 = 500     # about this many points are plotted
N1 = max(1, int(resultat.shape[0] / N2))
times1 = times[::N1]
resultat1 = resultat[::N1]

bezeichnung = [str(i) for i in qL]

fig, ax = plt.subplots(2, 1, figsize=(8, 6), layout='constrained')
for i in range(0, 3*n, 2):
    ax[0].plot(times1, resultat1[:, i], label=bezeichnung[i])
ax[0].set_title('Generalized coordinates')
ax[-1].set_xlabel('time (sec)')
ax[0].set_ylabel('[m] / [rad]')
ax[0].legend()

for i in range(3*n, 6*n, 2):
    ax[1].plot(times1, resultat1[:, i], label=bezeichnung[i])
ax[1].set_ylabel('[m/sec] / [rad/sec]')
ax[1].set_title('Generalized velocities')
_ = ax[1].legend()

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
#
# All impacts as an array with columns: time, contact index, impact speed.

# %%
# Recall: impacts is a list of length = number of impacts, where each element
# is  [time, contact_index, impact_speed]. If there are no impacts,
# it is an empty array.

# Show all plots below each other
# sphinx_gallery_multi_image_block = "single"
imp = np.array(impacts) if len(impacts) > 0 else np.empty((0, 3))

# positions and velocities of all centers, shape (schritte, n)
xs = resultat[:, 0:n]
zs = resultat[:, n:2*n]
vxs = resultat[:, 3*n:4*n]
vzs = resultat[:, 4*n:5*n]


def impact_speed_series(k):
    # Returns, for every saved time, the impact speed of the most recent
    # impact of contact k (NaN before the first impact).

    # sel contains all rows of imp corresponding to contact k
    sel = imp[imp[:, 1] == k]
    if sel.shape[0] == 0:
        return np.full(len(times), np.nan)
    # sorts the rows by increasing time
    sel = sel[np.argsort(sel[:, 0])]

    # len(idx) = len(times). Say, idx[l] = j means that at time t = times[l],
    # j + 1 times event k has occurred before or at time t.
    # j = -1 means no event k has happened at or before time t.
    idx = np.searchsorted(sel[:, 0], times, side='right') - 1

    # np.clip(idx, 0, None) = idx [l] if idx[l] >= 0, else 0,
    # for l in range(len(idx))
    # For any time t = times[l], speeds[l] gives the impact speed of the
    # most recent impact of contact k at or before time t.
    # Except for times before the first impact, the speed of the first impact
    # is used, which is wrong.
    speeds = sel[np.clip(idx, 0, None), 2]
    # This wrong speed is replaced by NaN for times before the first impact.
    speeds[idx < 0] = np.nan
    return speeds


def annotate_impacts(ax, rho, kraft, mask):
    # Writes the time of each impact at the tip of its hysteresis loop
    # (the point of maximum contact force of this impact).

    # At the beginning of every contact the penetration and the force are both
    # zero, so labels placed there would all lie on top of one another at the
    # origin. The tips of the loops are at different places, so the labels can
    # be read there.

    # Find where each contact starts and ends.
    # mask[i] is True if the disc is in contact at time t = times[i]
    # starts: first index of each contact
    # ends:   last index of each contact (still inside the contact)
    starts = []
    ends = []
    for i in range(len(mask)):
        in_contact_now = mask[i]
        # Before the first time / after the last time are counted
        # as "no contact".
        in_contact_before = mask[i - 1] if i > 0 else False
        in_contact_after = mask[i + 1] if i < len(mask) - 1 else False

        # Contact now, but not one step earlier: a contact starts here.
        if in_contact_now and not in_contact_before:
            starts.append(i)
        # Contact now, but not one step later: a contact ends here.
        if in_contact_now and not in_contact_after:
            ends.append(i)

    for s, e in list(zip(starts, ends)):
        # index of the maximum force during this contact
        m = s + np.nanargmax(kraft[s:e+1])
        # the label gives the time when the impact started
        ax.text(rho[m], kraft[m], f' {times[s]:.2f}', color="black",
                fontsize=9, va='bottom')


# Collisions of disc_l1 with the wall.
for l1 in range(n):
    pos = np.column_stack((xs[:, l1], zs[:, l1]))
    vel = np.column_stack((vxs[:, l1], vzs[:, l1]))
    dist = np.linalg.norm(pos, axis=1)
    rho = dist + r01 - RW1                  # penetration into the wall
    mask = rho >= 0.
    if not mask.any():
        continue

    richtung = -pos / dist[:, None]          # inward normal of the wall
    rhodt = np.sum(vel * richtung, axis=1)   # < 0 while moving into the wall
    speed = impact_speed_series(n_pairs + l1)
    rho_c = np.clip(rho, 0., None)
    kraft = k0W1 * rho_c**1.5 * (1. + 1.5 * (1 - ctau1) *
                                 (-rhodt / np.abs(speed)))

    # NaN outside of the contacts, so separate impacts are not connected
    rho_plot = np.where(mask, rho, np.nan)
    kraft_plot = np.where(mask, kraft, np.nan)
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    ax.plot(rho_plot, kraft_plot)
    ax.set_xlabel('penetration depth (m)')
    ax.set_ylabel('contact force (N)')
    ax.set_title(f'hysteresis curves of successive impacts of disc_{l1}'
                 f' with the wall, \n ctau = {ctau1}, '
                 f'mu = {mu1}, muW = {muW1}')
    annotate_impacts(ax, rho_plot, kraft_plot, mask)


# Collisions of disc_l1 with disc_l2, for l1 < l2 only, the other one is the
# same curve.
for k, (l1, l2) in enumerate(pairs):
    if l1 >= l2:
        continue
    d = (np.column_stack((xs[:, l1], zs[:, l1])) -
         np.column_stack((xs[:, l2], zs[:, l2])))
    dv = (np.column_stack((vxs[:, l1], vzs[:, l1])) -
          np.column_stack((vxs[:, l2], vzs[:, l2])))
    dist = np.linalg.norm(d, axis=1)
    rho = (2.*r01 - dist) / 2.               # same definition as in HC_disc
    mask = rho >= 0.

    if not mask.any():
        continue

    e = d / dist[:, None]
    rhodt = np.sum(dv * e, axis=1)           # < 0 while approaching
    speed = impact_speed_series(k)
    rho_c = np.clip(rho, 0., None)
    kraft = k01 * rho_c**1.5 * (1. + 1.5 * (1 - ctau1) *
                                (-rhodt / np.abs(speed)))

    rho_plot = np.where(mask, rho, np.nan)
    kraft_plot = np.where(mask, kraft, np.nan)

    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    ax.plot(rho_plot, kraft_plot, color='red')
    ax.set_xlabel('penetration depth (m)')
    ax.set_ylabel('contact force (N)')
    ax.set_title(f'hysteresis curves of successive impacts of disc_{l1} '
                 f'with disc_{l2} \n'
                 f' ctau = {ctau1}, mu = {mu1}, muW = {muW1}')
    annotate_impacts(ax, rho_plot, kraft_plot, mask)

# %%
# Plot the energies of the system.
#
# As expected, when the spring energy increases steeply = strong impact, the
# kinetic energy drops.
kin_np = np.array([kin_lam(*resultat[i, :], *pL2_vals)
                   for i in range(resultat.shape[0])])
spring_np = np.array([spring_lam(*resultat[i, :], *pL2_vals)
                      for i in range(resultat.shape[0])])

fig, ax = plt.subplots(figsize=(8, 3), layout='constrained')
for i, j in zip((kin_np, spring_np), ('kinetic energy', 'spring energy')):
    ax.plot(times, i, label=j)
ax.set_xlabel('time (sec)')
ax.set_ylabel('Energy (Nm)')
ax.set_title(f'Energies of the system with {n} discs, with ctau = {ctau1}, '
             f'mu = {mu1} and muW = {muW1}')
_ = ax.legend()

# %%
# Animation
# ---------

fps = 10

sol_vals = interp1d(times, resultat, axis=0)

coordinates = Dmc_list[0].pos_from(P0).to_matrix(N)
for point in Dmc_list[1:] + Po_list:
    coordinates = coordinates.row_join(point.pos_from(P0).to_matrix(N))

coords_lam = sm.lambdify(qL + pL, coordinates, cse=True)

# This is to assign colors of 'plasma' to the discs.
Test = mp.colors.Normalize(0, n)
Farbe = mp.cm.ScalarMappable(Test, cmap='plasma')
farben = [Farbe.to_rgba(ll) for ll in range(n)]    # color of the discs

fig, ax = plt.subplots(figsize=(8, 8))

# Plot the circular wall
theta = np.linspace(0., 2.*np.pi, 200)
aa = RW1 * np.sin(theta)
bb = RW1 * np.cos(theta)
ax.plot(aa, bb, linewidth=2)

LINE1 = []    # the discs
LINE2 = []    # the observers
LINE3 = []    # the traces of the centers

for i in range(n):
    # picking the 'right' radius of the discs I do by trial and error.
    # I did not try to get a formula
    line1, = ax.plot([], [], 'o', markersize=400.0/RW1)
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
                 f' ctau = {ctau1}, mu = {mu1}, muW = {muW1}', fontsize=12)

    coords = coords_lam(*sol_vals(t), *pL_vals)
    idx = np.searchsorted(frames, t)
    for i in range(n):
        LINE1[i].set_data([coords[0, i]], [coords[2, i]])
        LINE1[i].set_color(farben[i])
        LINE2[i].set_data([coords[0, i + n]], [coords[2, i + n]])
        LINE3[i].set_data(x_values[: idx, i],
                          z_values[: idx, i])
        LINE3[i].set_color(farben[i])


# Draw the first frame, so even a static view of the figure shows the discs.
update(frames[0])

ani = animation.FuncAnimation(fig, update, frames=frames, interval=1000/fps)

# The number of hysteresis plots depends on how many collisions took place,
# so the animation figure has no fixed number. -1 = the last figure created.
# sphinx_gallery_thumbnail_number = -1
plt.show()
