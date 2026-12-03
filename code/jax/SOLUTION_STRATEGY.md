# Solution strategy for the JAX Blinder–Weiss lifecycle solver

> This document describes the direct-collocation path solver. The independent
> backward Bellman solver and feedback policies are documented in
> [`BELLMAN_STRATEGY.md`](BELLMAN_STRATEGY.md).

## Purpose and scope

This note explains the direct-collocation strategy implemented in
[`blinder_weiss/`](blinder_weiss/) and the first two Marimo notebooks in
[`notebooks/`](notebooks/). It is written for an economics graduate student
who is familiar with dynamic optimization but may not yet have used direct
collocation, nonlinear-programming solvers, or JAX.

The code solves a **deterministic open-loop lifecycle path** for given initial
assets and human capital. It does not solve for the full feedback value
function \(V(A,K,t)\). That distinction is important:

- an HJB method approximates a policy at every point in a state-space grid;
- the present method chooses one optimal state-and-control trajectory from the
  specified initial condition.

The central numerical idea is to transcribe the continuous-time control
problem into one constrained nonlinear program (NLP). JAX differentiates that
finite-dimensional NLP automatically, and a standard constrained optimizer
solves it. This avoids a high-dimensional value-function grid and avoids the
unstable forward/backward iteration of a shooting method. It does **not** make
time discretization disappear, so independent ODE integration and mesh
convergence remain essential parts of the solution.

## 1. Economic problem

### 1.1 States and controls

The economic states are

- \(A(t)\): financial assets;
- \(K(t)>0\): human capital.

The original controls are

- \(c(t)>0\): consumption;
- \(h(t)\in[0,1]\): time spent working or training;
- \(x(t)\in[0,1]\): the share of active time allocated to human-capital
  investment.

Leisure is \(1-h(t)\). When \(x=0\), all active time produces current labor
income. When \(x=1\), all active time is used for schooling or training.

### 1.2 Objective

The implemented objective is

\[
\max_{c,h,x}
\int_0^T e^{-\rho t}
\left[U(c(t))+V(1-h(t))\right]dt
+e^{-\rho T}B(A(T)).
\]

The utility components use the power parameterization

\[
u(z;p)=\frac{z^p}{p}, \qquad p\ne 0.
\]

This corresponds to CRRA \(\sigma=1-p\). The benchmark sets \(p=-1\), so
\(\sigma=2\), \(u(z)=-1/z\), and \(u'(z)=z^{-2}\). Separate weights and power
parameters are available for consumption, leisure, and the terminal bequest.
The bequest is discounted consistently by \(e^{-\rho T}\).

### 1.3 Dynamics

Assets and human capital evolve according to

\[
\dot A(t)=rA(t)+K(t)h(t)g(x(t))-c(t),
\]

\[
\dot K(t)=\left(a x(t)h(t)-\delta\right)K(t).
\]

The earnings–training tradeoff is

\[
g(x)=1.25-\left(sx+0.5\right)^2,
\qquad s=\sqrt{1.25}-0.5.
\]

Equivalently,

\[
g(x)=1-sx-s^2x^2.
\]

It satisfies \(g(0)=1\), \(g(1)=0\), and \(g''(x)<0\). More investment raises
human-capital growth but reduces current earnings.

The constraints are

\[
A(t)\ge \underline A,\qquad c(t)>0,\qquad
0\le h(t)\le 1,\qquad 0\le x(t)\le 1.
\]

The benchmark uses \(\underline A=0\). Initial assets and human capital are
fixed. Terminal assets and human capital are free, except that terminal assets
are kept slightly positive because the benchmark's negative-power bequest is
undefined at zero.

### 1.4 Benchmark calibration

The default numerical benchmark is defined in
[`model.py`](blinder_weiss/model.py):

| Parameter | Value | Interpretation |
|---|---:|---|
| \(T\) | 70 | Lifecycle horizon |
| \(A(0)\) | 5 | Initial assets |
| \(K(0)\) | 1 | Human-capital normalization |
| \(\rho\) | 0.03 | Subjective discount rate |
| \(r\) | 0.05 | Financial return |
| \(\delta\) | 0.05 | Human-capital depreciation |
| \(a\) | 0.22 | Human-capital productivity |
| CRRA coefficients | 2 | Consumption, leisure, and bequest curvature |

This is a numerical benchmark, not an empirical estimate reported by Blinder
and Weiss. It was selected to generate a well-scaled lifecycle with schooling,
on-the-job training, pure work, and retirement. In particular, the legacy
value \(a=1\) permits maximum net human-capital growth of \(1-\delta=0.95\).
Over a 70-period horizon that introduces a scale proportional to
\(e^{0.95\times70}\), which is an extreme numerical stress case rather than a
reasonable annual calibration.

## 2. Transformations that remove troublesome boundaries

Two variable transformations are central to the implementation.

### 2.1 Log human capital

Define

\[
y(t)=\log K(t).
\]

Then

\[
\dot y(t)=a x(t)h(t)-\delta.
\]

The optimizer therefore works with \((A,y)\), while reported human capital is
recovered as \(K=e^y\). This has three benefits:

1. \(K\) is positive by construction;
2. multiplicative human-capital growth becomes an additive state equation;
3. large differences in the scale of \(K\) are compressed.

The broad numerical bounds \(-80\le y\le80\) are guards against overflow, not
economic restrictions expected to bind in the benchmark.

### 2.2 Training time instead of the investment share

At retirement, \(h=0\), so the original investment share \(x\) has no economic
meaning. Numerically, trying to recover or optimize \(x\) at \(h=0\) creates a
division-by-zero boundary. The code instead defines training time

\[
q(t)=h(t)x(t).
\]

The original control restrictions are exactly equivalent to

\[
0\le q(t)\le h(t)\le1.
\]

The human-capital equation becomes especially simple:

\[
\dot y(t)=a q(t)-\delta.
\]

For positive hours, \(x=q/h\). Substituting this into current earnings gives
the perspective of \(g\):

\[
h g(q/h)
=h-sq-s^2\frac{q^2}{h}.
\]

On the feasible cone \(0\le q\le h\), the term \(q^2/h\) converges to zero as
\((h,q)\to(0,0)\). The code evaluates the retirement point with an explicit
safe branch, so it never divides by zero. The NLP optimizes \((c,h,q)\)
directly. The displayed investment share is recovered only after optimization,
using \(x=0\) when hours are numerically zero.

This transformation is more than a coding convenience. It gives retirement
the unique representation \((h,q)=(0,0)\), preserves the original feasible
set, and avoids clipping an economically meaningful control inside functions
that must remain differentiable.

## 3. From optimal control to a nonlinear program

### 3.1 Direct transcription

Choose \(N\) time intervals of equal length

\[
\Delta t=T/N,
\qquad t_i=i\Delta t,
\qquad i=0,\ldots,N.
\]

At each node the NLP includes

\[
z_i=(A_i,y_i),
\qquad u_i=(c_i,h_i,q_i).
\]

The flat decision vector is

\[
Z=(z_0,\ldots,z_N,u_0,\ldots,u_N).
\]

There are \(5(N+1)\) decision variables. With the default \(N=24\), the NLP
has 125 variables, 50 equality constraints, 25 training-time inequalities,
24 midpoint asset inequalities, and box bounds.

The states are decision variables rather than outputs of a forward simulation.
The dynamic equations enter as equality constraints. This is the defining
feature of direct transcription and is why it is usually more robust than
shooting when terminal conditions, state constraints, or multiple lifecycle
regimes are present.

### 3.2 Hermite–Simpson collocation

Write the transformed dynamics as

\[
\dot z=f(z,u).
\]

For interval \([t_i,t_{i+1}]\), first evaluate

\[
f_i=f(z_i,u_i),\qquad f_{i+1}=f(z_{i+1},u_{i+1}).
\]

Hermite–Simpson constructs the midpoint state

\[
z_{i+1/2}
=\frac{z_i+z_{i+1}}{2}
+\frac{\Delta t}{8}\left(f_i-f_{i+1}\right)
\]

and uses the linearly interpolated midpoint control

\[
u_{i+1/2}=\frac{u_i+u_{i+1}}{2}.
\]

The interval defect is

\[
d_i=z_{i+1}-z_i
-\frac{\Delta t}{6}
\left[f_i+4f(z_{i+1/2},u_{i+1/2})+f_{i+1}\right].
\]

The NLP imposes \(d_i=0\) for every interval. For sufficiently smooth
solutions, Hermite–Simpson is a fourth-order accurate collocation method. It
usually attains much better accuracy than a first-order time-stepping scheme
with relatively few nodes.

The implementation also retains a trapezoid option,

\[
z_{i+1}-z_i
-\frac{\Delta t}{2}(f_i+f_{i+1})=0,
\]

mainly for comparison and debugging.

### 3.3 Objective quadrature

Let the discounted flow payoff be

\[
L_i=e^{-\rho t_i}\left[U(c_i)+V(1-h_i)\right].
\]

For Hermite–Simpson, the integral is approximated by Simpson quadrature:

\[
\int_0^T L(t)dt
\approx \sum_{i=0}^{N-1}
\frac{\Delta t}{6}
\left(L_i+4L_{i+1/2}+L_{i+1}\right).
\]

The discounted terminal bequest is then added. Since SciPy minimizes, the code
passes the optimizer

\[
F(Z)=-\frac{1}{T}J(Z).
\]

Multiplication by \(-1/T\) changes neither the optimizer nor the economic
problem; it simply puts the objective on a more convenient numerical scale.

### 3.4 Boundary and path constraints

Box bounds impose node-level restrictions on assets, consumption, hours,
training time, and log human capital. The nonlinear inequality

\[
h_i-q_i\ge0
\]

enforces \(q_i\le h_i\).

Enforcing \(A_i\ge0\) only at nodes is not sufficient for Hermite–Simpson. The
cubic state interpolant can dip below zero between two nonnegative endpoints.
The implementation therefore also imposes

\[
A_{i+1/2}\ge \underline A
\]

at every collocation midpoint. This detail is essential when the optimal path
contains a borrowing-limit arc. Without it, a solver may report a feasible NLP
whose implied continuous asset path violates the economic state constraint
between nodes.

The path constraint is still enforced at finitely many collocation points, not
at every real-valued time. The independent dense integration and mesh study
described below quantify the remaining between-point error.

### 3.5 Scaling

Constrained optimizers compare derivatives and residuals across equations. If
one state is naturally of order \(10^5\) and another is of order one, an
unscaled residual norm can be misleading and the quadratic subproblem can be
ill-conditioned.

The code divides asset defects by a benchmark asset scale and leaves the
log-human-capital defect on its natural order-one scale. It also divides the
objective by \(T\). These transformations do not alter the feasible set or
optimizer; they improve the conditioning of the numerical problem.

### 3.6 Initial guess and coarse-to-fine warm starts

The initial guess uses constant assets, fixed hours, and a small fixed
investment share. Log human capital follows its implied linear path, and
consumption is chosen node by node so that asset growth is zero. This guess is
positive and exactly feasible for the trapezoid dynamics. It is also a useful
starting point for Hermite–Simpson even though it need not satisfy those
higher-order defects exactly.

For a mesh sequence, a converged coarse solution is linearly interpolated onto
the next mesh. Warm starts help the optimizer remain near the same local
solution and reduce the work needed on finer meshes. They do not establish
global optimality.

## 4. What JAX contributes

### 4.1 Automatic differentiation

The discretized objective and constraints are compositions of elementary
operations: addition, multiplication, powers, exponentials, reshaping, and
stacking. JAX records this computational graph and applies the chain rule to
it. The implementation uses

- `jax.grad` for the scalar objective gradient \(\nabla F(Z)\);
- `jax.jacrev` for constraint Jacobians;
- `jax.vmap` to evaluate the same dynamic equation at all time nodes;
- `jax.jit` to compile repeatedly evaluated functions.

Automatic differentiation is different from symbolic differentiation and
from finite differences. It evaluates derivatives of the actual implemented
function to floating-point accuracy, without selecting a perturbation size.
This removes the cancellation and step-size tradeoffs of finite-difference
Jacobians.

However, JAX differentiates the **discretized NLP**, not the unknown exact
continuous-time solution. A perfectly accurate gradient cannot repair an
inadequate time mesh or an omitted path constraint.

### 4.2 Reverse-mode differentiation

For a scalar objective with many decision variables, reverse-mode automatic
differentiation computes the full gradient at a cost comparable to a small
multiple of evaluating the objective. `jax.grad` is therefore well suited to
this problem. `jax.jacrev` applies the same reverse-mode machinery to each
constraint output to form the Jacobian required by SciPy.

### 4.3 Compilation and the NumPy bridge

The first evaluation of a jitted function includes compilation. Subsequent
evaluations reuse machine code specialized to the array shapes and closed-over
parameters. The solver deliberately triggers compilation before entering
SciPy so compilation time is not mistaken for a slow optimizer iteration.

SciPy calls ordinary Python functions with NumPy arrays. Thin wrappers convert
those arrays to JAX arrays, call the compiled JAX function, and convert the
result back to NumPy. Thus JAX supplies the derivatives while SciPy or IPOPT
manages the nonlinear-programming algorithm.

### 4.4 Why 64-bit arithmetic is enabled

JAX often defaults to 32-bit floating-point arithmetic. A relative precision
near \(10^{-7}\) is not enough when an optimizer is asked to distinguish
constraint residuals around \(10^{-9}\) over a 70-period horizon. The package
enables `jax_enable_x64` before constructing model arrays. The resulting
double-precision arithmetic is important for feasibility, multiplier, and KKT
diagnostics.

### 4.5 Differentiability choices in the model

The box bounds give nonnegative hours and training. SLSQP can still try
\(q>h\) while it enforces the training inequality. Near retirement, dividing
these two roundoff-sized numbers can make the derivatives of earnings very
large. On that side the collocation dynamics use the tangent
\((q-h)g'(1)\). It agrees in value and first derivatives with \(h g(q/h)\)
at positive \(q=h\). Feasible controls use the original earnings perspective.
At the vertex \((0,0)\) the perspective is continuous and the implementation
selects the pure-work supporting plane.

## 5. Nonlinear optimization theory

### 5.1 Generic NLP form

After transcription, the problem has the form

\[
\min_Z F(Z)
\]

subject to

\[
C(Z)=0,\qquad G(Z)\ge0,\qquad \ell\le Z\le u.
\]

Here \(C\) contains the initial conditions and collocation defects. \(G\)
contains the training-time and midpoint-asset slacks. The box bounds contain
the remaining pointwise restrictions.

The NLP is generally nonconvex, and the earnings perspective has a corner
at retirement. The diagnostics assess local first-order conditions for the
discretized path. Global optimality requires a separate argument.

### 5.2 Sequential quadratic programming and SLSQP

The default optimizer is SLSQP, a sequential quadratic programming method. At
an iterate \(Z_k\), SQP approximately:

1. forms a quadratic model of the Lagrangian;
2. linearizes the equality and active inequality constraints;
3. solves the resulting constrained quadratic subproblem for a step;
4. uses a line search and merit function to balance objective improvement and
   feasibility;
5. updates a quasi-Newton approximation to the Lagrangian Hessian.

JAX supplies the objective gradient and constraint Jacobians. SLSQP builds the
second-order approximation internally, so the code does not provide a Hessian.

The default objective tolerance is `1e-11`. A warm restart from the first
successful result resets SLSQP's quasi-Newton approximation. A replacement
must succeed, meet discrete feasibility, and have a minimized objective
at most `1e-10` above the incumbent's. Against a feasible incumbent, the restart
must also preserve or improve its KKT residual. A lower objective permits a
higher residual within the acceptance threshold of `1e-4`.

#### Benchmark restart trace

At revision `5827fb1` the CPU run used the original default `ftol=1e-9`.
Every candidate below returned optimizer success. The objective is negative
lifetime utility divided by 70. Feasibility is the largest scaled equality,
inequality or box violation. Each KKT column gives the maximum absolute
projected derivative, variable, zero-based node and model year. The second
calculation fits sign-constrained active multipliers at the same vector.

| 24-interval start | Candidate | Objective | Feasibility | SciPy KKT, variable [node], year | Rebuilt KKT, variable [node], year | Active bounds at SciPy maximum |
|---|---|---:|---:|---|---|---|
| Standalone | Original | 1.421343143261 | 2.02e-11 | 3.68e-3, h[23], 67.08 | 3.09e-3, h[23], 67.08 | h free, q lower |
| Standalone | Restart | 1.421343066101 | 1.84e-10 | 5.81e-4, h[21], 61.25 | 6.92e-7, A[19], 55.42 | h and q lower, h−q active |
| 8 → 12 → 24 | Original | 1.421343161370 | 1.53e-11 | 3.55e-3, h[22], 64.17 | 2.68e-3, h[22], 64.17 | h free, q lower |
| 8 → 12 → 24 | Restart | 1.421343094623 | 2.60e-13 | 1.04e2, h[24], 70.00 | 1.49e-3, c[24], 70.00 | h and q lower, h−q active |

The reconstructed asset and consumption maxima are on free variables.
The sign convention is \(\nabla f-J^T\lambda\), with rows ordered as
equalities, training slacks and midpoint asset slacks. All four reported
inequality multiplier vectors were nonnegative. Their largest absolute
multiplier–slack product was `1.41e-13`. Lower bounds admit positive
Lagrangian derivatives and upper bounds admit negative ones.

The old rule retained both restarts. On the warm restart terminal
\(h=5.92\times10^{-18}\) and \(q=1.44\times10^{-15}\) gave \(q/h=243\).
The terminal training multiplier was 98.26 and the terminal asset-defect
Jacobian had an entry of magnitude 1,012. The returned multipliers greatly
overstated the residual. Even the same-vector fit exceeded `1e-4`, while
the standalone restart passed with fitted multipliers. Tightening the original
solver alone gave `2.79e-7` on the standalone 24-interval solve, but worsened
the warm 12-interval residual from `2.32e-5` to `6.30e-2` on restart.
With the corrected dynamics and defaults, the warm 24-interval restart took
the SciPy residual from `1.94e-3` to `1.03e-6`.

### 5.3 Other backends

The solver also exposes:

- `trust-constr`, SciPy's trust-region constrained method;
- `ipopt`, an interior-point method accessed through `cyipopt`.

IPOPT is designed for large sparse NLPs. The code passes conservative local
sparsity patterns for dynamic and path constraints. The current JAX wrapper
still constructs a dense Jacobian before extracting those sparse entries, so
very large meshes would benefit from a future block-local Jacobian
implementation. At the benchmark sizes, the default dense SLSQP route is
simple and reliable.

### 5.4 KKT conditions

For the minimization problem, use the sign convention

\[
\mathcal L(Z,\lambda,\mu)
=F(Z)-\lambda'C(Z)-\mu'G(Z),
\qquad \mu\ge0.
\]

At a regular local solution, the Karush–Kuhn–Tucker conditions include:

**Primal feasibility**

\[
C(Z)=0,\qquad G(Z)\ge0,
\qquad \ell\le Z\le u.
\]

**Dual feasibility**

\[
\mu\ge0,
\]

together with correctly signed multipliers on active box bounds.

**Complementary slackness**

\[
\mu_jG_j(Z)=0.
\]

**Stationarity**

\[
\nabla_Z\mathcal L=0
\]

for interior variables, with one-sided conditions at bounds.

For example, at a lower bound a positive Lagrangian derivative is consistent
with optimality: moving in the only feasible direction would increase the
minimized objective. A negative derivative is a violation because increasing
the variable would be an improving feasible direction. The diagnostic
therefore projects the Lagrangian gradient as follows:

- interior: retain the derivative;
- lower bound: retain only its negative part;
- upper bound: retain only its positive part.

The reported KKT residual takes the maximum of the projected stationarity
error, inequality dual-sign error and complementarity errors, including the
implied box multipliers. SLSQP's multipliers come from its final quadratic
subproblem. If these fail the check or are unavailable, bounded least squares
fits equality multipliers and nonnegative multipliers on all active inequalities
and box normals. The activity tolerance is `1e-6`. Fitting the full gradient
accounts for dependent normals when hours, training time and their difference
all vanish. The diagnostic evaluates the resulting certificate at the original
decision vector and keeps the smaller verified residual.

This residual is calculated for the scaled NLP actually sent to the optimizer.
Its numerical threshold should therefore be interpreted together with the
scaling conventions described above, not as an unscaled welfare derivative.

A small dynamic defect is not a substitute for this stationarity check. A
candidate can be nearly feasible yet still admit a large feasible improvement
in utility.

## 6. Validation beyond optimizer success

The implementation intentionally distinguishes `optimizer_success` from an
economically and numerically accepted path.

### 6.1 Feasibility checks

The solver recomputes the scaled initial-condition and dynamic residuals,
the training and midpoint asset slacks, and violations of every box bound.

The remaining pointwise restrictions are supplied as explicit optimizer box
bounds. The result object and diagnostics report the economically important
minima, including assets, consumption, and leisure.

The default maximum constraint tolerance is \(10^{-7}\).

### 6.2 Projected KKT check

The diagnostic requires a projected KKT residual no larger than \(10^{-4}\).
This is deliberately separate from the optimizer's own success flag because
termination criteria based on objective change can occasionally declare
success before stationarity is satisfactory.

### 6.3 Independent Diffrax integration

Collocation feasibility only says that the chosen polynomial representation
satisfies the discretized equations. As an independent check, the code:

1. linearly interpolates the optimized controls \((c,h,q)\) between nodes;
2. integrates the original transformed ODE with Diffrax's adaptive Tsitouras
   5/4 Runge–Kutta solver;
3. saves the integrated path on a grid ten times denser than the collocation
   mesh;
4. compares the independently integrated states with the NLP states at the
   original nodes;
5. checks the minimum asset value over the denser grid.

With independent integration enabled, acceptance requires

\[
\max_i|A_i^{\mathrm{ODE}}-A_i^{\mathrm{NLP}}|
\le 10^{-3}\max(1,\max_i|A_i|),
\]

\[
\max_i
\frac{|K_i^{\mathrm{ODE}}-K_i^{\mathrm{NLP}}|}
{\max(1,K_i^{\mathrm{NLP}})}
\le10^{-4},
\]

and the dense integrated asset path may fall below the borrowing limit by no
more than \(10^{-4}\) times the asset scale. This last allowance recognizes
that a finite collocation mesh approximates a continuous boundary arc; the
violation should shrink under refinement.

### 6.4 Mesh convergence

The convergence notebook solves a sequence such as

\[
N\in\{8,12,24\}
\]

and compares utility, controls, KKT residuals, and independent integration
errors. A convincing result should show:

- a stable lifecycle regime sequence;
- a stabilizing objective;
- declining independent ODE error;
- declining between-node borrowing-limit error;
- continued feasibility and stationarity.

The benchmark CPU run with `JAX_PLATFORMS=cpu`, `OPENBLAS_NUM_THREADS=1`
and `OMP_NUM_THREADS=1` gave the following warm-start sequence.

| Intervals | Utility | KKT residual | Asset ODE error | Dense minimum assets | Accepted |
|---:|---:|---:|---:|---:|:---:|
| 8 | -99.616399 | 5.19e-9 | 0.06145 | -0.23726 | No |
| 12 | -99.540474 | 2.20e-8 | 0.02895 | -0.06082 | No |
| 24 | -99.494015 | 1.03e-6 | 0.00220 | -6.64e-5 | Yes |
| 48 | -99.488879 | 8.64e-5 | 0.000176 | -8.47e-6 | Yes |
| 96 | -99.488653 | 4.48e-5 | 0.0000484 | -1.07e-6 | Yes |

The 8- and 12-interval paths pass discrete feasibility and stationarity.
Both fail the independent asset-error and borrowing-limit checks.

#### Pilot moment stability

Each entry below pairs log earnings growth with mean hours. Earnings growth
is the difference of the log window means in years 20–25 and 10–15, in that
order. Hours are averaged over years 20–40. `pilot_moments()` linearly
interpolates node outputs and integrates from the exact window endpoints.
The absolute mesh tolerances were 0.01 log points and 0.005 of the time
endowment. Each parameter changed individually from the benchmark.

The 24- and 48-interval paths used standalone starts with default
Hermite–Simpson/SLSQP settings. Each 96-interval solve started from its
interpolated 48-interval solution. Every path received full `diagnose_path()`
checks. Deltas are signed differences and use accepted paths only.

| Productivity, leisure weight | Accepted 24/48/96 | 48-interval moments | 48 minus 24 | 96 minus 48 | 48 minus 48 benchmark |
|---|---|---|---|---|---|
| 0.220, 1.00 | Yes/Yes/Yes | 0.743993, 0.503506 | +0.009798, +0.000310 | +0.001287, −0.000122 | 0, 0 |
| 0.209, 1.00 | Yes/Yes/Yes | 0.955871, 0.498218 | +0.013560, +0.000376 | −0.001565, +0.000121 | +0.211878, −0.005288 |
| 0.231, 1.00 | Yes/Yes/Yes | 0.580194, 0.502152 | +0.050647, −0.000856 | −0.004125, +0.000076 | −0.163799, −0.001355 |
| 0.220, 0.95 | Yes/Yes/Yes | 0.650359, 0.513990 | +0.007001, +0.000499 | −0.000058, +0.000013 | −0.093634, +0.010484 |
| 0.220, 1.05 | No/Yes/Yes | 0.839211, 0.492060 | — | +0.004461, +0.000395 | +0.095218, −0.011446 |

At leisure weight 1.05 the 24-interval path failed only
`independent_asset_floor_shortfall`, measuring 0.007593 against a limit of
0.001564. At leisure weight 0.95 the 48-interval KKT residual of
`9.90e-5` was the closest to the acceptance boundary.

For these single-start paths, 48 was the coarsest tested mesh that met
both moment tolerances across the five points. All four conditional parameter
responses keep their signs under refinement. The smallest hours response,
at productivity 0.231, moves from −0.001355 to −0.001156. The largest
change in an earnings response is 0.005412 log points at that same point.
The tests cover the listed one-at-a-time perturbations.

At the benchmark both standalone and 8 → 12 → 24 → 48 → 96 starts passed on
the three finer meshes. The warm-minus-standalone moment differences were
(−0.000625, +0.000057) at 24, (−0.000402, +0.000040) at 48, and
(−0.000454, +0.000048) at 96. The standalone 96-interval levels were
(0.746013, 0.503336).

#### Comparing local solutions

`solve_lifecycle_multistart()` solves two constant-asset initial guesses
with hours 0.35 and investment shares 0.0 and 0.8. Each candidate receives
full diagnostics. `best_accepted` selects the highest lifetime utility among
the accepted paths and returns `None` if every candidate fails. The starting
labels describe initial guesses. Several guesses can converge to the same
path, and two guesses do not exhaust all possible local optima.

The default for this entry point is 48 Hermite–Simpson intervals and
`scale_slsqp_variables=True`. Internally SLSQP optimizes
`z = decision / scale`. Each scale contains a factor of √N to account for
the order 1/N weight of a node in the mean-utility objective. Wealth and
consumption also use the model's initial wealth and income scales. The chain
rule scales the gradient and Jacobian columns. The objective, constraint rows
and their multipliers retain their units. The solver converts the decision
back to model units, maps retirement controls within 32 float64 epsilons of
zero to the exact vertex, and evaluates the actual returned path. At a
preliminary 48-interval candidate, a change of at most 7.6e-16 in working
and training time restored the vertex derivative. The reconstructed KKT
residual fell from 2.59e-4 to 3.07e-8 with the same objective and maximum
constraint violation.

Both starts passed full diagnostics at all five points on 48 intervals.
Interpolating **each** candidate to 96 intervals and solving again gave
ten accepted paths on the finer mesh. Each row gives the best accepted
48-interval path and compares it with the best accepted 96-interval path.
The gap is the absolute difference in lifetime utility between the two
48-interval candidates.

| Productivity, leisure weight | Utility gap | Selected utility | Log earnings growth | Mean hours | 96 minus 48 growth | 96 minus 48 hours |
|---|---:|---:|---:|---:|---:|---:|
| 0.220, 1.00 | <1e-8 | −99.488879 | 0.743832 | 0.503531 | +0.002138 | −0.000188 |
| 0.209, 1.00 | 0.328062 | −101.924195 | −1.217881 | 0.070534 | −0.001082 | +0.000274 |
| 0.231, 1.00 | <1e-8 | −96.882315 | 0.580215 | 0.502153 | −0.005256 | +0.000193 |
| 0.220, 0.95 | <1e-8 | −96.390434 | 0.650386 | 0.513991 | −0.000513 | +0.000058 |
| 0.220, 1.05 | 1.247369 | −102.543471 | 0.839172 | 0.492064 | +0.004355 | +0.000402 |

At productivity 0.209, the low-training start reached the higher-utility
path. Its utility advantage was 0.327694 at 96 intervals. At leisure
weight 1.05, the high-training start reached the higher-utility path.
The two-start result changes the earlier single-start inference about
lower productivity. Selected mean hours fall from 0.503531 to 0.070534,
and earnings growth falls from 0.743832 to −1.217881.

#### Calibration sweep timing

Each row timed the five parameter points sequentially in a fresh process,
with 48 intervals, full diagnostics and the same four CPU cores on an Intel
Core Ultra 9 275HX. The settings were `JAX_PLATFORMS=cpu`,
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Times include initial
JAX compilation. Iterations include restarts.

| Starts and SLSQP settings | Wall time | Iterations | Accepted candidates |
|---|---:|---:|---:|
| Original single start, unscaled | 43.8 s | 5,193 | 5/5 |
| Low and high training starts, unscaled | 75.8 s | 9,355 | 8/10 |
| Low and high training starts, scaled | 15.6 s | 1,162 | 10/10 |

The unscaled low-training start failed the KKT check at the benchmark
(2.25e-4) and at leisure weight 1.05 (2.43e-4). In the scaled run, the
largest KKT residual on either mesh was below 1e-4.

Diffrax now receives the controls and parameters as array arguments to a
shared vector field. This lets it reuse the compiled integration on a given
mesh. At 24 intervals, changing leisure weight from 0.95 to 1.05 took
0.002 s for the second integration, compared with 0.410 s with a fresh
vector-field closure. Both implementations returned identical sampled assets
and human capital at the two test paths.

In a separate profile of the original 48-interval benchmark, SciPy's CPU
SLSQP routine accounted for 6.7 of 12.2 seconds including full diagnostics.
JAX reported `CUDA_ERROR_NO_DEVICE` through the project's GPU launcher.
The timing comparison measures CPU performance only.

### 6.5 Continuous-time first-order conditions

The diagnostic module also reconstructs current-value costates and evaluates
the familiar Pontryagin conditions. For the Hamiltonian

\[
H=U(c)+V(1-h)
+\mu_A[rA+Khg(x)-c]
+\mu_K[(axh-\delta)K],
\]

the interior control conditions include

\[
U'(c)=\mu_A,
\]

\[
-V'(1-h)+\mu_AKg(x)+\mu_KaxK=0,
\]

\[
hK[\mu_Ag'(x)+a\mu_K]=0.
\]

At control bounds these become one-sided inequalities. They are useful
economic diagnostics, but the asset state constraint adds a multiplier to the
costate system while \(A=\underline A\). The simple reconstructed costate does
not include that state-constraint multiplier. The code therefore excludes the
portion of the path at or before the last borrowing-limit contact from these
continuous-time residuals. The full finite-dimensional KKT diagnostic remains
the primary stationarity check because it includes the active path constraint.

### 6.6 Lifecycle regimes

For presentation, nodes are classified as:

- **schooling:** \(x\) is numerically one;
- **on-the-job training:** \(0<x<1\) with positive hours;
- **pure work:** \(x\) is numerically zero with positive hours;
- **retirement:** hours are numerically zero.

The default accepted path follows

\[
\text{schooling}
\rightarrow\text{on-the-job training}
\rightarrow\text{pure work}
\rightarrow\text{retirement}.
\]

This ordering is an economic plausibility check, not a mathematical
constraint imposed on the optimizer.

## 7. Reading the code

### [`blinder_weiss/model.py`](blinder_weiss/model.py)

This file contains the parameter tuple, utility functions, the earnings
tradeoff, the \((h,q)\) earnings perspective, and the transformed dynamics.
These functions are written with `jax.numpy` so JAX can trace and
differentiate them.

### [`blinder_weiss/transcription.py`](blinder_weiss/transcription.py)

This file defines the flat decision-vector layout, time grid,
Hermite–Simpson midpoint, dynamic defects, quadrature objective, path slacks,
bounds, initial guess, and coarse-to-fine interpolation.

### [`blinder_weiss/solver.py`](blinder_weiss/solver.py)

This file builds jitted objective and constraint functions, obtains JAX
derivatives, wraps them for SciPy, dispatches to SLSQP, trust-constr, or IPOPT,
performs the SLSQP restart, and converts the optimized vector into economically
named paths.

### [`blinder_weiss/diagnostics.py`](blinder_weiss/diagnostics.py)

This file computes projected KKT residuals, continuous-time FOC checks,
Diffrax integration errors, borrowing-limit diagnostics, and regime labels.
It determines whether a one-mesh result passes the implemented acceptance
thresholds.

### [`blinder_weiss/bellman.py`](blinder_weiss/bellman.py)

This file contains the alternative semi-Lagrangian Bellman recursion, exact
constant-control transition, feasible-consumption boundary treatment,
feedback-policy interpolation and simulation, and Bellman diagnostics. It does
not take finite-difference derivatives of the value function. See
[`BELLMAN_STRATEGY.md`](BELLMAN_STRATEGY.md) for its derivation.

### [`notebooks/01_baseline.py`](notebooks/01_baseline.py)

The baseline Marimo notebook exposes the main calibration and numerical
choices, solves one path after the run button is pressed, displays acceptance
metrics, and plots consumption, work, training, human capital, assets, and the
potential wage.

### [`notebooks/02_mesh_convergence.py`](notebooks/02_mesh_convergence.py)

The convergence notebook solves increasing meshes with warm starts and shows
which meshes pass the independent continuous-path validation.

### [`notebooks/03_bellman_policy_functions.py`](notebooks/03_bellman_policy_functions.py)

The Bellman notebook computes the deterministic feedback policies, visualizes
state-dependent policy slices, and compares the resulting benchmark rollout
with the independent direct-collocation path.

### [`tests/`](../../tests/)

The tests verify economic primitives, the control transformation, autodiff
dtypes and finiteness, initial-guess feasibility, numerical solution
feasibility, midpoint borrowing-limit enforcement, KKT quality, and the four
lifecycle regimes.

## 8. Reproducing the benchmark

Enter the project environment and synchronize dependencies:

```bash
devenv shell
uv sync
```

Open the baseline notebook:

```bash
uv run marimo edit code/jax/notebooks/01_baseline.py
```

Open the convergence notebook:

```bash
uv run marimo edit code/jax/notebooks/02_mesh_convergence.py
```

Open the Bellman policy notebook:

```bash
uv run marimo edit code/jax/notebooks/03_bellman_policy_functions.py
```

The reusable Python API can also be called directly:

```python
from blinder_weiss import diagnose_path, solve_lifecycle

result = solve_lifecycle()
diagnostics = diagnose_path(result)

print(diagnostics.accepted_success)
print(diagnostics.regime_sequence)
print(diagnostics.projected_kkt_residual)
```

For calibration callers, the [checked-path example](README.md#consuming-a-checked-path)
branches on full acceptance before computing the pilot moments.

Run the automated checks with:

```bash
uv run pytest
uv run ruff check .
uv run basedpyright code/jax/blinder_weiss tests
uv run marimo check --strict \
  code/jax/notebooks/01_baseline.py \
  code/jax/notebooks/02_mesh_convergence.py \
  code/jax/notebooks/03_bellman_policy_functions.py
```

## 9. How to interpret and extend the result

### What an accepted result establishes

An accepted result establishes that, for the chosen mesh and starting point:

- the optimizer reported success;
- the discretized dynamics and constraints are feasible to tight tolerance;
- the NLP is approximately stationary according to its KKT conditions;
- a separate ODE solver closely reproduces the states;
- the dense validation path respects the borrowing limit to the stated
  numerical tolerance.

The mesh notebook adds evidence that these conclusions are not artifacts of a
particular time grid.

### What it does not establish

An accepted result does not prove:

- global optimality of the nonconvex NLP;
- exact feasibility at every continuous time;
- that the benchmark is the paper's empirical calibration;
- the full feedback policy for arbitrary \((A,K,t)\);
- differentiability of the optimized solution with respect to parameters.

JAX differentiates the objective and constraints with respect to the NLP
variables. The present code does not differentiate *through the optimizer*.
Parameter sensitivities should initially be studied by resolving the problem
under perturbations or continuation, not by assuming that `jax.grad` can be
applied to `solve_lifecycle`.

### Recommended research workflow

1. **Lock down the economic specification.** Verify timing, discounting,
   terminal conditions, units, and the intended parameterization against the
   paper or replication target.
2. **Solve the documented benchmark.** Confirm the expected regimes and all
   acceptance diagnostics.
3. **Run mesh convergence.** Do not treat a coarse feasible NLP as a continuous
   solution.
4. **Use multiple starts.** Perturb the initial control path or use parameter
   continuation to look for competing local optima.
5. **Compare objective levels, not only plots.** Similar-looking paths can have
   meaningfully different welfare, and different paths can be nearly tied.
6. **Perform comparative statics gradually.** Warm-start nearby parameter
   values and re-run all diagnostics at each value.
7. **Increase numerical sophistication only when needed.** Very fine meshes
   may justify block-sparse JAX Jacobians, IPOPT tuning, adaptive mesh
   refinement, or multiple shooting.

If the research question eventually requires policy rules for many initial
states or aggregate uncertainty, direct collocation of one path is no longer
the final object. It can still serve as a high-quality benchmark for an HJB,
dynamic-programming, or heterogeneous-agent implementation.
