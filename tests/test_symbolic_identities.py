"""Symbolic (SymPy) verification of the algebraic identities of the saddle point and Gaussian fluctuations.

Each test checks one identity exactly, as a polynomial/trigonometric identity, with
no numerical evaluation.  The same checks, with printed output, are in
``notebooks/06_verificacao_simbolica.ipynb``.  Each identity is named after the
quantity it checks.
"""

from __future__ import annotations

import sympy as sp

J, h, Om, z = sp.symbols("J h Omega z", positive=True)
tA, tB, th = sp.symbols("theta_A theta_B theta", real=True)
sA, cA, sB, cB = sp.sin(tA), sp.cos(tA), sp.sin(tB), sp.cos(tB)
s, c = sp.sin(th), sp.cos(th)

# ---------------------------------------------------------------------------
# Section 3.1: classical energy, saddle-point equations, Hessian
# ---------------------------------------------------------------------------

eps_cl = z * J / 2 * cA * cB - h / 2 * (cA + cB) - Om / 2 * (sA + sB)  # classical energy per site
alpha_A = -z * J * cA * cB + h * cA + Om * sA  # diagonal Hessian coupling
alpha_B = -z * J * cA * cB + h * cB + Om * sB
K = J * sA * sB


def test_saddle_point_equations_are_the_stationarity_conditions():
    """+2 d(eps)/d(theta_A) = s_A (h - zJ c_B) - Omega c_A  (saddle-point equations).

    Note: the factor is +2, not -2."""
    assert sp.simplify(2 * sp.diff(eps_cl, tA) - (sA * (h - z * J * cB) - Om * cA)) == 0
    assert sp.simplify(2 * sp.diff(eps_cl, tB) - (sB * (h - z * J * cA) - Om * cB)) == 0


def test_hessian_matches_fluctuation_couplings():
    """Hessian of eps_cl = (1/2) [[alpha_A, zK], [zK, alpha_B]]  (Hessian of the classical energy)."""
    H = sp.hessian(eps_cl, (tA, tB))
    target = sp.Rational(1, 2) * sp.Matrix([[alpha_A, z * K], [z * K, alpha_B]])
    assert sp.simplify(H - target) == sp.zeros(2, 2)


def test_alpha_equals_omega_over_sine_on_the_saddle():
    """On a stationary point, alpha_A = Omega / s_A."""
    saddle_A = sA * (h - z * J * cB) - Om * cA  # = 0 on the saddle
    # s_A alpha_A - Omega = c_A * (saddle equation), hence vanishes on the saddle
    assert sp.simplify(sA * alpha_A - Om - cA * saddle_A) == 0


# ---------------------------------------------------------------------------
# Section 3.1.1: exact solution at h = 0
# ---------------------------------------------------------------------------

eps_AF = -z * J / 2 * c**2 - Om * s  # energy on the Neel branch, theta_B = pi - theta_A


def test_neel_energy_is_the_two_angle_energy_with_theta_B_equal_pi_minus_theta_A():
    assert sp.simplify(eps_cl.subs({h: 0, tB: sp.pi - tA}).subs(tA, th) - eps_AF) == 0


def test_h0_stationarity_and_curvature():
    """d eps/d theta = cos(theta)(zJ sin(theta) - Omega); curvature zJ(1-s^2) on the canted
    state and Omega - zJ on the polarized one  (h = 0 solution)."""
    d1 = sp.diff(eps_AF, th)
    assert sp.simplify(d1 - c * (z * J * s - Om)) == 0
    d2 = sp.diff(eps_AF, th, 2)
    s0 = sp.symbols("s0", positive=True)
    canted = d2.subs({sp.sin(th): s0, sp.cos(th) ** 2: 1 - s0**2}).subs(Om, z * J * s0)
    assert sp.simplify(sp.expand_trig(canted) - z * J * (1 - s0**2)) == 0
    assert sp.simplify(d2.subs(th, sp.pi / 2) - (Om - z * J)) == 0


# ---------------------------------------------------------------------------
# Section 3.1.2: uniform solution and instability line
# ---------------------------------------------------------------------------


def test_antisymmetric_hessian_eigenvalue_and_instability_line():
    """lambda_- = (1/2)(-zJ + h c + Omega s) on the uniform solution (antisymmetric Hessian eigenvalue); solving
    s(h - zJc) = Omega c and hc + Omega s = zJ gives h_c = zJ c (1+s^2), Omega_c = zJ s^3."""
    H = sp.hessian(eps_cl, (tA, tB)).subs({tA: th, tB: th})
    lam_minus = (sp.Matrix([1, -1]).T * H * sp.Matrix([1, -1]))[0] / 2
    assert sp.simplify(lam_minus - sp.Rational(1, 2) * (-z * J + h * c + Om * s)) == 0
    hh, OO = sp.symbols("h_c Omega_c")
    sol = sp.solve([s * (hh - z * J * c) - OO * c, hh * c + OO * s - z * J], [hh, OO], dict=True)[0]
    assert sp.simplify(sol[hh] - z * J * c * (1 + s**2)) == 0
    assert sp.simplify(sol[OO] - z * J * s**3) == 0


# ---------------------------------------------------------------------------
# Section 3.2: quadratic expansion of the classical Hamiltonian
# ---------------------------------------------------------------------------

xi, yi, xj, yj = sp.symbols("x_i y_i x_j y_j", real=True)
lam = sp.symbols("lambda")  # bookkeeping parameter: x -> lam x, y -> lam y


def n_vec(theta, x, y):
    """Fluctuation vector: unit vector near n0 = (sin theta, 0, cos theta) to second order."""
    n0 = sp.Matrix([sp.sin(theta), 0, sp.cos(theta)])
    e_th = sp.Matrix([sp.cos(theta), 0, -sp.sin(theta)])
    e_ph = sp.Matrix([0, 1, 0])
    return n0 + lam * x * e_th + lam * y * e_ph - lam**2 * (x**2 + y**2) / 2 * n0


def order(expr, k):
    return sp.simplify(sp.expand(expr).coeff(lam, k))


def test_fluctuation_vector_is_unit_to_second_order():
    n = n_vec(tA, xi, yi)
    norm2 = sp.expand((n.T * n)[0])
    assert sp.simplify(norm2.coeff(lam, 0) - 1) == 0
    assert sp.simplify(norm2.coeff(lam, 1)) == 0
    assert sp.simplify(norm2.coeff(lam, 2)) == 0


def test_second_order_bond_and_field_terms():
    """Second-order bond and field terms of the quadratic expansion."""
    nA, nB = n_vec(tA, xi, yi), n_vec(tB, xj, yj)
    bond = J * nA[2] * nB[2]
    bond2 = J * (sA * sB * xi * xj - (xi**2 + yi**2) / 2 * cA * cB - (xj**2 + yj**2) / 2 * cA * cB)
    assert order(bond, 2) - sp.simplify(bond2) == 0 or sp.simplify(order(bond, 2) - bond2) == 0
    assert sp.simplify(order(-h * nA[2], 2) - h * cA / 2 * (xi**2 + yi**2)) == 0
    assert sp.simplify(order(-Om * nA[0], 2) - Om * sA / 2 * (xi**2 + yi**2)) == 0


def test_first_order_terms_vanish_on_the_saddle_and_quadratic_form_has_alpha_K():
    """Per site of A with z bonds: linear terms sum to the saddle equation; quadratic
    terms give (alpha_A/2)(x^2+y^2) and K x_i x_j per bond  (quadratic Hamiltonian)."""
    nA, nB = n_vec(tA, xi, yi), n_vec(tB, xj, yj)
    per_site = z * J * nA[2] * nB[2] - h * nA[2] - Om * nA[0]  # z bonds attached to site i (j fixed at n0_B)
    lin = order(per_site, 1).subs({xj: 0, yj: 0})
    saddle_A = sA * (h - z * J * cB) - Om * cA  # saddle-point equation
    assert sp.simplify(lin - xi * saddle_A) == 0
    quad = order(per_site, 2).subs({xj: 0, yj: 0})
    assert sp.simplify(quad - alpha_A / 2 * (xi**2 + yi**2)) == 0
    cross = sp.expand(order(J * nA[2] * nB[2], 2)).coeff(xi).coeff(xj)
    assert sp.simplify(cross - K) == 0


# ---------------------------------------------------------------------------
# Section 3.2.4: characteristic equation and spectrum
# ---------------------------------------------------------------------------

aA, aB, KK, g = sp.symbols("alpha_A alpha_B K gamma", positive=True)
w2 = sp.symbols("w2")


def test_characteristic_equation_and_branches():
    """det(omega^2 - 4 M) with M = [[aA^2, aA K g],[aB K g*, aB^2]] gives the characteristic equation,
    whose roots are the branches omega_pm (|gamma| = g real here without loss of generality)."""
    M = 4 * sp.Matrix([[aA**2, aA * KK * g], [aB * KK * g, aB**2]])
    poly = sp.expand((w2 * sp.eye(2) - M).det())
    target = w2**2 - 4 * (aA**2 + aB**2) * w2 + 16 * aA**2 * aB**2 - 16 * aA * aB * KK**2 * g**2
    assert sp.simplify(poly - target) == 0
    roots = sp.solve(poly, w2)
    disc = sp.sqrt((aA**2 - aB**2) ** 2 + 4 * aA * aB * KK**2 * g**2)
    expected = {2 * (aA**2 + aB**2) + 2 * disc, 2 * (aA**2 + aB**2) - 2 * disc}
    assert all(any(sp.simplify(r - e) == 0 for e in expected) for r in roots)


def test_h0_reduction_gap_and_dirac_point():
    """On the h = 0 saddle alpha = zJ, K = J s^2: omega_pm = 2J sqrt(z (z pm s^2 |gamma|)),
    gap 2 sqrt((zJ)^2 - Omega^2) at Gamma, 2zJ at K."""
    s0 = sp.symbols("s0", positive=True)
    alpha = sp.simplify((z * J * (1 - s0**2) + Om * s0).subs(Om, z * J * s0))  # = zJ
    assert sp.simplify(alpha - z * J) == 0
    Kh = J * s0**2
    wpm = [sp.sqrt(2 * (2 * alpha**2) + sign * 2 * sp.sqrt(4 * alpha**2 * Kh**2 * g**2)) for sign in (1, -1)]
    closed = [2 * J * sp.sqrt(z * (z + sign * s0**2 * g)) for sign in (1, -1)]
    for a, b in zip(wpm, closed):
        assert sp.simplify(a**2 - b**2) == 0
    gap = closed[1].subs(g, z)  # |gamma_Gamma| = z = 3
    assert sp.simplify(gap**2 - 4 * ((z * J) ** 2 - (z * J * s0) ** 2)) == 0
    assert sp.simplify(closed[0].subs(g, 0) - 2 * z * J) == 0


def test_low_energy_expansion_velocity():
    """|gamma_k|^2 = 9 - (9/2) a^2 k^2 + O(k^4) for the three deltas; omega_-^2 = Delta^2 + v^2 k^2
    with v = 3 J a s."""
    a, kx, ky = sp.symbols("a k_x k_y", real=True)
    deltas = [a * sp.Matrix([0, 1]), a * sp.Matrix([sp.sqrt(3) / 2, -sp.Rational(1, 2)]),
              a * sp.Matrix([-sp.sqrt(3) / 2, -sp.Rational(1, 2)])]
    k = sp.Matrix([kx, ky])
    gamma = sum(sp.exp(sp.I * (k.T * d)[0]) for d in deltas)
    g2 = sp.expand(sp.simplify(gamma * sp.conjugate(gamma)))
    eps = sp.symbols("epsilon")
    g2_series = sp.series(g2.subs({kx: eps * kx, ky: eps * ky}), eps, 0, 3).removeO()
    assert sp.simplify(g2_series.coeff(eps, 0) - 9) == 0
    assert sp.simplify(g2_series.coeff(eps, 2) + sp.Rational(9, 2) * a**2 * (kx**2 + ky**2)) == 0
    # omega_-^2 = 4 zJ (zJ - J s^2 |gamma|), with |gamma| = 3 - (3/4) a^2 k^2 and z = 3
    s0, kk = sp.symbols("s0 k", positive=True)
    gabs = 3 - sp.Rational(3, 4) * a**2 * kk**2
    wm2 = sp.expand(4 * 3 * J * (3 * J - J * s0**2 * gabs))
    assert sp.simplify(wm2 - (36 * J**2 * (1 - s0**2) + (3 * J * a * s0) ** 2 * kk**2)) == 0


# ---------------------------------------------------------------------------
# Section 3.4: stability domain of the one-loop background
# ---------------------------------------------------------------------------


def test_stability_domain_s_max():
    """zJ c^2 + Omega s >= zJ s^2 (worst case |gamma| = z)  <=>  s <= s_max  (Eq. (3.42a))."""
    s0 = sp.symbols("s0", positive=True)
    quad = 2 * z * J * s0**2 - Om * s0 - z * J
    smax = (Om + sp.sqrt(Om**2 + 8 * (z * J) ** 2)) / (4 * z * J)
    assert sp.simplify(quad.subs(s0, smax)) == 0
    assert sp.simplify(smax.subs(Om, 0) - 1 / sp.sqrt(2)) == 0
    assert sp.simplify(smax.subs(Om, z * J) - 1) == 0
    assert sp.simplify(quad.subs(s0, Om / (z * J)) - (Om**2 / (z * J) - z * J)) == 0


# ---------------------------------------------------------------------------
# Coherent states: Berry overlap, sublattice rotation, Trotter couplings, oscillator
# ---------------------------------------------------------------------------

sx = sp.Matrix([[0, 1], [1, 0]])
sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
sz = sp.Matrix([[1, 0], [0, -1]])


def test_coherent_state_expectation_and_berry_overlap():
    """<n|sigma|n> = n  and  <n|d_tau n> = -(i/2) phi_dot cos(theta)  (expectation value and Berry overlap)."""
    theta, phi, dtheta, dphi = sp.symbols("theta phi thetadot phidot", real=True)
    up = sp.Matrix([1, 0])
    ket = ((-sp.I * phi * sz / 2).exp() * (-sp.I * theta * sy / 2).exp()) * up
    bra = ket.H
    n = [sp.simplify((bra * m * ket)[0]) for m in (sx, sy, sz)]
    target = [sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi), sp.cos(theta)]
    assert all(sp.simplify(a - b) == 0 for a, b in zip(n, target))
    dket = ket.diff(theta) * dtheta + ket.diff(phi) * dphi  # d/dtau by the chain rule
    overlap = sp.simplify((bra * dket)[0])
    assert sp.simplify(overlap + sp.I / 2 * dphi * sp.cos(theta)) == 0


def test_sublattice_rotation_identities():
    """U = i sigma^x: U sigma^z U^+ = -sigma^z, U sigma^x U^+ = sigma^x  (sublattice rotation)."""
    U = sp.I * sx
    assert U * U.H == sp.eye(2)
    assert U * sz * U.H == -sz
    assert U * sx * U.H == sx
    assert sx * sz * sx == -sz


def test_trotter_matrix_elements_and_temporal_coupling():
    """<s'|e^{a sigma^x}|s> = cosh a (s'=s), sinh a (s'=-s); Lambda e^{+-K} identities give
    K_tau = (1/2) ln coth a and Lambda^2 = (1/2) sinh 2a; single spin: Z_M = 2 cosh(M a)."""
    a = sp.symbols("a", positive=True)
    E = sp.cosh(a) * sp.eye(2) + sp.sinh(a) * sx
    diff = E - (a * sx).exp()
    assert all(sp.simplify(entry.rewrite(sp.exp)) == 0 for entry in diff)
    Kt = sp.Rational(1, 2) * sp.log(sp.coth(a))
    Lam = sp.sqrt(sp.sinh(2 * a) / 2)
    def zero(expr):
        return sp.simplify(sp.expand(expr.rewrite(sp.exp), power_exp=True)) == 0

    assert zero(Lam**2 * sp.exp(2 * Kt) - sp.cosh(a) ** 2)
    assert zero(Lam**2 * sp.exp(-2 * Kt) - sp.sinh(a) ** 2)
    # (2 Lambda cosh K)^2 = e^{2a} and (2 Lambda sinh K)^2 = e^{-2a}; both factors are
    # positive, so 2 Lambda cosh K = e^{a}, 2 Lambda sinh K = e^{-a} and the single-spin
    # chain gives Z_M = e^{Ma} + e^{-Ma} = 2 cosh(M a) for every M.
    assert zero((2 * Lam * sp.cosh(Kt)) ** 2 - sp.exp(2 * a))
    assert zero((2 * Lam * sp.sinh(Kt)) ** 2 - sp.exp(-2 * a))
    M = sp.symbols("M", positive=True, integer=True)
    assert zero(sp.exp(a) ** M + sp.exp(-a) ** M - 2 * sp.cosh(M * a))
    # derivatives used by the energy estimator of the QMC
    assert sp.simplify(sp.diff(sp.log(Lam), a) - sp.coth(2 * a)) == 0
    assert sp.simplify(sp.diff(Kt, a) + 1 / sp.sinh(2 * a)) == 0


def test_harmonic_oscillator_free_energy():
    """-T ln sum_n e^{-(n+1/2) w/T} = w/2 + T ln(1 - e^{-w/T})."""
    w, T = sp.symbols("omega T", positive=True)
    n = sp.symbols("n", integer=True, nonnegative=True)
    q = sp.symbols("q", positive=True)
    geometric = sp.summation(q**n, (n, 0, sp.oo))  # Piecewise: 1/(1-q) for q < 1
    assert sp.simplify(geometric.args[0][0] - 1 / (1 - q)) == 0 and geometric.args[0][1] == (sp.Abs(q) < 1)
    Z = sp.exp(-w / (2 * T)) / (1 - sp.exp(-w / T))
    f = -T * sp.expand_log(sp.log(Z), force=True)
    assert sp.simplify(f - (w / 2 + T * sp.log(1 - sp.exp(-w / T)))) == 0


# ---------------------------------------------------------------------------
# Section 3.2.5: Euclidean kernel per (k, omega_n) and its determinant
# ---------------------------------------------------------------------------


def test_euclidean_kernel_determinant_factorizes_into_the_two_branches():
    """With Phi = (x_A, y_A, x_B, y_B) and the Berry term giving the antisymmetric
    off-diagonal +-omega_n/2, 16 det K(k, omega_n) = (omega_n^2 + omega_+^2)(omega_n^2 + omega_-^2)
    with the omega_pm^2 of the Gaussian dispersion."""
    wn = sp.symbols("omega_n", real=True)
    Kmat = sp.Matrix([
        [aA, wn / 2, KK * g, 0],
        [-wn / 2, aA, 0, 0],
        [KK * g, 0, aB, wn / 2],
        [0, 0, -wn / 2, aB],
    ])
    det16 = sp.expand(16 * Kmat.det())
    disc = sp.sqrt((aA**2 - aB**2) ** 2 + 4 * aA * aB * KK**2 * g**2)
    wp2 = 2 * (aA**2 + aB**2) + 2 * disc
    wm2 = 2 * (aA**2 + aB**2) - 2 * disc
    assert sp.simplify(det16 - sp.expand((wn**2 + wp2) * (wn**2 + wm2))) == 0
    # the zeros in -omega_n^2 are the roots of the characteristic polynomial
    char = det16.subs(wn**2, -w2)
    target = w2**2 - 4 * (aA**2 + aB**2) * w2 + 16 * aA**2 * aB**2 - 16 * aA * aB * KK**2 * g**2
    assert sp.simplify(sp.expand(char) - target) == 0
