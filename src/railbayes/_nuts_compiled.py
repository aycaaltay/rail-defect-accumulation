"""
Compiled NUTS for the two-parameter BDA-U posterior.

The same algorithm as the NumPy implementation in bdau.py (paper Algorithm 3,
dual-averaging step size, mass matrix estimated during warm-up), written with
scalar arithmetic so that numba can compile it to machine code. It is used
automatically when numba is installed and is many times faster.

Everything is expressed in z, the whitened coordinates:
    theta = m0 + l00 * z0
    phi   = m1 + l10 * z0 + l11 * z1
with `tr = (m0, m1, l00, l10, l11)`; `pr = (sum Y, L, alpha, beta, v1, v2)`.
"""

import math

import numpy as np
from numba import njit

_MAX_ENERGY_ERROR = 1000.0
_INF = math.inf


@njit(cache=True)
def log_posterior(theta, phi, Y, t, sum_y, L, alpha, beta, v1, v2):
    """log pi(theta, phi | Y) of Eq. 29 and its gradient; (-inf, 0, 0) when not finite."""
    if not (theta < 300.0) or not (abs(phi) < 700.0):
        return -_INF, 0.0, 0.0
    lam = math.exp(theta)
    if phi >= 0.0:
        e = math.log1p(math.exp(-phi))
        log_q, log_1mq = -e, -phi - e
    else:
        e = math.log1p(math.exp(phi))
        log_q, log_1mq = phi - e, -e
    q, omq = math.exp(log_q), math.exp(log_1mq)

    # a_i = t_i + (1-q) a_{i-1} is the expected backlog per unit rate; g_i = q a_i (Eq. 24)
    a = da = 0.0
    s_ylog = s_g = s_dg = s_ydg = 0.0
    for i in range(len(Y)):
        da = -a + omq * da
        a = t[i] + omq * a
        g = q * a
        dg = a + q * da
        s_g += g
        s_dg += dg
        if Y[i] > 0:
            if g <= 0.0:
                return -_INF, 0.0, 0.0
            s_ylog += Y[i] * math.log(g)
            s_ydg += Y[i] * dg / g

    logp = (sum_y * theta + s_ylog - lam * L * s_g
            + alpha * theta - beta * lam + v1 * log_q + v2 * log_1mq)
    d_theta = sum_y - lam * L * s_g + alpha - beta * lam
    d_phi = (s_ydg - lam * L * s_dg) * q * omq + v1 * omq - v2 * q
    if not (math.isfinite(logp) and math.isfinite(d_theta) and math.isfinite(d_phi)):
        return -_INF, 0.0, 0.0
    return logp, d_theta, d_phi


@njit(cache=True)
def _target(z0, z1, tr, Y, t, pr):
    lp, g0, g1 = log_posterior(tr[0] + tr[2] * z0, tr[1] + tr[3] * z0 + tr[4] * z1,
                               Y, t, pr[0], pr[1], pr[2], pr[3], pr[4], pr[5])
    return lp, tr[2] * g0 + tr[3] * g1, tr[4] * g1


@njit(cache=True)
def _leapfrog(z0, z1, r0, r1, g0, g1, eps, tr, Y, t, pr):
    r0 += 0.5 * eps * g0
    r1 += 0.5 * eps * g1
    z0 += eps * r0
    z1 += eps * r1
    lp, g0, g1 = _target(z0, z1, tr, Y, t, pr)
    r0 += 0.5 * eps * g0
    r1 += 0.5 * eps * g1
    return z0, z1, r0, r1, g0, g1, lp


@njit(cache=True)
def _build_tree(z0, z1, r0, r1, g0, g1, log_u, direction, depth, eps, joint0, tr, Y, t, pr):
    """
    Returns: left end (z0, z1, r0, r1, g0, g1), right end (same six), candidate
    (z0, z1, g0, g1, logp), number of slice-valid states, continue flag,
    sum of acceptance probabilities, number of leapfrog steps, divergence flag.
    """
    if depth == 0:
        a0, a1, b0, b1, c0, c1, lp = _leapfrog(z0, z1, r0, r1, g0, g1, direction * eps, tr, Y, t, pr)
        joint = lp - 0.5 * (b0 * b0 + b1 * b1)
        if joint != joint:
            joint = -_INF
        valid = 1 if log_u <= joint else 0
        ok = log_u < joint + _MAX_ENERGY_ERROR
        diff = joint - joint0
        acc = 1.0 if diff >= 0.0 else math.exp(diff)
        return (a0, a1, b0, b1, c0, c1, a0, a1, b0, b1, c0, c1, a0, a1, c0, c1, lp,
                valid, ok, acc, 1, not ok)

    (zm0, zm1, rm0, rm1, gm0, gm1, zp0, zp1, rp0, rp1, gp0, gp1,
     zc0, zc1, gc0, gc1, lpc, n, ok, acc, n_acc, div) = _build_tree(
        z0, z1, r0, r1, g0, g1, log_u, direction, depth - 1, eps, joint0, tr, Y, t, pr)
    if ok:
        if direction < 0.0:
            (zm0, zm1, rm0, rm1, gm0, gm1, _a, _b, _c, _d, _e, _f,
             y0, y1, h0, h1, lp2, n2, ok2, acc2, n_acc2, div2) = _build_tree(
                zm0, zm1, rm0, rm1, gm0, gm1, log_u, direction, depth - 1, eps, joint0, tr, Y, t, pr)
        else:
            (_a, _b, _c, _d, _e, _f, zp0, zp1, rp0, rp1, gp0, gp1,
             y0, y1, h0, h1, lp2, n2, ok2, acc2, n_acc2, div2) = _build_tree(
                zp0, zp1, rp0, rp1, gp0, gp1, log_u, direction, depth - 1, eps, joint0, tr, Y, t, pr)
        if n + n2 > 0 and np.random.random() < n2 / (n + n2):
            zc0, zc1, gc0, gc1, lpc = y0, y1, h0, h1, lp2
        s0, s1 = zp0 - zm0, zp1 - zm1
        ok = ok2 and (s0 * rm0 + s1 * rm1 >= 0.0) and (s0 * rp0 + s1 * rp1 >= 0.0)   # no U-turn (Eq. 34)
        n += n2
        acc += acc2
        n_acc += n_acc2
        div = div or div2
    return (zm0, zm1, rm0, rm1, gm0, gm1, zp0, zp1, rp0, rp1, gp0, gp1,
            zc0, zc1, gc0, gc1, lpc, n, ok, acc, n_acc, div)


@njit(cache=True)
def _nuts_step(z0, z1, lp, g0, g1, eps, max_depth, tr, Y, t, pr):
    r0, r1 = np.random.standard_normal(), np.random.standard_normal()
    joint0 = lp - 0.5 * (r0 * r0 + r1 * r1)
    log_u = joint0 - np.random.exponential(1.0)              # slice variable (Eq. 33)
    zm0, zm1, rm0, rm1, gm0, gm1 = z0, z1, r0, r1, g0, g1
    zp0, zp1, rp0, rp1, gp0, gp1 = z0, z1, r0, r1, g0, g1
    n, depth, ok, diverged = 1, 0, True, False
    acc, n_acc = 0.0, 0
    while ok and depth < max_depth:
        if np.random.random() < 0.5:
            (zm0, zm1, rm0, rm1, gm0, gm1, _a, _b, _c, _d, _e, _f,
             y0, y1, h0, h1, lp2, n2, ok2, a, na, div) = _build_tree(
                zm0, zm1, rm0, rm1, gm0, gm1, log_u, -1.0, depth, eps, joint0, tr, Y, t, pr)
        else:
            (_a, _b, _c, _d, _e, _f, zp0, zp1, rp0, rp1, gp0, gp1,
             y0, y1, h0, h1, lp2, n2, ok2, a, na, div) = _build_tree(
                zp0, zp1, rp0, rp1, gp0, gp1, log_u, 1.0, depth, eps, joint0, tr, Y, t, pr)
        if ok2 and np.random.random() < min(1.0, n2 / n):
            z0, z1, g0, g1, lp = y0, y1, h0, h1, lp2
        n += n2
        s0, s1 = zp0 - zm0, zp1 - zm1
        ok = ok2 and (s0 * rm0 + s1 * rm1 >= 0.0) and (s0 * rp0 + s1 * rp1 >= 0.0)
        acc += a
        n_acc += na
        diverged = diverged or div
        depth += 1
    return z0, z1, lp, g0, g1, acc / max(n_acc, 1), depth, diverged


@njit(cache=True)
def _energy_change(z0, z1, lp, g0, g1, r0, r1, eps, tr, Y, t, pr):
    _a, _b, b0, b1, _c, _d, lp1 = _leapfrog(z0, z1, r0, r1, g0, g1, eps, tr, Y, t, pr)
    d = lp1 - 0.5 * (b0 * b0 + b1 * b1) - (lp - 0.5 * (r0 * r0 + r1 * r1))
    return d if d == d else -_INF


@njit(cache=True)
def _reasonable_step_size(z0, z1, lp, g0, g1, tr, Y, t, pr):
    """Hoffman & Gelman, Algorithm 4: the acceptance of one step crosses 0.5."""
    eps = 1.0
    r0, r1 = np.random.standard_normal(), np.random.standard_normal()
    delta = _energy_change(z0, z1, lp, g0, g1, r0, r1, eps, tr, Y, t, pr)
    for _ in range(60):                                      # back off from non-finite regions
        if delta > -_INF:
            break
        eps *= 0.5
        delta = _energy_change(z0, z1, lp, g0, g1, r0, r1, eps, tr, Y, t, pr)
    a = 1.0 if delta > math.log(0.5) else -1.0
    for _ in range(60):
        if not (a * delta > -a * math.log(2.0)):
            break
        eps *= 2.0 ** a
        delta = _energy_change(z0, z1, lp, g0, g1, r0, r1, eps, tr, Y, t, pr)
    return eps


@njit(cache=True)
def nuts_chain(Y, t, sum_y, L, alpha, beta, v1, v2, theta0, phi0,
               num_iterations, num_warmup, target_accept, max_depth, seed):
    """
    One chain. Returns (draws of (theta, phi) for every iteration, final step
    size, mean tree depth after warm-up, number of divergences after warm-up,
    status), where status is 0 on success and 1 if the start is not finite.
    """
    np.random.seed(seed)
    out = np.empty((num_iterations, 2))
    pr = (sum_y, L, alpha, beta, v1, v2)
    tr = (0.0, 0.0, 1.0, 0.0, 1.0)
    z0, z1 = theta0, phi0
    lp, g0, g1 = _target(z0, z1, tr, Y, t, pr)
    if lp == -_INF:
        return out, 0.0, 0.0, 0, 1

    w1, w2 = int(0.25 * num_warmup), int(0.75 * num_warmup)
    adapt_metric = num_warmup >= 40
    eps = _reasonable_step_size(z0, z1, lp, g0, g1, tr, Y, t, pr)
    mu, h_bar, log_eps_bar, k = math.log(10.0 * eps), 0.0, math.log(eps), 0
    window_start = 0
    depth_sum, n_div = 0, 0

    for it in range(num_iterations):
        z0, z1, lp, g0, g1, accept, depth, diverged = _nuts_step(z0, z1, lp, g0, g1, eps, max_depth, tr, Y, t, pr)
        x0 = tr[0] + tr[2] * z0
        x1 = tr[1] + tr[3] * z0 + tr[4] * z1
        out[it, 0], out[it, 1] = x0, x1
        if it < num_warmup:
            # dual averaging (Hoffman & Gelman, Algorithm 6)
            k += 1
            w = 1.0 / (k + 10.0)
            h_bar = (1.0 - w) * h_bar + w * (target_accept - accept)
            log_eps = mu - math.sqrt(k) / 0.05 * h_bar
            eta = float(k) ** -0.75
            log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar
            eps = math.exp(min(log_eps, 50.0))
            if adapt_metric and (it + 1 == w1 or it + 1 == w2):
                # re-estimate the mass matrix from this window's draws
                start = window_start + (it + 1 - window_start) // 2 if it + 1 == w1 else window_start
                n = it + 1 - start
                m0 = m1 = 0.0
                for j in range(start, it + 1):
                    m0 += out[j, 0]
                    m1 += out[j, 1]
                m0 /= n
                m1 /= n
                c00 = c01 = c11 = 0.0
                for j in range(start, it + 1):
                    d0, d1 = out[j, 0] - m0, out[j, 1] - m1
                    c00 += d0 * d0
                    c01 += d0 * d1
                    c11 += d1 * d1
                shrink, ridge = n / (n + 5.0), 1e-3 * 5.0 / (n + 5.0)
                c00 = c00 / (n - 1) * shrink + ridge
                c01 = c01 / (n - 1) * shrink
                c11 = c11 / (n - 1) * shrink + ridge
                l00 = math.sqrt(c00)
                l10 = c01 / l00
                rest = c11 - l10 * l10
                if rest <= 0.0:
                    l10, rest = 0.0, c11
                l11 = math.sqrt(rest)
                tr = (m0, m1, l00, l10, l11)
                z0 = (x0 - m0) / l00
                z1 = (x1 - m1 - l10 * z0) / l11
                lp, g0, g1 = _target(z0, z1, tr, Y, t, pr)
                eps = _reasonable_step_size(z0, z1, lp, g0, g1, tr, Y, t, pr)
                mu, h_bar, log_eps_bar, k = math.log(10.0 * eps), 0.0, math.log(eps), 0
                window_start = it + 1
            if it + 1 == num_warmup:
                eps = math.exp(log_eps_bar)
        else:
            depth_sum += depth
            if diverged:
                n_div += 1
    kept = num_iterations - num_warmup
    return out, eps, (depth_sum / kept if kept > 0 else 0.0), n_div, 0
