"""Small, readable numerical core for the B32-cut production pipeline.

All radii x are r/R200c; profiles are dimensionless, positive shell means.
Pressure is Pe/P200 (P200 is the TOTAL self-similar pressure scale). Electrons
are ne*mu_XGP/(rho_critical*f_b), matching the existing XGPaint convention.
Never interpolate an already cut profile: its zeros are a boundary, not data.
"""
import numpy as np
from scipy.constants import G, c, electron_mass, proton_mass, physical_constants
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

MPC_M = 3.08567758e22
MSUN_KG = 1.98841e30
SIGMA_T = physical_constants['Thomson cross section'][0]
MU_XGP_KG = (electron_mass + proton_mass * 2 / 1.76) / .9
PE_PER_Y_VOLUME = electron_mass*c*c/SIGMA_T/MPC_M  # Pa per Mpc^2/Mpc^3


def scales(mass, radius, fb):
    """Physical mass [Msun], radius [Mpc] -> P200 [Pa], ne_scale [Mpc^-3]."""
    rho200 = np.asarray(mass)*MSUN_KG/(4*np.pi/3*(np.asarray(radius)*MPC_M)**3)
    pressure = G*np.asarray(mass)*MSUN_KG*rho200*fb/(2*np.asarray(radius)*MPC_M)
    electrons = rho200/200*fb/MU_XGP_KG*MPC_M**3
    return pressure, electrons


def volume(edges):
    return 4*np.pi/3*np.diff(np.asarray(edges)**3)


def rebin_density(values, edges, target):
    """Exact volume-conserving coarsening at stored edges; refuse interpolation."""
    index = np.searchsorted(edges, target)
    if np.any(index >= len(edges)) or not np.array_equal(np.asarray(edges)[index], target):
        raise ValueError('Coarse edges must be an exact subset of stored edges')
    # cumsum also handles a requested subrange that does not end at edges[-1].
    cumulative = np.concatenate([np.zeros(np.asarray(values).shape[:-1]+(1,)),
                                 np.cumsum(values*volume(edges), axis=-1)], axis=-1)
    return np.diff(cumulative[..., index], axis=-1)/volume(target)


def mean_scatter(values, weights):
    """Inclusion-weighted arithmetic mean and relative halo SCATTER, not SEM."""
    weights = np.asarray(weights, float)
    if np.any(weights <= 0) or not np.all(np.isfinite(values)):
        raise ValueError('Invalid weights or profiles: do not silently drop halo-shells')
    mean = np.average(values, weights=weights, axis=0)
    sd = np.sqrt(np.average((values-mean)**2, weights=weights, axis=0))
    return mean, np.maximum(sd/np.maximum(mean, 1e-300), .05)


def b32(edges, bound, total, minimum=.3):
    """Last downward crossing of host-bound/all-gas = .32, linear in ln x.

    The two arguments are stacks with identical normalization/weights and AGN
    selection. They are NOT bound/A2-ii. No crossing is a measurement failure;
    a z=0 radius or 4R fallback would silently change the physical definition.
    """
    edges = np.asarray(edges)
    radius = .75*np.diff(edges**4)/np.diff(edges**3)
    ok = (radius >= minimum) & (np.asarray(total) > 0)
    x = radius[ok]
    fraction = np.asarray(bound)[ok]/np.asarray(total)[ok]
    if len(x) < 2 or fraction[-1] >= .32:
        raise ValueError('B32 not bracketed in the stored radial domain')
    cross = np.flatnonzero((fraction[:-1] >= .32) & (fraction[1:] < .32))
    if not len(cross):
        raise ValueError('B32 is already below threshold at the inner search edge')
    i = cross[-1]
    t = (fraction[i]-.32)/(fraction[i]-fraction[i+1])
    return float(np.exp(np.log(x[i])+t*np.log(x[i+1]/x[i])))


def shape(field, x, parameters):
    """Underlying UNCUT B12 pressure or B16 electron law, in XGPaint units."""
    p, a, beta = parameters
    if field == 'P':
        q = np.asarray(x)/a
        return .5176*p*q**(-.3)*(1+q)**(-beta)
    q = np.asarray(x)/.5
    return p*q**(-.2)*(1+q**a)**(-(beta-.2)/a)


def shell_model(field, parameters, edges, order=32):
    """Volume average of the continuous law; a bin centre is not a shell mean."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    lo, hi = np.asarray(edges)[:-1, None], np.asarray(edges)[1:, None]
    x = (hi+lo)/2+(hi-lo)*nodes/2
    return np.sum(shape(field, x, parameters)*x*x*weights*(hi-lo)/2, axis=-1)*3/np.diff(np.asarray(edges)**3)


def fit_profile(field, mean, mask, edges, scatter, objective='scatter'):
    """Fit ln(shell mean) with an explicit descriptive loss, not a likelihood.

    scatter: de-emphasize intrinsically variable shells (5% floor).
    radial: equal weight per logarithmic radial interval, independent of grid.
    volume: emphasize the shell contribution to the integrated halo signal.
    None of these inserts an extra halo-mass weight into the population mean.
    """
    mean, mask, edges = np.asarray(mean), np.asarray(mask, bool), np.asarray(edges)
    mask = mask & (mean > 0)
    if mask.sum() < 6:
        raise ValueError('Fewer than six trusted shells for a three-parameter fit')
    if objective == 'scatter':
        weight = 1/np.asarray(scatter)[mask]**2
    elif objective == 'radial':
        weight = np.log(edges[1:][mask]/edges[:-1][mask])
    elif objective == 'volume':
        weight = mean[mask]*volume(edges)[mask]
    else:
        raise ValueError(objective)
    weight /= weight.mean()
    start = [18.1, .497, 4.35] if field == 'P' else [4e3, .88, 3.83]
    lower = [.001, .01, .5] if field == 'P' else [.1, .1, .5]
    upper = [1e4, 10, 20] if field == 'P' else [1e7, 10, 20]
    lower, upper = np.log(lower), np.log(upper)

    def residual(log_parameters):
        model = shell_model(field, np.exp(log_parameters), edges)
        return np.sqrt(weight)*np.log(model[mask]/mean[mask])

    fit = least_squares(residual, np.log(start), bounds=(lower, upper),
                        ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=500)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    condition = float(singular[0]/max(singular[-1], 1e-30))
    distance = float(np.min(np.minimum(fit.x-lower, upper-fit.x)))
    return dict(parameters=np.exp(fit.x).tolist(), success=bool(fit.success),
                accepted=bool(fit.success and distance > 1e-5 and condition < 1e6),
                condition=condition, bound_distance=distance, objective=objective)


def mass_interpolate(nodes, profiles, log_mass, method='pchip', extrapolate=False):
    """Positive profile interpolation at fixed radius; endpoints fail by default.

    A held-out halo need not equal the conditional mean. PCHIP's no-overshoot
    property concerns adjacent node VALUES, not individual halo measurements.
    Explicit extrapolation uses the endpoint chord in log-profile/log-mass.
    """
    nodes, profiles, x = np.asarray(nodes), np.asarray(profiles), np.atleast_1d(log_mass)
    if len(nodes) < 2 or np.any(np.diff(nodes) <= 0) or np.any(profiles <= 0):
        raise ValueError('Need two ordered mass nodes and strictly positive profiles')
    outside = (x < nodes[0]) | (x > nodes[-1])
    if outside.any() and not extrapolate:
        raise ValueError('Mass outside calibrated node support; explicit extrapolation required')
    logs = np.log(profiles)
    if method == 'pchip':
        result = PchipInterpolator(nodes, logs, axis=0, extrapolate=False)(np.clip(x, nodes[0], nodes[-1]))
    else:
        result = np.stack([np.interp(x, nodes, logs[:, j]) for j in range(logs.shape[1])], axis=1)
    for low, i, j in [(True, 0, 1), (False, -2, -1)]:
        select = (x < nodes[0]) if low else (x > nodes[-1])
        result[select] = logs[i]+(x[select, None]-nodes[i])*(logs[j]-logs[i])/(nodes[j]-nodes[i])
    return np.exp(result)


def column(edges, profile, impact, cut):
    """Exact LOS integral for shell-constant profiles, with a finite spherical cut.

    Output is dimensionless; multiply by P200*R200c*Mpc in SI and sigmaT/mec2
    for Compton y, or by ne_scale*R200c [Mpc] for an electron column [Mpc^-2].
    A cut within a stored shell assumes constant density within that shell.
    """
    impact = np.atleast_1d(impact)
    r = np.minimum(edges, cut)
    chord = np.sqrt(np.maximum(r[None, :]**2-impact[:, None]**2, 0))
    return 2*np.diff(chord, axis=1) @ np.asarray(profile)


def integral(edges, profile, cut):
    return float(np.sum(profile*volume(np.minimum(edges, cut))))


def pool_bins(log_mass, edges, minimum=25):
    """Keep 0.2 dex except a contiguous sparse upper tail; never drop rare haloes.

    The occupancy threshold is a precision heuristic. Pool only from the top,
    and cap width at 0.4 dex; an unsupported tail is flagged by downstream QA.
    Recompute stacks and B32 from the pooled MEMBERS, never average radii.
    """
    groups = [(float(lo), float(hi)) for lo, hi in zip(edges[:-1], edges[1:])
              if np.any((log_mass >= lo) & (log_mass < hi))]
    if len(groups) > 1:
        lo, hi = groups[-1]
        if np.sum((log_mass >= lo) & (log_mass < hi)) < minimum and hi-groups[-2][0] <= .4000001:
            groups[-2:] = [(groups[-2][0], hi)]
    return groups
