"""Read validated per-output calibration and enforce a finite B32 sphere.

This adapter is a reference implementation for the HalfDome painter. It does
not install an XGPaint plugin or claim map-level parity. A production map must
use the same cutoff INSIDE its LOS integral; a projected 2D crop is incorrect.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
import physics as P
import truncation as T


def load(path):
    product = json.loads(Path(path).read_text())
    if product['status'] != 'VALIDATED_Z_SNAPSHOT':
        raise ValueError('Calibration is DO_NOT_PAINT: inspect the held-out failures')
    return product


def cut_radius(product, field, log_mass, records):
    """Keep the chosen radius policy: fixed per-bin steps or one global cut.

    Positive profile shapes may be interpolated in mass. Interpolating the
    stored per-bin cut would silently replace the user's fixed-radius scheme.
    Historical products without policy metadata retain their old behavior.
    """
    if 'radius_references' not in product:
        nodes = [r['node_log_mass'] for r in records]
        return float(P.mass_interpolate(nodes, [[r['B32']] for r in records], log_mass)[0, 0])
    ref = product['radius_references']
    bins = [b for b in ref['per_mass_bin'] if b['log_mass_low'] <= log_mass < b['log_mass_high']]
    if len(bins) != 1:
        raise ValueError('Mass outside the original fixed-cut reference bins')
    value = T.radius_for_bin(ref, product['measured_radii'], product['truncation_scheme'], bins[0]['label'], field)
    if value is None:
        raise ValueError('Chosen radius is unavailable')
    return float(value)


def profile(product, field, log_mass, x):
    """Interpolate positive uncut laws; apply the independently chosen cut.

    Interpolation is within supported mass nodes only. No silent endpoint or
    redshift extrapolation is allowed. Parameter vectors themselves are not
    interpolated, avoiding the nonlinear parameter-degeneracy problem.
    """
    records = sorted([r for r in product['records'] if r['field'] == field], key=lambda r: r['node_log_mass'])
    nodes = np.array([r['node_log_mass'] for r in records])
    x = np.atleast_1d(x)
    if np.any(x <= 0):
        raise ValueError('Evaluate continuous cusped laws at positive radii')
    uncut = [P.shape(field, x, r['parameters']) for r in records]
    values = P.mass_interpolate(nodes, uncut, log_mass)[0]
    cut = cut_radius(product, field, log_mass, records)
    return np.where(x < cut, values, 0.), cut


def projected(product, field, log_mass, impact):
    """Finite spherical LOS projection; exactly zero at and outside B32.

    Return a dimensionless column and the cut in R200c. Physical unit factors
    are documented in physics.column. Observed FRB DM additionally needs the
    foreground redshift factor 1/(1+z) and the Mpc-to-pc/cm unit conversion.
    """
    records = sorted([r for r in product['records'] if r['field'] == field], key=lambda r: r['node_log_mass'])
    nodes = np.array([r['node_log_mass'] for r in records])
    P.mass_interpolate(nodes, np.ones((len(nodes), 1)), log_mass)  # check mass support even for zero columns
    cut = cut_radius(product, field, log_mass, records)

    def value(radius):
        positive = np.array([[P.shape(field, radius, r['parameters'])] for r in records])
        return float(P.mass_interpolate(nodes, positive, log_mass)[0, 0])

    out = []
    for r in np.atleast_1d(impact):
        if r < 0:
            raise ValueError('Projected radius cannot be negative')
        out.append(0. if r >= cut else 2*quad(lambda z: value(np.sqrt(r*r+z*z)),
                                             0, np.sqrt(cut*cut-r*r), epsabs=1e-8, epsrel=1e-8)[0])
    return np.array(out), cut
