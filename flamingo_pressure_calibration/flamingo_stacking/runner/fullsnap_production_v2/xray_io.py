"""X-ray fields for the v2 extraction (schema 3), as an EXTENSION of the legacy reader.

The legacy fullsnap_calibration/flamingo_io.py is imported read-only and never
edited (its sha256 is part of every extraction identity). This subclass adds
two gas fields that the six production quantities do not use:

  StarFormationRates   only its sign is used: > 0 star-forming now; <= 0 not
                       star-forming (SWIFT stores -a_last for former SF gas).
  XrayLuminosities     (n, n_bands) intrinsic X-ray luminosities; the band is
                       chosen BY NAME from SubgridScheme/NamedColumns/
                       XrayLuminosities (L1_m9: erosita_low, erosita_high,
                       ROSAT) and converted with the dataset's physical-CGS
                       factor to erg/s. The ROSAT column is the 0.5-2.0 keV band
                       used by Braspenning et al. 2024 for X-ray-weighted
                       profiles; the snapshot attributes name the column but
                       do not state the limits, so the band limits are a
                       documented configuration value, not read from the file.

The hot (X-ray) phase follows Braspenning et al. 2024: SFR <= 0 and T >= 1e5 K,
inside the gas that the production schema retains (not recently AGN heated).
"""
import numpy as np

import flamingo_io as F
import common

GAS = F.GAS
XRAY_FIELDS = ('XrayLuminosities', 'StarFormationRates')
ERG_S = 1.0


def _text(value):
    value = np.asarray(value).reshape(-1)[0]
    return value.decode() if isinstance(value, bytes) else str(value)


class XraySnapshot(F.Snapshot):
    """Legacy Snapshot plus the named X-ray band and the star-formation sign."""

    def __init__(self, *args, xray_band='ROSAT', **kwargs):
        super().__init__(*args, **kwargs)
        self.xray_band = xray_band
        group = self.file[GAS] if GAS in self.file else None
        aux = [n for n in XRAY_FIELDS if group is not None and n in group
               and F.AUXILIARY_ATTR in dict(group[n].attrs)]
        if aux and self.source == 'chunks':
            raise ValueError(f'{aux} are auxiliary-file links (recalculated values); chunk files hold other '
                             f'values, so the X-ray fields cannot be read from chunks')
        self.xray_auxiliary = aux
        handle = self.file if self.source == 'top' else self._chunk(0)
        names_path = 'SubgridScheme/NamedColumns/XrayLuminosities'
        if names_path not in handle:
            raise KeyError(f'{names_path} missing: X-ray band cannot be identified by name')
        names = [_text([x]) for x in handle[names_path][:]]
        if xray_band not in names:
            raise KeyError(f'X-ray band {xray_band!r} not in {names}')
        self.xray_column = names.index(xray_band)
        ds, sfr = handle[f'{GAS}/XrayLuminosities'], handle[f'{GAS}/StarFormationRates']
        attrs = dict(ds.attrs)
        exponent = common.scalar(attrs.get('a-scale exponent', [0.0]))
        physical = common.scalar(attrs[F.PHYS_ATTR])
        if F.COMOVING_ATTR in attrs:
            expected = common.scalar(attrs[F.COMOVING_ATTR])*self.a**exponent
            if not np.isclose(physical, expected, rtol=1e-5, atol=0.0):
                raise ValueError('XrayLuminosities physical factor inconsistent with CGS x a^exponent')
        if len(ds.shape) != 2 or ds.shape[1] != len(names):
            raise ValueError(f'XrayLuminosities shape {ds.shape} does not match {len(names)} named columns')
        self.lx_factor = physical/ERG_S
        self.xray_meta = dict(
            named_columns=names, column_used=self.xray_column, column_name=xray_band,
            factor_to_erg_s=self.lx_factor, a_scale_exponent=exponent,
            description=_text(attrs.get('Description', ['']) or ['']),
            units_note='erg/s (physical CGS conversion attribute)', dtype=str(ds.dtype), shape_columns=int(ds.shape[1]),
            auxiliary_links=aux, source=self.source,
            sfr_description=_text(dict(sfr.attrs).get('Description', ['']) or ['']), sfr_dtype=str(sfr.dtype))

    def read_xray(self, cell):
        """(lx [erg/s] float64 of the chosen band, sfr raw stored values) for one cell, read order of read_cell."""
        raw = self.read_cell_raw(cell, XRAY_FIELDS)
        lx = np.asarray(raw['XrayLuminosities'])
        if lx.ndim != 2 or lx.shape[0] != int(self.counts[int(cell)]):
            raise ValueError(f'cell {cell}: XrayLuminosities rows {lx.shape} != {int(self.counts[int(cell)])}')
        sfr = np.asarray(raw['StarFormationRates'])
        if len(sfr) != lx.shape[0]:
            raise ValueError(f'cell {cell}: StarFormationRates rows differ')
        return lx[:, self.xray_column].astype(np.float64)*self.lx_factor, sfr


def hot_phase(sfr, temperature_k, sfr_max=0.0, t_min_k=1e5):
    """Braspenning et al. 2024 X-ray phase: not star forming (SFR <= 0) and T >= 1e5 K."""
    return (np.asarray(sfr) <= sfr_max) & (np.asarray(temperature_k) >= t_min_k)
