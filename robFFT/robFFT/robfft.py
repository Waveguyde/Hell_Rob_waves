"""
robfft - spectral analysis of gravity waves in model data on a (lon, lat, alt) grid.

The functions derive gravity wave parameters and momentum fluxes as functions of
the horizontal wavenumbers (kx, ky) and altitude from a single model time step:

1. remove_background()         separates small-scale perturbations from the
                               large-scale background (FFT along longitude).
2. lonlat_to_cartesian_grid()  interpolates a (lon, lat) box to a local
                               Cartesian (x, y) grid in metres.
3. get_wave_parameters()       computes 2D FFTs in (x, y) at every altitude. The
                               vertical wavenumber m follows from the phase shift
                               between adjacent levels, the intrinsic frequency from
                               the dispersion relation, and the observed frequency
                               from the Doppler shift by the background wind.

Example
-------
>>> pert = remove_background(ds, variables=['w', 'temp', 'u', 'v', 'pres'],
...                          dim_lat='lat', dim_lon='lon', wl_cutoff=2000)
>>> box  = pert.sel(lon=slice(-75, -55), lat=slice(-75, -60)).isel(time=0)
>>> cart = lonlat_to_cartesian_grid(box, lon='lon', lat='lat')
>>> res  = get_wave_parameters(cart, 'w', dim_z='alt', tapering=True,
...                            lat_mean=-67.5, window=5)

All quantities are in SI units unless stated otherwise.

Authors: Robert Reichert, Hella Garny
License: MIT (see LICENSE)
"""

import warnings

import numpy as np
import pylops
import xarray as xr
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d

# Physical constants
M_EARTH = 5.9722*1e24   # mass of the Earth [kg]
R_EARTH = 6.371*1e6     # mean radius of the Earth [m]
G_GRAV  = 6.6743*1e-11  # gravitational constant [m^3/kg/s^2]
CP      = 1003.5        # specific heat capacity of dry air [J/kg/K]
R_GAS   = 8.314         # universal gas constant [J/mol/K]
M_AIR   = 28.949*1e-3   # molar mass of dry air [kg/mol]

# Width of the taper at each edge, as a fraction of the domain size
TAPER_WIDTH = 0.1


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _check_altitude(z):
    """Raise an error if the altitude z is not a 1D, monotonic array in metres."""
    z = np.asarray(z)
    if z.ndim != 1 or z.size < 2:
        raise ValueError("The altitude must be a 1D array with at least 2 levels.")
    dz = np.diff(z)
    if not (np.all(dz > 0) or np.all(dz < 0)):
        raise ValueError("The altitude must be strictly increasing or strictly decreasing.")
    if np.max(np.abs(z)) < 1000:
        raise ValueError(
            f"The altitude must be given in metres, but its largest value is only "
            f"{np.max(np.abs(z)):g}. If it is in km, multiply it by 1000."
        )


def _check_uniform_spacing(da, dim):
    """Raise an error if the coordinate `dim` is not uniformly spaced."""
    if dim not in da.coords:
        raise ValueError(f"Dimension '{dim}' has no coordinate values.")
    if da.sizes[dim] < 2:
        raise ValueError(f"Need at least 2 points along '{dim}'.")
    step = np.diff(da[dim].values)
    if step[0] == 0 or not np.allclose(step, step[0], rtol=1e-3, atol=0):
        raise ValueError(f"'{dim}' must be uniformly spaced for an FFT.")


def _check_no_nan(da, name):
    """Raise an error if `da` contains NaN. Dask arrays are skipped to keep them lazy."""
    if da.chunks is None and bool(da.isnull().any()):
        raise ValueError(
            f"'{name}' contains NaN. A single NaN makes the whole FFT result NaN, "
            "so please fill or cut out missing values first."
        )


# ---------------------------------------------------------------------------
# Fourier transform and gravity wave relations
# ---------------------------------------------------------------------------

def compute_fft2(da, dim_y='y', dim_x='x', tapering=False):
    """
    Compute the 2D Fourier transform of a 2D xarray.DataArray.

    Parameters
    ----------
    da : xarray.DataArray
        Input 2D data array with uniformly spaced coordinates.
    dim_y, dim_x : str
        Names of the two spatial dimensions in `da`.
    tapering : bool
        If True, remove the mean and smoothly reduce the field to zero at the edges
        (Hanning window over 10 % of the domain at each edge). This suppresses
        artefacts caused by the non-periodic edges, but also removes part of the
        variance: about 20 % for a wave that fills the whole domain.

    Returns
    -------
    xr.DataArray
        The shifted 2D FFT, with new coordinate dimensions 'ky' and 'kx'
        representing the angular wavenumbers [rad / unit of the input coordinate].
        The FFT is not normalised, i.e. it scales with the number of grid points.
    """
    missing = [d for d in (dim_y, dim_x) if d not in da.dims]
    if missing:
        raise ValueError(f"Dimension(s) {missing} not found. Available: {list(da.dims)}")
    for dim in (dim_y, dim_x):
        _check_uniform_spacing(da, dim)
    _check_no_nan(da, da.name if da.name is not None else 'da')

    if tapering:
        nmask = (da[dim_x].size, da[dim_y].size)
        da = da - da.mean() # remove mean
        ntap  = (int(TAPER_WIDTH*da[dim_x].size),int(TAPER_WIDTH*da[dim_y].size))
        tape  = pylops.utils.tapers.tapernd(nmask, ntap, "hanning")
        # Named dimensions make the result independent of the dimension order of da
        da_taped = da*xr.DataArray(np.transpose(tape), dims=(dim_y, dim_x))
    else:
        da_taped = da

    # 1) 2D FFT
    fft = xr.apply_ufunc(
        np.fft.fft2, da_taped,
        input_core_dims=[[dim_y, dim_x]],
        output_core_dims=[['ky', 'kx']],
        vectorize=True,
        dask='parallelized',      # if DataArray is backed by dask
        output_dtypes=[complex]
    )

    # 2) Shift zero-frequency to center
    fft_shifted = xr.apply_ufunc(
        np.fft.fftshift, fft,
        input_core_dims=[['ky', 'kx']],
        output_core_dims=[['ky', 'kx']],
        vectorize=True
    )

    # 3) Build wavenumber coordinates
    N_y, N_x = da.sizes[dim_y], da.sizes[dim_x]
    dy = float(da[dim_y][1] - da[dim_y][0])
    dx = float(da[dim_x][1] - da[dim_x][0])
    freq_y = np.fft.fftshift(np.fft.fftfreq(N_y, d=dy))*2*np.pi
    freq_x = np.fft.fftshift(np.fft.fftfreq(N_x, d=dx))*2*np.pi

    # 4) Assign wavenumber coords back onto the DataArray
    fft_shifted = fft_shifted.assign_coords({
        'ky': freq_y,
        'kx': freq_x
    })

    return fft_shifted


def compute_omega2(N2,f2,k2,l2,m2,Temp,z):
    """
    Compute the squared intrinsic frequency from the gravity wave dispersion relation

        omega^2 = (N^2 (k^2 + l^2) + f^2 (m^2 + alpha^2)) / (k^2 + l^2 + m^2 + alpha^2)

    with alpha = 1/(2H) and the scale height H = R T / (M g).

    Parameters
    ----------
    N2 : np.ndarray, shape (nz,)
        Squared Brunt-Vaisala frequency [1/s^2].
    f2 : float
        Squared Coriolis parameter [1/s^2].
    k2, l2 : np.ndarray, shape (nx, ny)
        Squared horizontal wavenumbers [rad^2/m^2].
    m2 : np.ndarray, shape (nx, ny, nz)
        Squared vertical wavenumber [rad^2/m^2].
    Temp : np.ndarray, shape (nz,)
        Background temperature [K].
    z : np.ndarray, shape (nz,)
        Altitude [m].

    Returns
    -------
    np.ndarray, shape (nx, ny, nz)
        Squared intrinsic frequency [1/s^2]. It can be negative where the
        stratification is unstable (N2 < 0).
    """
    _check_altitude(z)
    nz = len(z)
    if np.shape(N2) != (nz,) or np.shape(Temp) != (nz,):
        raise ValueError(
            f"N2 {np.shape(N2)} and Temp {np.shape(Temp)} must have the same shape as z ({nz},)."
        )
    if np.shape(k2) != np.shape(l2) or np.shape(m2) != np.shape(k2) + (nz,):
        raise ValueError(
            "k2 and l2 must have the shape (nx, ny) and m2 the shape (nx, ny, nz). "
            f"Got k2 {np.shape(k2)}, l2 {np.shape(l2)}, m2 {np.shape(m2)}, nz = {nz}."
        )

    g  = G_GRAV*M_EARTH/(R_EARTH+z)**2 #[m/s^2]
    H  = R_GAS * Temp / M_AIR / g      #[m]
    alpha2 = 1 / 4 / H**2              #[1/m^2]
    omega2 = (N2[np.newaxis,np.newaxis,:] * (k2[:,:,np.newaxis] + l2[:,:,np.newaxis]) + f2 * (m2 + alpha2[np.newaxis,np.newaxis,:])) / (k2[:,:,np.newaxis] + l2[:,:,np.newaxis] + m2 + alpha2[np.newaxis,np.newaxis,:]) #[1/s^2]

    return omega2


def compute_N2(Temp,z):
    """
    Compute the squared Brunt-Vaisala frequency N^2 = g/T (dT/dz + g/cp).

    Parameters
    ----------
    Temp : np.ndarray, shape (nz,)
        Temperature profile [K].
    z : np.ndarray, shape (nz,)
        Altitude [m].

    Returns
    -------
    np.ndarray, shape (nz,)
        Squared Brunt-Vaisala frequency [1/s^2].
    """
    _check_altitude(z)
    if np.shape(Temp) != np.shape(z):
        raise ValueError(f"Temp {np.shape(Temp)} and z {np.shape(z)} must have the same shape.")

    dT_dz = np.gradient(Temp,z)           #[K/m]
    g     = G_GRAV*M_EARTH/(R_EARTH+z)**2 #[m/s^2]
    N2    = g/Temp*(dT_dz+g/CP)           #[1/s^2]

    return N2


def get_wave_parameters(ds,var,dim_x='x',dim_y='y',dim_z='z',tapering=False,lat_mean=0,window=None):
    """
    Derive wave parameters and fluxes as functions of (kx, ky) and altitude.

    The vertical wavenumber m is the phase difference between the 2D spectra of two
    adjacent levels, divided by their distance. The intrinsic frequency follows from the
    dispersion relation, see compute_omega2(), and the observed frequency from

        omega_obs = omega_int + kx U + ky V

    with the background wind (U, V) averaged over the box.

    Parameters
    ----------
    ds : xarray.Dataset
        Data of a single time step with exactly the dimensions `dim_x`, `dim_y`, `dim_z`.
        x, y, and z must be in metres, and z must run from top to bottom. Required are

        - the perturbations 'w', 'u', 'v' [m/s], 'temp' [K], and 'pres' [Pa]
        - the background fields 'u_bg', 'v_bg' [m/s], and 'temp_bg' [K]

        remove_background() provides both. Include 'pres' in its list of variables.
        Otherwise the energy flux 'pw' contains the large-scale pressure field.
    var : {'w', 'temp'}
        Variable from which the vertical wavenumber and spectral power are derived.
    dim_x, dim_y, dim_z : str
        Names of the dimensions in `ds`.
    tapering : bool
        Taper the fields at the edges of the box, see compute_fft2().
    lat_mean : float
        Latitude of the box centre [deg] for the Coriolis parameter. The default 0 is
        the equator, i.e. no rotation, so set it for any other box.
    window : int or None
        Number of vertical levels for a running mean, preferably odd. It is applied to
        the cross-spectrum (i.e. to m and spectral_power) and to the energy flux pw, so
        that the signs of m and pw remain consistent. The fluxes uw, vw, uv and the
        temperature power ta are not smoothed. None means no smoothing.

    Returns
    -------
    xr.Dataset
        Variables with the dimensions ('kx', 'ky', dim_z), located midway between the
        input levels:

        - m              : vertical wavenumber [rad/m]
        - omega_int      : intrinsic frequency, positive root [rad/s]. NaN where the
                           stratification is too unstable for a wave solution.
        - omega_obs      : observed (ground-based) frequency [rad/s]
        - spectral_power : absolute value of the cross-spectrum of adjacent levels
        - uw, vw, uv     : momentum fluxes, without density
        - pw             : energy flux
        - ta             : spectral power of temperature

    Notes
    -----
    - Spectral power and fluxes are not normalised. Divided by (Nx*Ny)**2, their sum
      over all (kx, ky) equals the box mean of the (tapered) product, e.g. of u'w'.
    - The phase difference is only unique for vertical wavelengths larger than twice
      the level distance. Shorter waves are aliased.
    - The input is real, so each wave appears twice: at (kx, ky, m) and (-kx, -ky, -m)
      with the same fluxes. As omega_int is defined positive, only one of the two is
      physically meaningful: the one where pw and m have opposite signs (upward energy
      flux for m < 0). If only this half is selected, multiply power and fluxes by 2.
    """
    if not isinstance(ds, xr.Dataset):
        raise TypeError("get_wave_parameters() expects an xr.Dataset.")
    if var not in ('w', 'temp'):
        raise ValueError(f"var must be 'w' or 'temp', not {var!r}.")

    required = ['w', 'u', 'v', 'pres', 'temp', 'temp_bg', 'u_bg', 'v_bg']
    missing  = [v for v in required if v not in ds.data_vars]
    if missing:
        raise ValueError(
            f"Variables not found in dataset: {missing}. "
            "The background fields '*_bg' are created by remove_background()."
        )
    for v in required:
        if set(ds[v].dims) != {dim_x, dim_y, dim_z}:
            raise ValueError(
                f"'{v}' must have the dimensions ('{dim_z}', '{dim_y}', '{dim_x}'), "
                f"but has {ds[v].dims}. Select a single time step first, e.g. ds.isel(time=0)."
            )
        _check_no_nan(ds[v], v)

    if dim_z not in ds.coords:
        raise ValueError(f"Dimension '{dim_z}' has no coordinate values.")
    z = ds.coords[dim_z].values
    _check_altitude(z)
    if z[0] < z[-1]:
        raise ValueError(
            f"'{dim_z}' must run from top to bottom. "
            f"Use ds.sortby('{dim_z}', ascending=False) first."
        )
    if z.size < 3:
        raise ValueError(f"Need at least 3 levels along '{dim_z}'.")

    lat_mean = float(lat_mean)
    if not -90 <= lat_mean <= 90:
        raise ValueError(f"lat_mean must be a latitude between -90 and 90 degrees, not {lat_mean}.")
    if window is not None and (not isinstance(window, (int, np.integer)) or window < 1):
        raise ValueError(f"window must be a positive integer or None, not {window!r}.")

    # An unfiltered field does not stop the calculation, but the result is misleading
    unfiltered = [v for v in ('w', 'pres') if f'{v}_bg' not in ds.data_vars]
    if unfiltered:
        warnings.warn(
            f"No background field found for {unfiltered}. If the background was not removed "
            "from these variables, the energy flux 'pw' contains the large-scale field. "
            "Include them in the variables of remove_background().",
            stacklevel=2,
        )

    # Background profiles, averaged over the box
    Temp      = ds['temp_bg'].mean(dim=(dim_x,dim_y)) #[K]
    Uwind     = ds['u_bg'].mean(dim=(dim_x,dim_y))    #[m/s]
    Vwind     = ds['v_bg'].mean(dim=(dim_x,dim_y))    #[m/s]
    f2        = (4*np.pi/(24*3_600)*np.sin(np.deg2rad(lat_mean)))**2 #[1/s^2]

    # The FFT of the uppermost level only provides the wavenumbers kx and ky
    fft2_test  = compute_fft2(ds[var].isel({dim_z: 0}),dim_x=dim_x,dim_y=dim_y, tapering=tapering)
    shape      = (fft2_test.coords['kx'].size,fft2_test.coords['ky'].size,z.size)
    fft2_X     = np.empty((shape[0],shape[1],z.size-1),dtype=np.complex128)
    uw         = np.empty(shape)
    vw         = np.empty(shape)
    uv         = np.empty(shape)
    pw         = np.empty(shape)
    ta         = np.empty(shape)

    previous_result = None # spectrum of the level above

    # Pay attention: Running along alt means from top to bottom!
    for iz in range(z.size):
        fft2_result_w  = compute_fft2(ds['w'].isel({dim_z: iz}),dim_x=dim_x,dim_y=dim_y,tapering=tapering)
        fft2_result_u  = compute_fft2(ds['u'].isel({dim_z: iz}),dim_x=dim_x,dim_y=dim_y,tapering=tapering)
        fft2_result_v  = compute_fft2(ds['v'].isel({dim_z: iz}),dim_x=dim_x,dim_y=dim_y,tapering=tapering)
        fft2_result_p  = compute_fft2(ds['pres'].isel({dim_z: iz}),dim_x=dim_x,dim_y=dim_y,tapering=tapering)
        fft2_result_t  = compute_fft2(ds['temp'].isel({dim_z: iz}),dim_x=dim_x,dim_y=dim_y,tapering=tapering)

        # Co-spectra (real part of the cross-spectra) at this level.
        # The transposition changes the order of dimensions from (ky, kx) to (kx, ky).
        uw[:,:,iz]    = np.real(fft2_result_w*np.conjugate(fft2_result_u)).T
        vw[:,:,iz]    = np.real(fft2_result_w*np.conjugate(fft2_result_v)).T
        uv[:,:,iz]    = np.real(fft2_result_u*np.conjugate(fft2_result_v)).T
        pw[:,:,iz]    = np.real(fft2_result_w*np.conjugate(fft2_result_p)).T
        ta[:,:,iz]    = np.real(fft2_result_t*np.conjugate(fft2_result_t)).T

        # Cross-spectrum between the level above and this level
        fft2_result = fft2_result_w if var == 'w' else fft2_result_t
        if iz > 0:
            fft2_X[:,:,iz-1] = (previous_result*np.conjugate(fft2_result)).T
        previous_result = fft2_result

    # Smooth the complex cross-spectrum, not its phase, because phases jump at +-pi.
    # pw is smoothed in the same way, because its sign is compared with the sign of m.
    if window is not None:
        fft2_X = uniform_filter1d(fft2_X, size=window, axis=2, mode='nearest')
        pw     = uniform_filter1d(pw, size=window, axis=2, mode='nearest')

    # The cross-spectrum belongs to the altitudes midway between two levels ("half levels")
    z_new_half = np.convolve(z, [0.5, 0.5], mode='valid')
    fft2_X_ABS = np.abs(fft2_X)
    fft2_X_PHA = np.angle(fft2_X)        #[rad]
    m          = -fft2_X_PHA/np.diff(z)  #[rad/m]

    # Interpolate everything else to the half levels.
    # Altitudes are reversed ([::-1]), because np.interp needs increasing values.
    T_half     = np.interp(z_new_half[::-1],z[::-1],Temp.values[::-1])
    U_half     = np.interp(z_new_half[::-1],z[::-1],Uwind.values[::-1])
    V_half     = np.interp(z_new_half[::-1],z[::-1],Vwind.values[::-1])

    def to_half_levels(spectrum):
        half = interp1d(z[::-1], np.flip(spectrum,axis=2), axis=2, kind='linear')(z_new_half[::-1])
        return np.flip(half,axis=2) # back to top-to-bottom order

    N2         = compute_N2(T_half,z_new_half[::-1])

    KX, KY     = np.meshgrid(fft2_test['kx'].values, fft2_test['ky'].values, indexing='ij')  #[rad/m]
    # intrinsic
    om_i = compute_omega2(N2[::-1],f2,KX**2,KY**2,m**2,T_half[::-1],z_new_half) #[1/s^2]
    # observed
    om_o = np.sqrt(om_i) + KX[:,:,np.newaxis]*U_half[np.newaxis,np.newaxis,::-1] + KY[:,:,np.newaxis]*V_half[np.newaxis,np.newaxis,::-1] #[1/s]

    # name: (values, units, description)
    norm     = '(Nx*Ny)^2' # the FFT is not normalised
    unit_var = 'm2 s-2' if var == 'w' else 'K2'
    output = {
        'm':              (m,                  'rad m-1',             'vertical wavenumber'),
        'omega_int':      (np.sqrt(om_i),      'rad s-1',             'intrinsic frequency'),
        'omega_obs':      (om_o,               'rad s-1',             'observed (ground-based) frequency'),
        'spectral_power': (fft2_X_ABS,         f'{unit_var} * {norm}', f'spectral power of {var}'),
        'uw':             (to_half_levels(uw), f'm2 s-2 * {norm}',     "momentum flux u'w' (without density)"),
        'vw':             (to_half_levels(vw), f'm2 s-2 * {norm}',     "momentum flux v'w' (without density)"),
        'uv':             (to_half_levels(uv), f'm2 s-2 * {norm}',     "momentum flux u'v' (without density)"),
        'pw':             (to_half_levels(pw), f'Pa m s-1 * {norm}',   "energy flux p'w'"),
        'ta':             (to_half_levels(ta), f'K2 * {norm}',         'spectral power of temp'),
    }
    result = xr.Dataset(
        {
            name: (('kx','ky',dim_z), values, {'units': units, 'long_name': long_name})
            for name, (values, units, long_name) in output.items()
        },
        coords={'kx': fft2_test['kx'].values, 'ky': fft2_test['ky'].values, dim_z: z_new_half},
        attrs={'normalisation': 'divide power and fluxes by (Nx*Ny)^2, Nx*Ny = number of grid points'},
    )

    return result


# ---------------------------------------------------------------------------
# Preparation of the data
# ---------------------------------------------------------------------------

def remove_background(
    ds,
    variables=None,
    dim_lat="latitude",
    dim_lon="longitude",
    wl_cutoff=2000,
    bg_suffix="_bg",
):
    """
    Split selected variables in an xr.Dataset into
      1) perturbation / small-scale component (stored under original name)
      2) background / large-scale component (stored as <var><bg_suffix>)
    using a 1D FFT along longitude.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset. The longitudes must be uniformly spaced and cover the full
        latitude circle, because the FFT assumes periodic data.
    variables : list of str or None
        Names of variables to split into perturbation and background.
        If None, all variables containing dim_lon are processed.
    dim_lat : str
        Name of latitude dimension.
    dim_lon : str
        Name of longitude dimension.
    wl_cutoff : float
        Cutoff wavelength in km. Wavelengths >= wl_cutoff go into the
        background component.
    bg_suffix : str
        Suffix for background variables, e.g. "_bg".

    Returns
    -------
    xr.Dataset
        Dataset where selected variables are replaced by their perturbation
        component, and additional background variables are added as
        '<name><bg_suffix>'.
        Unselected variables are copied unchanged.

    Notes
    -----
    If the data contain the same meridian twice (e.g. -180 and 180 degrees), the FFT
    sees a circle that is one grid cell too long. This slightly shifts the cutoff.
    """
    r_e = 6378.0  # equatorial radius of the Earth in km

    if not isinstance(ds, xr.Dataset):
        raise TypeError("This function expects an xr.Dataset.")
    if dim_lon not in ds.dims:
        raise ValueError(f"Longitude dimension '{dim_lon}' not found. Available: {list(ds.dims)}")
    if dim_lat not in ds.dims:
        raise ValueError(f"Latitude dimension '{dim_lat}' not found. Available: {list(ds.dims)}")
    if wl_cutoff <= 0:
        raise ValueError("wl_cutoff must be > 0.")
    _check_uniform_spacing(ds, dim_lon)

    lon = ds[dim_lon]
    lat = ds[dim_lat]
    dlon = lon.diff(dim_lon)

    dx = np.deg2rad(float(dlon.isel({dim_lon: 0})))  # radians
    nlon = ds.sizes[dim_lon]

    # The FFT assumes that the last longitude is followed by the first one
    coverage = abs(np.rad2deg(dx))*nlon
    if abs(coverage - 360) > 1.5*abs(np.rad2deg(dx)):
        warnings.warn(
            f"'{dim_lon}' covers {coverage:.1f} instead of 360 degrees. The FFT assumes "
            "periodic data, so the result is unreliable, especially near the edges. "
            "Remove the background first and select the region afterwards.",
            stacklevel=2,
        )

    # Decide which variables to process
    if variables is None:
        variables_to_filter = [v for v in ds.data_vars if dim_lon in ds[v].dims]
    else:
        if isinstance(variables, str):
            variables = [variables]
        missing = [v for v in variables if v not in ds.data_vars]
        if missing:
            raise ValueError(f"Variables not found in dataset: {missing}")

        no_lon = [v for v in variables if dim_lon not in ds[v].dims]
        if no_lon:
            raise ValueError(
                f"These variables do not contain longitude dimension '{dim_lon}': {no_lon}"
            )

        variables_to_filter = list(variables)

    # Start with unchanged copy of full dataset
    out = ds.copy()

    if len(variables_to_filter) == 0:
        return out

    # Only process requested variables
    ds_sel = ds[variables_to_filter]
    for var in variables_to_filter:
        _check_no_nan(ds_sel[var], var)

    # Forward real FFT along longitude
    spec = xr.apply_ufunc(
        np.fft.rfft,
        ds_sel,
        input_core_dims=[[dim_lon]],
        output_core_dims=[["kx"]],
        dask="parallelized",
        output_dtypes=[np.complex128],
        dask_gufunc_kwargs={"output_sizes": {"kx": nlon // 2 + 1}},
        kwargs={"axis": -1},
    )

    kx = np.fft.rfftfreq(nlon, d=dx)  # cycles per radian
    spec = spec.assign_coords(kx=("kx", kx))

    # Latitude-dependent cutoff in cycles per radian
    cutoff = (r_e * np.cos(np.deg2rad(lat))) / wl_cutoff

    # Keep wavelengths shorter than wl_cutoff in perturbation field
    mask_high = np.abs(spec["kx"]) > cutoff

    # Perturbation / small-scale component
    spec_high = spec.where(mask_high, 0)
    pert = xr.apply_ufunc(
        np.fft.irfft,
        spec_high,
        input_core_dims=[["kx"]],
        output_core_dims=[[dim_lon]],
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"output_sizes": {dim_lon: nlon}},
        kwargs={"n": nlon, "axis": -1},
    )

    # Background / large-scale component
    spec_low = spec.where(~mask_high, 0)
    bg = xr.apply_ufunc(
        np.fft.irfft,
        spec_low,
        input_core_dims=[["kx"]],
        output_core_dims=[[dim_lon]],
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"output_sizes": {dim_lon: nlon}},
        kwargs={"n": nlon, "axis": -1},
    )

    pert = pert.assign_coords({dim_lon: lon, dim_lat: lat})
    bg = bg.assign_coords({dim_lon: lon, dim_lat: lat})

    # Put perturbations back under original names, add background as new vars
    for var in variables_to_filter:
        out[var] = pert[var].transpose(*ds[var].dims)
        out[f"{var}{bg_suffix}"] = bg[var].transpose(*ds[var].dims)

        # preserve attrs
        out[var].attrs = ds[var].attrs.copy()
        out[f"{var}{bg_suffix}"].attrs = ds[var].attrs.copy()
        out[f"{var}{bg_suffix}"].attrs["description"] = (
            ds[var].attrs.get("description", var) + " background component"
        )

    out.attrs = ds.attrs.copy()

    return out


def lonlat_to_cartesian_grid(ds,
    lon="longitude", lat="latitude",
    nx=None, ny=None, dx_km=None, dy_km=None, lon0=None, lat0=None,
    method="linear", x_name="x", y_name="y",
    R_m=6371.0*1e3,
):
    """
    Interpolate an xarray object from a (lon, lat) grid to a local Cartesian (x, y)
    grid in metres.

    Assumptions
    -----------
    - The (lon, lat) box is small (~2000 km), so that a local approximation is
      sufficient: x = R cos(lat0) (lon - lon0) and y = R (lat - lat0). The zonal scale
      is exact at lat0 only. The error grows towards the northern and southern edges
      of the box, especially at high latitudes.
    - The original grid is rectilinear: lon and lat are 1D coordinates.
    - Suitable for |lat| < ~80 degrees.

    Parameters
    ----------
    ds : xr.Dataset or xr.DataArray
        Input data with lon and lat coordinates in degrees.
    lon, lat : str
        Names of the longitude and latitude coordinates.
    nx, ny : int, optional
        Number of grid points in x and y direction. If not set, it is derived from
        dx_km/dy_km or, if these are not set either, taken from the input.
    dx_km, dy_km : float, optional
        Approximate target resolution in km. If set, it takes precedence over nx/ny.
        The actual spacing is adjusted slightly so that the grid fits the box.
    lon0, lat0 : float, optional
        Centre of the projection. If None, the centre of the box is used.
    method : str
        Interpolation method for xarray.interp, e.g. "linear" or "nearest".
    x_name, y_name : str
        Names of the Cartesian coordinates.
    R_m : float
        Radius of the Earth in metres.

    Returns
    -------
    xr.Dataset or xr.DataArray
        Data on a Cartesian grid with the dimensions (y, x) instead of (lat, lon).
        x and y are in metres relative to the centre of the projection. The original
        coordinates `lon` and `lat` are kept as 2D coordinates on the new grid.
    """

    if lon not in ds.coords or lat not in ds.coords:
        raise ValueError(f"'{lon}' and/or '{lat}' are not coordinates of ds.")

    if ds[lon].ndim != 1 or ds[lat].ndim != 1:
        raise ValueError("This function expects 1D lon and lat coordinates.")

    if ds.sizes[lon] < 2 or ds.sizes[lat] < 2:
        raise ValueError(
            f"Need at least 2 points along '{lon}' and '{lat}', got {ds.sizes[lon]} and "
            f"{ds.sizes[lat]}. Check the limits of the selected box."
        )
    for name, value in (("dx_km", dx_km), ("dy_km", dy_km)):
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be > 0.")

    lon_in = ds[lon].values
    lat_in = ds[lat].values

    # Helper: unwrap longitudes relative to a reference point
    def wrap_relative(lon_vals, lon_ref):
        return lon_ref + ((lon_vals - lon_ref + 180.0) % 360.0 - 180.0)

    # Determine the centre of the projection
    if lat0 is None:
        lat0 = float(np.mean(lat_in))

    if lon0 is None:
        lon_guess = float(np.mean(lon_in))
        lon_unwrapped_tmp = wrap_relative(lon_in, lon_guess)
        lon0 = float(np.mean(lon_unwrapped_tmp))

    # Unwrap longitudes around lon0, so that they can be sorted monotonically
    lon_unwrapped = wrap_relative(lon_in, lon0)

    # Make sure that the coordinates are sorted (important for interp)
    lon_order = np.argsort(lon_unwrapped)
    lat_order = np.argsort(lat_in)

    ds_work = ds.isel({lon: lon_order, lat: lat_order}).assign_coords(
        {
            lon: lon_unwrapped[lon_order],
            lat: lat_in[lat_order],
        }
    )

    lon_sorted = ds_work[lon].values
    lat_sorted = ds_work[lat].values

    # Size of the box in the local Cartesian system [m]
    lat0_rad = np.deg2rad(lat0)
    cos_lat0 = np.cos(lat0_rad)
    if np.isclose(cos_lat0, 0.0):
        raise ValueError("cos(lat0) is too small. This approximation is not suitable near the poles.")

    x_min = R_m * cos_lat0 * np.deg2rad(lon_sorted.min() - lon0)
    x_max = R_m * cos_lat0 * np.deg2rad(lon_sorted.max() - lon0)
    y_min = R_m * np.deg2rad(lat_sorted.min() - lat0)
    y_max = R_m * np.deg2rad(lat_sorted.max() - lat0)

    # Target resolution / target size (the box size is in m, dx_km and dy_km in km)
    if dx_km is not None:
        nx = int(np.floor((x_max - x_min) / (dx_km*1e3))) + 1
    elif nx is None:
        nx = ds.sizes[lon]

    if dy_km is not None:
        ny = int(np.floor((y_max - y_min) / (dy_km*1e3))) + 1
    elif ny is None:
        ny = ds.sizes[lat]

    if nx < 2 or ny < 2:
        raise ValueError(
            f"nx and ny must each be >= 2, got nx = {nx}, ny = {ny}. "
            "The target resolution may be too coarse for this box."
        )

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)

    # Target grid [m]
    X, Y = np.meshgrid(x, y)

    lat_target = lat0 + np.rad2deg(Y / R_m)
    lon_target = lon0 + np.rad2deg(X / (R_m * cos_lat0))

    # Restrict the target points to the valid source range. Without this, rounding
    # errors could move edge points outside the box, where interp returns NaN.
    eps_lon = 1e-10
    eps_lat = 1e-10

    lon_target = np.clip(lon_target, lon_sorted.min() + eps_lon, lon_sorted.max() - eps_lon)
    lat_target = np.clip(lat_target, lat_sorted.min() + eps_lat, lat_sorted.max() - eps_lat)

    # 2D target coordinates as DataArrays for xarray.interp
    lon_da = xr.DataArray(
        lon_target,
        dims=(y_name, x_name),
        coords={y_name: y, x_name: x},
        name=lon,
    )
    lat_da = xr.DataArray(
        lat_target,
        dims=(y_name, x_name),
        coords={y_name: y, x_name: x},
        name=lat,
    )

    # Interpolation
    out = ds_work.interp({lon: lon_da, lat: lat_da}, method=method)

    # Add the Cartesian coordinates
    out = out.assign_coords(
        {
            x_name: x,
            y_name: y,
        }
    )

    return out
