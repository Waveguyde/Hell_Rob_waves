# Hell_Rob_waves

Python code to analyse atmospheric gravity waves in output of the upper-atmosphere
configuration of the ICON model (UA-ICON). It derives gravity wave momentum fluxes as
functions of zonal phase speed and altitude. The code was developed for

> Garny, H., and Reichert, R.: Middle atmospheric gravity wave sources maintain the
> austral mesospheric polar vortex in high-resolution UA-ICON model (in preparation).

## Method

Global UA-ICON output is available only every 6 hours. This is too coarse to get the
wave frequencies from time series, so the code works with single time steps instead:

1. The large-scale background (by default zonal wavelengths of 2000 km and more) is
   removed with an FFT along longitude.
2. The perturbations in a box of about 2000 km x 2000 km are interpolated to a local
   Cartesian grid, and a 2-D FFT is computed at every altitude.
3. The vertical wavenumber m follows from the phase shift between adjacent levels, the
   intrinsic frequency from the dispersion relation, and the observed frequency from the
   Doppler shift by the background wind averaged over the box. The zonal phase speed is
   `c = omega_obs / kx`.
4. Each wave appears twice in the spectrum, at (kx, ky, m) and (-kx, -ky, -m). Only the
   physical one is used, i.e. the one where the energy flux p'w' and m have opposite
   signs, and power and fluxes are multiplied by 2.
5. The script sums power and fluxes in bins of zonal phase speed.

## Contents

| Path | Content |
|------|---------|
| `robFFT/robFFT/robfft.py` | The module: `remove_background()`, `lonlat_to_cartesian_grid()` and `get_wave_parameters()` |
| `robFFT/robFFT/plot_utils.py` | Two helper functions for the maps and panel layouts in the notebook |
| `scripts/UAICON_R2B7_fft2d_Box_compute_write_v6.py` | Computes the phase speed spectra in boxes around the globe and writes them to NetCDF |
| `notebooks/Hell_Rob_FFT_applications.ipynb` | Examples of the method, step by step |
| `latex_default.mplstyle` | Matplotlib style used by the notebook |
| `CITATION.cff` | Citation metadata |

## Requirements

Python with numpy, xarray, scipy and pylops, and in addition matplotlib and cartopy for
the notebook. Tested with Python 3.14.3, numpy 2.4.2, xarray 2026.2.0, scipy 1.17.1,
pylops 2.6.0, matplotlib 3.10.8 and cartopy 0.25.0. For example with conda:

```bash
conda create -n hell_waves -c conda-forge python numpy xarray scipy pylops matplotlib cartopy ipykernel
conda activate hell_waves
```

xarray reads NetCDF3 files with scipy. For NetCDF4 files, install netCDF4 or h5netcdf
as well. The repository itself does not need to be installed: the script and the
notebook find robfft in it.

## Usage

### Phase speed spectra (script)

From the top folder of the repository:

```bash
python scripts/UAICON_R2B7_fft2d_Box_compute_write_v6.py data/ICON_DOM01_HL_20150827T120000Z.nc --output-dir results
python scripts/UAICON_R2B7_fft2d_Box_compute_write_v6.py --help    # all options and their defaults
```

**Input:** NetCDF files with `u`, `v`, `w` [m/s], `temp` [K] and `pres` [Pa] on the
dimensions (time, alt, lat, lon). `alt` is in m and runs from top to bottom, `lat` runs
from south to north, and `lon` is evenly spaced around the globe from -180 to 180
degrees. Boxes at the date line are completed with data from the other side.

**Boxes:** by default 2000 km wide, centred at 70°S to 0° in steps of 10°, and around
the globe in steps of half the box width at 45° latitude (216 boxes per time step).

**Output:** one file per input file, `<input name>_GWspec.nc`, with

| Variable | Dimensions | Content |
|----------|------------|---------|
| `power_per_c` | time, lat0, lon0, c_i, lev, case | Spectral power of w in each phase speed bin [m² s⁻²] |
| `uw_per_c`, `uv_per_c` | as above | Momentum fluxes u'w' and u'v' (without density) in each phase speed bin [m² s⁻²] |
| `wl_per_c` | as above | Mean horizontal wavelength, weighted by power [m] |
| `wlz_per_c` | as above | Mean vertical wavelength, weighted by power [m]; negative for upward waves, NaN where longer than the altitude range of the data |
| `Uwind_mean`, `Vwind_mean` | time, lat0, lon0, lev1 | Background wind, mean over the box [m/s] |

`lat0` and `lon0` are the box centres, `c_i` the centres of the phase speed bins,
`lev` the altitudes [m] midway between the model levels, and `lev1` the model
altitudes [km]. `case` selects all waves (0), upward waves with m < 0 (1) or downward
waves with m > 0 (2). The global attribute `settings` lists all options of the run.

In our tests, one file with 4 time steps and the default boxes needed about one hour of
CPU time and about 12 GB of memory. The boxes are independent, so a run can be
split, for example with `--lat-centers`, into parts that run in parallel with different
`--output-dir`.

### Examples (notebook)

`notebooks/Hell_Rob_FFT_applications.ipynb` shows the method for 27 August 2015,
18 UTC:

- maps of the vertical wind at 50 and 100 km over the southern Andes and the Antarctic
  Peninsula,
- for one box at each of the two altitudes: the vertical wind and, as functions of
  (kx, ky), the spectral power, vertical wavelength, observed and intrinsic period, zonal
  momentum flux, energy flux and intrinsic phase speed.

It reads `data/ICON_DOM01_HL_20150827T120000Z.nc` (5.3 GB) and needs about 22 GB of
memory.

### Using robfft directly

```python
import sys
sys.path.append('robFFT')    # the folder robFFT/ of this repository
from robFFT import robfft

pert = robfft.remove_background(ds, variables=['w', 'temp', 'u', 'v', 'pres'],
                                dim_lat='lat', dim_lon='lon', wl_cutoff=2000)
box  = pert.sel(lon=slice(-75, -55), lat=slice(-75, -60)).isel(time=0)
cart = robfft.lonlat_to_cartesian_grid(box, lon='lon', lat='lat')
res  = robfft.get_wave_parameters(cart, 'w', dim_z='alt', tapering=True,
                                  lat_mean=-67.5, window=5)
```

`res` contains the vertical wavenumber `m`, the intrinsic and observed frequencies
`omega_int` and `omega_obs`, the spectral power, the fluxes `uw`, `vw`, `uv` and `pw`,
and the spectral power of temperature `ta` as functions of (kx, ky, alt). The docstrings explain all inputs, outputs and
units.

## Data

The UA-ICON output is not part of this repository. It is available from the authors on
request.

The example file `ICON_DOM01_HL_20150827T120000Z.nc` contains `u`, `v`, `w`, `temp` and
`pres` from 27 August 2015, 12 UTC, to 28 August 2015, 06 UTC, every 6 hours, on a
0.36° longitude-latitude grid with 83 altitudes from 0.4 to 146 km.

## How to cite

If you use this code, please cite the Zenodo record of the version you used, as well
as the paper above. The citation metadata are in `CITATION.cff`; on GitHub, use
"Cite this repository".

## Authors

- Hella Garny, Deutsches Zentrum für Luft- und Raumfahrt, Institut für Physik der
  Atmosphäre, Oberpfaffenhofen, Germany
  ([ORCID 0000-0003-4960-2304](https://orcid.org/0000-0003-4960-2304))
- Robert Reichert, Ludwig-Maximilians-Universität München, Meteorologisches Institut,
  Munich, Germany ([ORCID 0000-0002-9670-9369](https://orcid.org/0000-0002-9670-9369))

## License

MIT, see [LICENSE](LICENSE).
