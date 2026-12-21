#!/usr/bin/env python
# coding: utf-8

# script to calculate spectral power and momentum fluxes (u'w') as function of zonal phase speed from ICON 6-hourly output data
#
# usage:   python scripts/UAICON_R2B7_fft2d_Box_compute_write_v6.py FILE [FILE ...] [options]
# example: python scripts/UAICON_R2B7_fft2d_Box_compute_write_v6.py data/ICON_DOM01_HL_201508*.nc --output-dir results
# all options with their default values: python scripts/UAICON_R2B7_fft2d_Box_compute_write_v6.py --help
#
# input files: NetCDF with u, v, w [m/s], temp [K] and pres [Pa] on the dimensions (time, alt, lat, lon),
#              alt in m from top to bottom, lat from south to north, lon evenly spaced around the globe from -180 to 180 degrees
# =====================================================================================================================

import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

# robfft is part of this repository (robFFT/robFFT/robfft.py). Outside the repository, robfft is taken from the Python path.
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / 'robFFT' / 'robFFT'))
import robfft

# settings
parser = argparse.ArgumentParser(description='Spectral power and momentum fluxes as function of zonal phase speed from ICON data.',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('files', nargs='+', metavar='FILE', help='input files; one output file is written for each of them')
parser.add_argument('--output-dir', default='.', metavar='DIR', help='folder for the output files; created if it does not exist')
parser.add_argument('--suffix', default='_GWspec', help='name of the output file = name of the input file + suffix')
parser.add_argument('--box-size', type=float, default=2000, metavar='KM', help='edge length of the boxes')
parser.add_argument('--lat-centers', type=float, nargs='+', default=[-70,-60,-50,-40,-30,-20,-10,0], metavar='DEG', help='central latitudes of the boxes')
parser.add_argument('--lon-centers', type=float, nargs='+', metavar='DEG',
                    help='central longitudes of the boxes; None = around the globe in steps of half the box width at 45 degrees latitude')
parser.add_argument('--wl-cutoff', type=float, default=2000, metavar='KM', help='zonal wavelengths from this value on count as background')
parser.add_argument('--window', type=int, default=5, metavar='LEVELS', help='number of levels for the vertical smoothing of the cross-spectra; 1 = no smoothing')
parser.add_argument('--no-tapering', action='store_true', help='do not taper the fields at the edges of the boxes')
parser.add_argument('--c-max', type=float, default=300, metavar='M/S', help='largest zonal phase speed (bins from -c_max to c_max)')
parser.add_argument('--c-step', type=float, default=10, metavar='M/S', help='width of the phase speed bins')
parser.add_argument('--min-power', type=float, default=0, metavar='FRACTION', help='use only wavenumbers with more than this fraction of the maximum power at each level')
args = parser.parse_args()

Path(args.output_dir).mkdir(parents=True, exist_ok=True)

dx = args.box_size # km , size of Box
latCenters = args.lat_centers

dlon = dx/(6370*np.cos(-45*np.pi/180)*np.pi/180) #use dlon from -45 to allow for same number of boxes for each lat circle
lonCenters = args.lon_centers or np.arange(-180+dlon/2,180-dlon/2,dlon/2)
dlat = dx/111 


# define phase speed array to bin data on.
c_i = np.linspace(-args.c_max,args.c_max,round(2*args.c_max/args.c_step)+1)
c_central = (c_i[0:len(c_i)-1] +c_i[1:len(c_i)])*0.5

for file_name in args.files:
    print("working on file: ", file_name)
    data = xr.open_dataset(file_name)[['w','temp','u','v','pres']]
    #print(data)
    zlev = data['alt'].values*1e-3
    ntime = data.sizes['time']

    #define arrays for goal variables
    power_per_c = np.zeros((ntime,len(latCenters),len(lonCenters),len(c_i)-1,len(zlev)-1,3))
    uw_per_c = np.zeros((ntime,len(latCenters),len(lonCenters),len(c_i)-1,len(zlev)-1,3))
    uv_per_c = np.zeros((ntime,len(latCenters),len(lonCenters),len(c_i)-1,len(zlev)-1,3))
    wl_per_c = np.zeros((ntime,len(latCenters),len(lonCenters),len(c_i)-1,len(zlev)-1,3))
    wlz_per_c = np.zeros((ntime,len(latCenters),len(lonCenters),len(c_i)-1,len(zlev)-1,3))
    Uwind_mean = np.zeros((ntime,len(latCenters),len(lonCenters),len(zlev)))
    Vwind_mean = np.zeros((ntime,len(latCenters),len(lonCenters),len(zlev)))

    for ihour in np.arange(0,ntime):

        #remove background
        # (one time step at a time, to save memory)
        pert = robfft.remove_background(data.isel(time=[ihour]),variables=['w','temp','u','v','pres'],dim_lat='lat',dim_lon='lon',wl_cutoff=args.wl_cutoff)

        # continue fields periodocally at +/-180, so boxes at the date line will not be cut off there.
        half = 0.5*dx/(6370*np.cos(np.max(np.abs(latCenters))*np.pi/180)*np.pi/180) # half width of the widest box [degrees]
        ring = pert.isel(lon=slice(0,-1)) if pert.lon[-1]-pert.lon[0]>359.99 else pert # -180 and 180 are the same meridian: keep it once
        west = ring.sel(lon=slice(180-half,None))
        east = ring.sel(lon=slice(None,-180+half))
        pert = xr.concat([west.assign_coords(lon=west.lon-360),ring,east.assign_coords(lon=east.lon+360)],dim='lon')

        ilat0 = 0
        for lat00 in latCenters:
            #lat boundaries
            lat1 = lat00 - dlat/2
            lat2 = lat00 + dlat/2
            ilon0 = 0

            dlon = dx/(6370*np.cos(lat00*np.pi/180)*np.pi/180)            

            for lon00 in lonCenters:                 
                lon1 = lon00 - dlon/2
                lon2 = lon00 + dlon/2
                print('Box from Lat:',lat1, ' to ', lat2, ', Lon: ',lon1, ' to ', lon2, 'at ihour: ', ihour)

                ds_box  = pert.sel(lon=slice(lon1,lon2),lat=slice(lat1,lat2)).isel(time=0)
                cart_ds = robfft.lonlat_to_cartesian_grid(ds_box, lon="lon", lat="lat")
                X = robfft.get_wave_parameters(cart_ds,'w',dim_x='x',dim_y='y',dim_z='alt',tapering=not args.no_tapering,lat_mean=lat00,window=args.window)

                #background winds
                Uwind_mean[ihour,ilat0,ilon0,:]     = ds_box['u_bg'].mean(dim=('lon','lat'))
                Vwind_mean[ihour,ilat0,ilon0,:]     = ds_box['v_bg'].mean(dim=('lon','lat'))

        
                Ny = X.sizes['ky']
                Nx = X.sizes['kx']
                #array of horizontal wavelength
                wl_h = 2*np.pi/np.maximum(np.sqrt(X.kx.values[:,None]**2+X.ky.values[None,:]**2),1e-12) # 1e-12: only for kx=ky=0, which is in no bin
                dkx = 1/len(X.kx.values) 
                dky = 1/len(X.ky.values)

                for ilev in np.arange(0,len(X.alt.values)):
                    c_lev1 = X.omega_obs.isel(alt=ilev)/X.kx
                    mask = X.pw.isel(alt=ilev)*X.m.isel(alt=ilev)  ## mask: only where p'w' and m are of opposite sign!
                    c_lev2 = c_lev1.where(mask<0,np.nan)
                    ## and only for kx,ky with at least x% of max. spectral power: by default use all (x=0)
                    power = X.spectral_power.isel(alt=ilev)*(dkx*dky)**2
                    powerTH = args.min_power*power.max()
                    c_lev = c_lev2.where(power>powerTH,np.nan)
                    mval = X.m.isel(alt=ilev)

                    uwsel = X.uw.isel(alt=ilev)*(dkx*dky)**2
                    uvsel = X.uv.isel(alt=ilev)*(dkx*dky)**2
                    # all
                    power_per_c[ihour,ilat0,ilon0,:,ilev,0], c_edges = np.histogram(c_lev.values.flatten(),bins=c_i,density=False,weights=power.values.flatten())
                    uw_per_c[ihour,ilat0,ilon0,:,ilev,0], c_edges = np.histogram(c_lev.values.flatten(),bins=c_i,density=False,weights=uwsel.values.flatten())
                    uv_per_c[ihour,ilat0,ilon0,:,ilev,0], c_edges = np.histogram(c_lev.values.flatten(),bins=c_i,density=False,weights=uvsel.values.flatten())
                    wl_per_c[ihour,ilat0,ilon0,:,ilev,0], c_edges = np.histogram(c_lev.values.flatten(),bins=c_i,density=False,weights=wl_h.flatten()*power.values.flatten()) #wl, weighted by power    
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,0], c_edges = np.histogram(c_lev.values.flatten(),bins=c_i,density=False,weights=np.abs(mval.values.flatten()*power.values.flatten())) #wn, weighted by power. use abs here as up and down are mixed
                    power_tot = power_per_c[ihour,ilat0,ilon0,:,ilev,0].copy()
                    power_tot[power_tot==0] = np.nan # empty bins
                    wl_per_c[ihour,ilat0,ilon0,:,ilev,0] = wl_per_c[ihour,ilat0,ilon0,:,ilev,0]/power_tot #average horizontal wavelength in each bin,  weighted by power
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,0] = wlz_per_c[ihour,ilat0,ilon0,:,ilev,0]/power_tot #average horizontal wavenumber in each bin,  weighted by power
                    #only upward    
                    c_lev_up = c_lev.where(X.m.isel(alt=ilev)<0)
                    power_per_c[ihour,ilat0,ilon0,:,ilev,1], c_edges = np.histogram(c_lev_up.values.flatten(),bins=c_i,density=False,weights=power.values.flatten())
                    uw_per_c[ihour,ilat0,ilon0,:,ilev,1], c_edges = np.histogram(c_lev_up.values.flatten(),bins=c_i,density=False,weights=uwsel.values.flatten())
                    uv_per_c[ihour,ilat0,ilon0,:,ilev,1], c_edges = np.histogram(c_lev_up.values.flatten(),bins=c_i,density=False,weights=uvsel.values.flatten())
                    wl_per_c[ihour,ilat0,ilon0,:,ilev,1], c_edges = np.histogram(c_lev_up.values.flatten(),bins=c_i,density=False,weights=wl_h.flatten()*power.values.flatten()) #wl, weighted by power
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,1], c_edges = np.histogram(c_lev_up.values.flatten(),bins=c_i,density=False,weights=mval.values.flatten()*power.values.flatten()) #wn, weighted by power
                    power_tot = power_per_c[ihour,ilat0,ilon0,:,ilev,1].copy()
                    power_tot[power_tot==0] = np.nan # empty bins
                    wl_per_c[ihour,ilat0,ilon0,:,ilev,1] = wl_per_c[ihour,ilat0,ilon0,:,ilev,1]/power_tot #average horizontal wavelength in each bin,  weighted by power
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,1] = wlz_per_c[ihour,ilat0,ilon0,:,ilev,1]/power_tot #average horizontal wavenumber in each bin,  weighted by power
                    # only downward
                    c_lev_do = c_lev.where(X.m.isel(alt=ilev)>0)
                    power_per_c[ihour,ilat0,ilon0,:,ilev,2], c_edges = np.histogram(c_lev_do.values.flatten(),bins=c_i,density=False,weights=power.values.flatten())
                    uw_per_c[ihour,ilat0,ilon0,:,ilev,2], c_edges = np.histogram(c_lev_do.values.flatten(),bins=c_i,density=False,weights=uwsel.values.flatten())
                    uv_per_c[ihour,ilat0,ilon0,:,ilev,2], c_edges = np.histogram(c_lev_do.values.flatten(),bins=c_i,density=False,weights=uvsel.values.flatten())
                    wl_per_c[ihour,ilat0,ilon0,:,ilev,2], c_edges = np.histogram(c_lev_do.values.flatten(),bins=c_i,density=False,weights=wl_h.flatten()*power.values.flatten()) #wl, weighted by power
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,2], c_edges = np.histogram(c_lev_do.values.flatten(),bins=c_i,density=False,weights=mval.values.flatten()*power.values.flatten()) #wl, weighted by power
                    power_tot = power_per_c[ihour,ilat0,ilon0,:,ilev,2].copy()
                    power_tot[power_tot==0] = np.nan # empty bins
                    wl_per_c[ihour,ilat0,ilon0,:,ilev,2] = wl_per_c[ihour,ilat0,ilon0,:,ilev,2]/power_tot #average horizontal wavelength in each bin,  weighted by power
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,2] = wlz_per_c[ihour,ilat0,ilon0,:,ilev,2]/power_tot #average horizontal wavenumber in each bin,  weighted by power

                    #convert vertical wavenumber to wavelength, set wavelength larger than the vertical domain to nan
                    wlz_max = 1e3*(zlev.max()-zlev.min()) # [m], longer wavelengths count as not determinable
                    m_mean = wlz_per_c[ihour,ilat0,ilon0,:,ilev,:].copy()
                    m_mean[np.abs(m_mean)<2*np.pi/wlz_max] = np.nan
                    wlz_per_c[ihour,ilat0,ilon0,:,ilev,:] = 2*np.pi/m_mean


                ilon0 = ilon0 +1
            ilat0 = ilat0 + 1

    #factor 2 because of masking
    power_per_c = power_per_c*2
    uw_per_c = uw_per_c*2
    uv_per_c = uv_per_c*2

    #write to file for current input file
    fn = Path(args.output_dir) / f"{Path(file_name).stem}{args.suffix}.nc"
    dims = ('time','lat0','lon0','c_i','lev','case')
    dims_wind = ('time','lat0','lon0','lev1')
    ds = xr.Dataset(
        {
            'power_per_c': (dims, power_per_c, {'units': 'm2 s-2', 'long_name': 'spectral power of w in each phase speed bin'}),
            'uw_per_c': (dims, uw_per_c, {'units': 'm2 s-2', 'long_name': "momentum flux u'w' (without density) in each phase speed bin"}),
            'uv_per_c': (dims, uv_per_c, {'units': 'm2 s-2', 'long_name': "momentum flux u'v' (without density) in each phase speed bin"}),
            'wl_per_c': (dims, wl_per_c, {'units': 'm', 'long_name': 'mean horizontal wavelength, weighted by power'}),
            'wlz_per_c': (dims, wlz_per_c, {'units': 'm', 'long_name': 'mean vertical wavelength, weighted by power (negative for upward waves)'}),
            'Uwind_mean': (dims_wind, Uwind_mean, {'units': 'm s-1', 'long_name': 'zonal background wind, mean over the box'}),
            'Vwind_mean': (dims_wind, Vwind_mean, {'units': 'm s-1', 'long_name': 'meridional background wind, mean over the box'}),
        },
        coords={
            'time': data['time'],
            'lat0': ('lat0', latCenters, {'units': 'degrees_north', 'long_name': 'central latitude of the box'}),
            'lon0': ('lon0', lonCenters, {'units': 'degrees_east', 'long_name': 'central longitude of the box'}),
            'c_i': ('c_i', c_central, {'units': 'm s-1', 'long_name': 'zonal phase speed, centre of the bin'}),
            'lev': ('lev', X.alt.values, {'units': 'm', 'long_name': 'altitude of power, fluxes and wavelengths'}),
            'lev1': ('lev1', zlev, {'units': 'km', 'long_name': 'altitude of the background winds'}),
        },
        attrs={'case': '0 = all waves, 1 = upward (m < 0), 2 = downward (m > 0)', 'settings': str(vars(args))},
    )
    ds.to_netcdf(fn, unlimited_dims='time', encoding={name: {'dtype': 'f4', '_FillValue': None} for name in ds.variables if name != 'time'})
    print('written:', fn)
