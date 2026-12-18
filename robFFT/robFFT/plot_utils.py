import numpy as np
import matplotlib.path as mpath

def nice_boundary_path_for_maps(lon,lat):
    
    Path = mpath.Path
    path_data = [(Path.MOVETO, (lon.min(), lat.min()))]

    for lo in lon:
        path_data.append((Path.LINETO, (lo, lat.min())))
    
    path_data.append((Path.LINETO, (lon.max(), lat.max())))

    for lo in np.flip(lon):
        path_data.append((Path.LINETO, (lo, lat.max())))
    
    path_data.append((Path.CLOSEPOLY, (lon.min(), lat.min())))
    codes, verts = zip(*path_data)
    path = mpath.Path(verts, codes)

    return path

def define_grid(N):
    delta=[]
    for i in range(1,N):
        j = np.ceil(N/i)
        delta = np.append(delta,abs(j-i))
    
    return int(np.argmin(delta)+1), int(np.ceil(N/(np.argmin(delta)+1)))