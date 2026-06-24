import time
print(">>> [DEBUG 1] Main script started. Importing libraries...", flush=True)

import numpy as np
import xarray as xr
import os
import matplotlib.pyplot as plt
from scipy.io import loadmat
import datetime
import glob

print(">>> [DEBUG 2] Basic libraries imported. Now importing function.py...", flush=True)
t_start = time.time()
from function import run_sfs_flux_pipeline, matlab_to_python_datetime

print(f">>> [DEBUG 3] function.py loaded successfully! Took {time.time()-t_start:.2f} seconds.", flush=True)

sdir='/scratch/arbic_root/arbic0/jiaxc/llc4320/'
mat = loadmat(sdir + 'SSH_LLC4320_filt.mat')

ssh = np.asarray(mat["SSH_LLC4320_filt"])
lat = np.asarray(mat["LAT"]) 
lon = np.asarray(mat["LON"])
time = np.asarray(mat.get("TME")) 

ds = xr.Dataset(
    data_vars=dict(
        ssha=(("time", "lat", "lon"), ssh.transpose(2, 1, 0)),
    ),
    coords=dict(
        time=("time", time[0]),
        lat=("lat", lat[:,0]),
        lon=(("lon", lon[:,0])),
    ),
)

raw_time = 734964
converted_time = matlab_to_python_datetime(raw_time)
time_str = converted_time.strftime('%Y-%m-%d %H:%M')

print(f"Original: {raw_time} -> Converted: {time_str}")

print(">>> [DEBUG 4] Data loaded. Now entering the SFS flux pipeline...", flush=True)

base_folder = "/scratch/arbic_root/arbic0/jiaxc/llc4320/sfs_energyflux/"
data_source = "llc4320"
filter_method = "2d_spatial_tophat_scipyconv2"
output_dir = os.path.join(base_folder, data_source, filter_method)

import os
os.environ["PYTHONUNBUFFERED"] = "1"

results = run_sfs_flux_pipeline(ds, ssh_var="ssha",
                                        Distx=None, Disty=None,
                                        ntime=10,  # limit to first 10 time steps for testing
                                      sca=1.414,
                                      Lmin_m=2e3, Lmax_m=2e6,
                                      base_folder=base_folder,
                                      data_source=data_source,
                                      filter_method=filter_method,
                                      debug=False)

#### combine all cycle outputs into one Dataset for analysis: ####

file_list = sorted(glob.glob( output_dir + "/result_cycle_*.nc"))

# This will give us a single Dataset with all cycles combined, and we can easily analyze it as a time series of 2D fields.
ds_all = xr.open_mfdataset(file_list, concat_dim="time", combine="nested")

print(ds_all)

# mid_idx = ds_all.sizes['cross_track'] // 2
# u_raw = ds_all["ug"].isel(time=0)[:, mid_idx].values
# u_32 = ds_all["u_bar"].isel(time=0).sel(scale=32.0, method="nearest")[:, mid_idx].values





