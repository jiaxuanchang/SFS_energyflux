import numpy as np
import datetime
import scipy.signal as signal
import scipy.fft as fft
import xarray as xr
import os
import gc
from scipy.signal.windows import tukey

# ---------- Debug helpers ----------
def report(name, arr):
    """Print quick stats for an array."""
    if arr is None:
        print(f"[{name}] None")
        return
    a = np.asarray(arr)
    shape = a.shape
    n = a.size
    n_nan = np.isnan(a).sum()
    n_inf = np.isinf(a).sum()
    finite = a[np.isfinite(a)]
    vmin = np.nanmin(a) if np.isfinite(a).any() else np.nan
    vmax = np.nanmax(a) if np.isfinite(a).any() else np.nan
    print(f"[{name}] shape={shape}, finite={finite.size}/{n} "
          f"(nan={n_nan}, inf={n_inf}), min={vmin:.3e}, max={vmax:.3e}")

def assert_same_shape(a, b, namea="A", nameb="B"):
    if np.asarray(a).shape != np.asarray(b).shape:
        raise ValueError(f"Shape mismatch: {namea}{np.asarray(a).shape} vs {nameb}{np.asarray(b).shape}")
    

    # --- constants ---
g = 9.81
omega = 7.292115e-5   # Earth's rotation rate [1/s]
R_earth = 6_371_000.0 # [m]

# ---------- small utilities ----------
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) between two lat/lon arrays of identical shape."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2.0)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2.0)**2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))

def build_dx_dy_from_latlon(lat2d, lon2d):
    """
    Given 2-D lat, lon (num_lines, num_pixels), build (Dx, Dy) at interior points
    matched to centered differences. Returned arrays are (L-2, P-2).
    """
    # along-track distances (lines axis, interior rows)
    lat_up = lat2d[2:, 1:-1]
    lon_up = lon2d[2:, 1:-1]
    lat_dn = lat2d[:-2, 1:-1]
    lon_dn = lon2d[:-2, 1:-1]
    Dy = 0.5 * haversine_km(lat_up, lon_up, lat_dn, lon_dn) * 1000.0

    # cross-track distances (pixels axis, interior columns)
    lat_rt = lat2d[1:-1, 2:]
    lon_rt = lon2d[1:-1, 2:]
    lat_lt = lat2d[1:-1, :-2]
    lon_lt = lon2d[1:-1, :-2]
    Dx = 0.5 * haversine_km(lat_rt, lon_rt, lat_lt, lon_lt) * 1000.0
    return Dx, Dy



def geostrophic_from_ssh(ssh2d, lat2d, lon2d, Dx=None, Dy=None, debug=False):
    """
    Inputs:
      ssh2d, lat2d, lon2d: (L, P)
      Dx, Dy: (L-2, P-2) distances in meters (centered-diff spacing). If None, compute from lat/lon.
    Returns:
      ug, vg, f_c, beta_c, Dx, Dy, lat2d, lon2d
      where ug, vg are computed on *inner* interior (L-2, P-2) due to centered differences below.
    """

    if Dx is None or Dy is None:
        Dx, Dy = build_dx_dy_from_latlon(lat2d, lon2d)

    f = 2.0 * omega * np.sin(np.radians(lat2d))
    beta = 2.0 * omega * np.cos(np.radians(lat2d)) / R_earth

    # centered differences on interior interior: shrink by 1 on each side again
    dssh_dy = (ssh2d[2:, 1:-1] - ssh2d[:-2, 1:-1]) / (2.0 * Dy)
    dssh_dx = (ssh2d[1:-1, 2:] - ssh2d[1:-1, :-2]) / (2.0 * Dx)

    f_c    = f[1:-1, 1:-1]
    beta_c = beta[1:-1, 1:-1]
    lat_c  = lat2d[1:-1, 1:-1]
    lon_c  = lon2d[1:-1, 1:-1]

    # sanity checks
    assert_same_shape(dssh_dy, dssh_dx, "dssh_dy", "dssh_dx")
    assert_same_shape(dssh_dy, f_c, "dssh_dy", "f_c")
    assert np.isfinite(Dx).any() and np.isfinite(Dy).any(), "Dx/Dy all-NaN!"
    if debug:
        report("|f|", np.abs(f_c))
        print("[check] any |f| < 1e-6 ? ->", np.any(np.abs(f_c) < 1e-6))
        report("Dx (m)", Dx); report("Dy (m)", Dy)

    ug = -(g / f_c) * dssh_dy
    vg =  (g / f_c) * dssh_dx

    if debug:
        report("ug", ug); report("vg", vg)
    return ug, vg, f_c, beta_c, Dx, Dy, lat_c, lon_c


def calculate_diagnostics(u, v, Dx, Dy):
    """
    Calculate vorticity, strain, and Okubo-Weiss parameter from velocity fields u, v and grid spacing dx, dy.
    u, v: 2D velocity fields (Ny, Nx)
    dx, dy: grid spacing in x and y directions (can be 2D arrays of shape (Ny, Nx) or scalars)
    Returns:
    vorticity, total_strain, ow_param: 2D arrays of shape (Ny-2, Nx-2) containing the diagnostics
    """
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])
    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])

    # Vorticity 
    vorticity = dv_dx - du_dy
    
    # Strain
    sn = du_dx - dv_dy  # Normal strain
    ss = dv_dx + du_dy  # Shear strain
    total_strain = np.sqrt(sn**2 + ss**2)
    
    # Okubo-Weiss Parameter
    ow = total_strain**2 - vorticity**2
    
    return vorticity, total_strain, ow


def matlab_to_python_datetime(matlab_date):
    # Matlab date 734964 is about year 2012 
    # We use datetime.fromordinal to handle the conversion, and subtract the Matlab offset
    # Note: python's fromordinal(1) is 0001-01-01
    # Matlab's 1 is 0000-01-01, so we usually subtract 366
    return datetime.datetime.fromordinal(int(matlab_date)) + datetime.timedelta(days=-366)

def filter_1d_spatial_butterworth(field, sca, Dx, Dy, axis=0, order=1):
    """
    1D spatial Butterworth filter along a specific axis
    field:  2D array (Ny, Nx) to be filtered
    sca:   cut-off L (meters)
    Dx, Dy: grid spacing (meters)
    axis:   0 for along-track (Y), 1 for cross-track (X)
    """
    L = sca
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    delta_mean = dy_mean if axis == 0 else dx_mean
    f_nyquist = 1.0 / (2.0 * delta_mean)
    
    wn = (1.0 / L) / f_nyquist
    wn = min(max(wn, 0.001), 0.999) #????
    
    b, a = signal.butter(order, wn, btype='low')
    
    # make sure how to handle the boundary
    f_filtered = signal.filtfilt(b, a, field, axis=axis, padtype='odd')
    
    return f_filtered


def filter_2d_spatial_butterworth(field, sca, Dx, Dy, order=1):
    """
    2D spatial Butterworth filter (Filter in Y and X)
    field:  2D array (Ny, Nx) to be filtered 
    sca: cut-off L (i.e., 32000.0 m)
    Dx, Dy: grid spacing (meters)
    """
    L = sca  # your cut-off scale L (unit is meters)
    
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    # calculate Nyquist frequencies based on grid spacing
    f_nyquist_y = 1.0 / (2.0 * dy_mean)
    f_nyquist_x = 1.0 / (2.0 * dx_mean)
    
    wn_y = (1.0 / L) / f_nyquist_y
    wn_x = (1.0 / L) / f_nyquist_x
    
    # Wn must be between 0 and 1, so we clip it to a reasonable range
    wn_y = min(max(wn_y, 0.001), 0.999)
    wn_x = min(max(wn_x, 0.001), 0.999)

    # Y and X Butterworth filter coefficients 
    b_y, a_y = signal.butter(order, wn_y, btype='low')
    b_x, a_x = signal.butter(order, wn_x, btype='low')
    
    # apply Y and then X filter using filtfilt for zero-phase filtering
    f_y = signal.filtfilt(b_y, a_y, field, axis=0, padtype='odd')
    f_yx = signal.filtfilt(b_x, a_x, f_y, axis=1, padtype='odd')
    
    return f_yx

from scipy.ndimage import gaussian_filter

def filter_1d_spatial_gaussian(field, sca, Dx, Dy, axis=0):
    """
    1D spatial Gaussian filter along a specific axis.
    field:  2D array (Ny, Nx) to be filtered
    sca:   cut-off L (meters)
    Dx, Dy: grid spacing (meters)
    axis:   0 for along-track (Y), 1 for cross-track (X)
    """
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    sigma_y = (sca / (2 * np.pi * dy_mean)) if axis == 0 else 0.0
    sigma_x = (sca / (2 * np.pi * dx_mean)) if axis == 1 else 0.0
    
    # boundary: reflect. When sigma is 0 on an axis, NO filter on that axis. 
    return gaussian_filter(field, sigma=(sigma_y, sigma_x), mode='reflect')

def filter_2d_spatial_gaussian(field, sca, Dx, Dy):
    """
    2D spatial Gaussian filter.
    field:  2D array (Ny, Nx) to be filtered 
    sca: cut-off L (meters)
    Dx, Dy: grid spacing (meters)
    """
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    # convert L to sigma (grid points) for Gaussian filter
    # sigma = (L / sqrt(12)) / dx
    sigma_y = (sca / (2 * np.pi * dy_mean))
    sigma_x = (sca / (2 * np.pi * dx_mean))
    
    
    # use mode='reflect' to handle boundaries, which is often better for physical fields than 'constant' or 'nearest' 
    return gaussian_filter(field, sigma=(sigma_y, sigma_x), mode='reflect')

### DIDNT USE OPENCV KERNAL MASK. 1D COULD JUST LIKE A MOVING AVERAGE???
from scipy.ndimage import uniform_filter1d

def filter_1d_spatial_tophat(field, sca, Dx, Dy, axis=0):
    """
    1D spatial Top-hat (Boxcar) filter along a specific axis.
    field:  2D array (Ny, Nx) to be filtered
    sca:   cut-off diameter L (meters)
    Dx, Dy: grid spacing (meters)
    axis:   0 for along-track (Y), 1 for cross-track (X)
    """
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    delta_mean = dy_mean if axis == 0 else dx_mean
    
    size = int(np.round(sca / delta_mean))
    if size % 2 == 0:
        size += 1
    if size < 3: ## MAKE SURE IF WE USE IT?
        size = 3
        
    r = size // 2
    
    filtered = uniform_filter1d(field, size=size, axis=axis, mode='reflect')
    
    if axis == 0:
        filtered[:r, :] = np.nan
        filtered[-r:, :] = np.nan
    else:
        filtered[:, :r] = np.nan
        filtered[:, -r:] = np.nan
        
    return filtered


import cv2

def filter_2d_spatial_tophat(field, sca, Dx, Dy):
    """
    2D spatial Top-hat (circular boxcar) filter using scipy.ndimage.convolve.
    field:  2D array (Ny, Nx) to be filtered
    sca:    cut-off diameter L (i.e., ell, in meters)
    Dx, Dy: 2D grid spacing arrays (Ny, Nx) in meters
    """
    ell = sca 
    
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    # calculate the radius in pixels, and build a circular kernel 
    r_pixel = (ell / 2.0) / dy_mean # we choose dy_mean for radius calculation. 
    # This simplifies the kernel construction since we use a single radius for both dimensions.
    # if dx and dy are very different, may need to consider an elliptical kernel
    size = int(2 * r_pixel + 1)
    
    if size < 3: #### change this part #####
        size = 3 ## MAKE SURE IF WE USE IT?
        
    y, x = np.ogrid[-size//2 + 1 : size//2 + 1, -size//2 + 1 : size//2 + 1]
    kernel_mask = (x**2 + y**2 <= r_pixel**2).astype(float)
    
    if kernel_mask.sum() == 0:
        kernel_mask[size//2, size//2] = 1.0
        
    kernel = kernel_mask / kernel_mask.sum()
    
    # apply convolution with 'reflect' mode to handle boundaries gracefully.
    #filtered_field = convolve(field, kernel, mode='reflect')
    # OpenCV's filter2D can also be used for convolution, and it handles boundaries with various options. 
    # Here we use BORDER_REFLECT_101 which is similar to 'reflect' in scipy.
    filtered_field = cv2.filter2D(field, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
    
    r = size // 2
    
    if r > 0:
        # trim upper and lower boundary
        filtered_field[:r, :] = np.nan
        filtered_field[-r:, :] = np.nan
        
        # trim left and right boundary
        filtered_field[:, :r] = np.nan
        filtered_field[:, -r:] = np.nan

    return filtered_field


from scipy.ndimage import convolve  
def filter_2d_spatial_tophat_scipyndimage(field, sca, dx, dy):
    """
    2D spatial Top-hat (circular boxcar) filter using scipy.ndimage.convolve.
    field:  2D array (Ny, Nx) to be filtered
    sca:    cut-off diameter L (i.e., ell, in meters)
    dx, dy: 2D grid spacing arrays (Ny, Nx) in meters
    """
    ell = sca  
    
    dx_mean = np.nanmean(dx)
    dy_mean = np.nanmean(dy)
    
    r_pixel = (ell / 2.0) / dy_mean
    size = int(2 * r_pixel + 1)
    
    if size < 3:
        size = 3
        
    y, x = np.ogrid[-size//2 + 1 : size//2 + 1, -size//2 + 1 : size//2 + 1]
    kernel_mask = (x**2 + y**2 <= r_pixel**2).astype(float)
    
    if kernel_mask.sum() == 0:
        kernel_mask[size//2, size//2] = 1.0
        
    kernel = kernel_mask / kernel_mask.sum()
    
    filtered_field = convolve(field, kernel, mode='reflect')
    
    return filtered_field

from scipy.signal import convolve2d
def filter_2d_spatial_tophat_scipyconv2(field, sca, Dx, Dy):
    """
    2D spatial Top-hat filter using rigorous scipy.signal.convolve2d (float64).
    """
    ell = sca 
    dx_mean = np.nanmean(Dx)
    dy_mean = np.nanmean(Dy)
    
    r_pixel = (ell / 2.0) / dy_mean 
    size = int(2 * r_pixel + 1)
    if size < 3: 
        size = 3
        
    y, x = np.ogrid[-size//2 + 1 : size//2 + 1, -size//2 + 1 : size//2 + 1]
    kernel_mask = (x**2 + y**2 <= r_pixel**2).astype(np.float64) 
    
    if kernel_mask.sum() == 0:
        kernel_mask[size//2, size//2] = 1.0
        
    kernel = kernel_mask / kernel_mask.sum()
    
    filtered_field = convolve2d(field, kernel, mode='same', boundary='symm')
    
    r = size // 2
    if r > 0:
        filtered_field[:r, :] = np.nan
        filtered_field[-r:, :] = np.nan
        filtered_field[:, :r] = np.nan
        filtered_field[:, -r:] = np.nan
    
    return filtered_field

FILTER_REGISTRY = {
    "2d_spatial_gaussian": filter_2d_spatial_gaussian,
    "2d_spatial_butterworth": filter_2d_spatial_butterworth,
    "2d_spatial_tophat": filter_2d_spatial_tophat,
    "2d_spatial_tophat_scipyndimage": filter_2d_spatial_tophat_scipyndimage,
    "2d_spatial_tophat_scipyconv2": filter_2d_spatial_tophat_scipyconv2,
    "1d_spatial_gaussian": filter_1d_spatial_gaussian,
    "1d_spatial_butterworth": filter_1d_spatial_butterworth,
    "1d_spatial_tophat": filter_1d_spatial_tophat,
}

class SpectralFilterManager:
    """A manager class to handle spectral filtering for multiple fields and scales.
    Handles 2D spectral filters and 1D directional (along-track axis=0 / cross-track axis=1) filters.
    Computes FFT/FFT2 once, caches it, and applies different scales instantly.
    """
    def __init__(self, method_name, u_prime, v_prime, uu_prime, vv_prime, uv_prime, Dx, Dy, axis=0, alpha=0.2):
        self.method_name = method_name
        self.axis = axis
        self.dx = np.nanmean(Dx)
        self.dy = np.nanmean(Dy)
        self.ny, self.nx = u_prime.shape

        
        if "2d_spectral" in method_name:
            self.kx = 2.0 * np.pi * fft.fftfreq(self.nx, d=self.dx)
            self.ky = 2.0 * np.pi * fft.fftfreq(self.ny, d=self.dy)
            self.KX, self.KY = np.meshgrid(self.kx, self.ky)
            self.k_mag = np.sqrt(self.KX**2 + self.KY**2)

            # 2D Tukey window
            window_x = tukey(self.nx, alpha=alpha)
            window_y = tukey(self.ny, alpha=alpha)
            W_raw = np.outer(window_y, window_x)
            w_ecf = np.sqrt(np.mean(W_raw**2))
            W2d = W_raw / w_ecf
            self.is_2d_fft = True

            u_p  = u_prime  * W2d
            v_p  = v_prime  * W2d
        else:
            self.is_2d_fft = False
            u_p = np.zeros_like(u_prime)
            v_p = np.zeros_like(v_prime)

            if axis == 0:
                # along-track
                self.k = 2.0 * np.pi * fft.fftfreq(self.ny, d=self.dy)
                W_raw = tukey(self.ny, alpha=alpha)
                w_ecf = np.sqrt(np.mean(W_raw**2))
                # expand (ny, 1) into 2d, then match (ny, nx) 
                W1d = (W_raw / w_ecf)
                for j in range(self.nx):
                    u_col = u_prime[:, j] - np.mean(u_prime[:, j])
                    v_col = v_prime[:, j] - np.mean(v_prime[:, j])
                    
                    u_p[:, j] = u_col * W1d
                    v_p[:, j] = v_col * W1d

            else:
                # cross-track
                self.k = 2.0 * np.pi * fft.fftfreq(self.nx, d=self.dx)
                W_raw = tukey(self.nx, alpha=alpha)
                w_ecf = np.sqrt(np.mean(W_raw**2))
                # expand (1, nx) into 2d, then match (ny, nx)
                W1d = (W_raw / w_ecf)
                for i in range(self.ny):
                    u_row = u_prime[i, :] - np.mean(u_prime[i, :])
                    v_row = v_prime[i, :] - np.mean(v_prime[i, :])
                    
                    u_p[i, :] = u_row * W1d
                    v_p[i, :] = v_row * W1d
                    


        # FFT
        if self.is_2d_fft:
            self.FFT_DATA = {
                "u": fft.fft2(u_p), "v": fft.fft2(v_p), 
                "uu": fft.fft2(u_p*u_p), "vv": fft.fft2(v_p*v_p), "uv": fft.fft2(u_p*v_p)
            }
        else:
            # 1D FFT along asigned axis 
            self.FFT_DATA = {
                "u": fft.fft(u_p, axis=self.axis), "v": fft.fft(v_p, axis=self.axis), 
                "uu": fft.fft(u_p*u_p, axis=self.axis), "vv": fft.fft(v_p*v_p, axis=self.axis), "uv": fft.fft(u_p*v_p, axis=self.axis)
            }

    def get_filtered_field(self, field_name, L):
        """Call in the outside lopp with asigned L"""
        kc = 2.0 * np.pi / L
        
        # Filter Mask and make sure 1D dims match
        if "gaussian" in self.method_name:
            if self.is_2d_fft:
                filter_mask = np.exp(-0.5 * (self.k_mag / kc)**2)
            else:
                raw_mask = np.exp(-0.5 * (self.k / kc)**2)
                filter_mask = raw_mask[:, None] if self.axis == 0 else raw_mask[None, :]
                
        elif "boxcar" in self.method_name:
            if self.is_2d_fft:
                filter_mask = (self.k_mag <= kc).astype(float)
            else:
                raw_mask = (np.abs(self.k) <= kc).astype(float)
                filter_mask = raw_mask[:, None] if self.axis == 0 else raw_mask[None, :]
        else:
            raise ValueError(f"Unknown spectral filter method: {self.method_name}")

        # filtered spectral space data
        filtered_fft = self.FFT_DATA[field_name] * filter_mask
        
        # IFFT convert back to spatial space
        if self.is_2d_fft:
            return np.real(fft.ifft2(filtered_fft))
        else:
            return np.real(fft.ifft(filtered_fft, axis=self.axis))



def compute_sfs_energy_flux(ug, vg, lon2d, lat2d, Dx, Dy, 
                            sca=1.2, Lmin_m=1e3, Lmax_m=1e7,
                            debug=False, 
                            filter_method=None):
    """
    Compute the Subfilter-Scale (SFS) energy flux (Pi_L) 
    using the specified filter method (supports both 1D and 2D filters).
    
     Parameters:
    ug, vg       : 2d velocity fields, shape (Ny, Nx)
    lon2d, lat2d : 2d coordinate arrays, shape (Ny, Nx)
    Dx, Dy       : 2d grid spacing arrays, shape (Ny, Nx)
    sca    : scale growth rate (suggest 1.2 for denser scales)
    Lmin_m : minimum scale (meters)
    Lmax_m : maximum scale (meters)
    debug   : if True, print intermediate info for debugging
    filter_method : string, either 'butterworth' or 'gaussian'
    Returns:
    ds : xarray Dataset containing Pi_L and intermediate filtered fields at each scale
    """
    
    Ny, Nx = ug.shape

    if debug:
        Ly_est = float(np.nanmean(np.nansum(Dy, axis=0)))
        Lx_est = float(np.nanmean(np.nansum(Dx, axis=1)))
        print(f"[SFS Pipeline] Input Shape: Ny={Ny}, Nx={Nx}")
        print(f"[SFS Pipeline] Approx domain size: {Ly_est/1e3:.1f}x{Lx_est/1e3:.1f} km")

     # De-mean 
    u_prime = (ug - np.nanmean(ug))
    v_prime = (vg - np.nanmean(vg))
    uu_prime = u_prime**2
    vv_prime = v_prime**2
    uv_prime = u_prime * v_prime


    # Define filter functions based on the specified method
    if "spectral" in filter_method:
        # For spectral filters, we would need to implement a SpectralFilterManager that can handle the Fourier transforms and apply the filter in spectral space.
        spec_manager = SpectralFilterManager(filter_method, u_prime, v_prime, uu_prime, vv_prime, uv_prime, Dx, Dy, axis=0)
        u_filter  = lambda L: spec_manager.get_filtered_field("u", L)
        v_filter  = lambda L: spec_manager.get_filtered_field("v", L)
        uu_filter = lambda L: spec_manager.get_filtered_field("uu", L)
        vv_filter = lambda L: spec_manager.get_filtered_field("vv", L)
        uv_filter = lambda L: spec_manager.get_filtered_field("uv", L)
    else:
        # For spatial filters, we can directly use the functions defined above. We will look up the appropriate function from the FILTER_REGISTRY based on the filter_method string.
        if filter_method not in FILTER_REGISTRY:
            print(filter_method)
            raise ValueError(f"Unknown filter method: {filter_method}")
        spatial_func = FILTER_REGISTRY[filter_method]
        
        u_filter  = lambda L: spatial_func(u_prime,  L, Dx, Dy)
        v_filter  = lambda L: spatial_func(v_prime,  L, Dx, Dy)
        uu_filter = lambda L: spatial_func(uu_prime, L, Dx, Dy)
        vv_filter = lambda L: spatial_func(vv_prime, L, Dx, Dy)
        uv_filter = lambda L: spatial_func(uv_prime, L, Dx, Dy)

    # Define scales and Cutoff 
    nscale = int(np.log(Lmax_m / Lmin_m) / np.log(sca))
    scales = np.array([Lmin_m * (sca ** i) for i in range(nscale)])

    # Prepare lists to store results at each scale
    Ny_c, Nx_c = Ny - 2, Nx - 2

    # size: (nscale, Ny-2, Nx-2)
    pi_3d     = np.zeros((nscale, Ny_c, Nx_c))
    u_bar_3d  = np.zeros((nscale, Ny_c, Nx_c))
    v_bar_3d  = np.zeros((nscale, Ny_c, Nx_c))
    uu_bar_3d = np.zeros((nscale, Ny_c, Nx_c))
    vv_bar_3d = np.zeros((nscale, Ny_c, Nx_c))
    uv_bar_3d = np.zeros((nscale, Ny_c, Nx_c))

    # loop over scales
    for s_idx, L in enumerate(scales):
        # 
        u_bar  = u_filter(L)
        v_bar  = v_filter(L)
        uu_bar = uu_filter(L)
        vv_bar = vv_filter(L)
        uv_bar = uv_filter(L)

        # calculate subfilter-scale stresses
        tau_uu = uu_bar - u_bar**2
        tau_vv = vv_bar - v_bar**2
        tau_uv = uv_bar - u_bar*v_bar
        
        # calculate velocity gradients
        du_dy = (u_bar[2:, 1:-1] - u_bar[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
        du_dx = (u_bar[1:-1, 2:] - u_bar[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])
        
        dv_dy = (v_bar[2:, 1:-1] - v_bar[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
        dv_dx = (v_bar[1:-1, 2:] - v_bar[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])
        
        # calculate Pi_l = -tau_ij * S_ij
        term1 = tau_uu[1:-1, 1:-1] * du_dx
        term2 = tau_uv[1:-1, 1:-1] * (du_dy + dv_dx)
        term3 = tau_vv[1:-1, 1:-1] * dv_dy
        
        pi_l = -(term1 + term2 + term3)
        pi_3d[s_idx, :, :]     = pi_l
        u_bar_3d[s_idx, :, :]  = u_bar[1:-1, 1:-1]
        v_bar_3d[s_idx, :, :]  = v_bar[1:-1, 1:-1]
        uu_bar_3d[s_idx, :, :] = uu_bar[1:-1, 1:-1]
        vv_bar_3d[s_idx, :, :] = vv_bar[1:-1, 1:-1]
        uv_bar_3d[s_idx, :, :] = uv_bar[1:-1, 1:-1]


    lat2d_c = lat2d[1:-1, 1:-1]
    lon2d_c = lon2d[1:-1, 1:-1]

    ds = xr.Dataset(
        data_vars={
            "energy_flux": (("scale", "along_track", "cross_track"), pi_3d),
            "u_bar": (("scale", "along_track", "cross_track"), u_bar_3d),
            "v_bar": (("scale", "along_track", "cross_track"), v_bar_3d),
            "uu_bar": (("scale", "along_track", "cross_track"), uu_bar_3d),
            "vv_bar": (("scale", "along_track", "cross_track"), vv_bar_3d),
            "uv_bar": (("scale", "along_track", "cross_track"), uv_bar_3d),
        },
        coords={
            "scale": scales / 1000.0,  # convert m to km for storage
            "lat": (("along_track", "cross_track"), lat2d_c),
            "lon": (("along_track", "cross_track"), lon2d_c),
        }
    )

    
    return ds


def run_sfs_flux_pipeline(ds, ssh_var="ssha_noiseless",
                        Distx=None, Disty=None,
                        ntime=None,
                        sca=1.2,
                        Lmin_m=1e3, Lmax_m=1e7,
                        base_folder = None,
                        data_source = None,
                        filter_method = None,
                        debug=False):
    """
    ds: xarray.Dataset with dims:
        time, num_lines, num_pixels
      coords:
        latitude(num_lines, num_pixels), longitude(num_lines, num_pixels)
    Distx/Disty (optional): (num_lines, num_pixels) distances in meters. If None, computed from lat/lon.
    ntime (optional): if set, limits to first ntime time steps for testing.
    sca, Lmin_m, Lmax_m: parameters for spectral flux calculation (passed to compute_sfs_energy_flux)
    base_folder, data_source, filter_method: parameters for output organization. Results will be saved to 
                                             {base_folder}/{data_source}/{filter_method}/result_cycle_{cycle}.nc


    Returns: list of per-cycle results with keys "cycle" and "status" (either "saved" or "exists"). 
             Each saved cycle is written to disk immediately to manage memory usage.
    """
    
    if any(param is None for param in [base_folder, data_source, filter_method]):
        raise ValueError("Error: base_folder, data_source, and filter_method cannot be None. Please specify all parameters.")

    if ds["lat"].ndim == 1 and ds["lon"].ndim == 1:
        lat2d, lon2d = np.meshgrid(ds["lat"].values, ds["lon"].values, indexing='ij')
    elif ds["lat"].ndim == 2 and ds["lon"].ndim == 2:
        lat2d = ds["lat"].values
        lon2d = ds["lon"].values

    # quick checks
    if debug:
        print("=== DATASET QUICK CHECK ===")
        print("dims:", dict(ds.dims))
        #report("latitude", lat2d); report("longitude", lon2d)
        if "time" in ds:
            print("time:", ds["time"].values[:5], "...")

    #anom = ds[ssh_var] - ds[ssh_var].mean("time", skipna=True)

    output_dir = os.path.join(base_folder, data_source, filter_method)
    os.makedirs(output_dir, exist_ok=True)
    results = []

    #if ntime is not None:
    #    print(f"Limiting to first {ntime} time steps for testing.")
    #    anom = anom.isel(time=slice(0, ntime))

    ssh_data = ds[ssh_var]

    if ntime is not None:
        print(f"Limiting to first {ntime} time steps before computing mean.", flush=True)
        ssh_data = ssh_data.isel(time=slice(0, ntime))

    # For llc this skip nan is fine but for SWOT, this needs to confirm
    print("Computing temporal mean for SSH...", flush=True)
    ssh_mean = ssh_data.mean("time", skipna=False) 

    anom = ssh_data - ssh_mean
    print("Temporal mean computed! Ready to enter cycle loops.", flush=True)

    print("🚨 Actively loading all 10 time steps into RAM to bypass Dask...", flush=True)
    anom = anom.load() 

    time_np = ds["time"].values
    total_cycles = int(anom.sizes["time"])
    print(f"🎉 Entering cycle loops safely. Total cycles to process: {total_cycles}", flush=True)

    for ic in range(total_cycles): 
        cyc = int(time_np[ic])
    
        print(f"\n[Pipeline] Now processing Cycle {cyc} ({ic+1}/{total_cycles})...", flush=True)
        print(f"   --> [Step 1/3] Pulling data from disk for Cycle {cyc}...", flush=True)
        output_filename = os.path.join(output_dir, f"result_cycle_{cyc}.nc")
        if os.path.exists(output_filename):
            print(f"Cycle {cyc} already exists, skipping.") 
            results.append({"cycle": cyc, "status": "exists"})
            continue

        ssh_c = np.array(anom.isel(time=ic))  # (L, P)
        print(f"   --> [Step 2/3] Data for Cycle {cyc} loaded into RAM successfully!", flush=True)

        # geostrophy (uses interior-of-interior)
        Dx_in = None if Distx is None else np.array(Distx)[1:-1, 1:-1]
        Dy_in = None if Disty is None else np.array(Disty)[1:-1, 1:-1]
        # geostrophic_from_ssh will compute Dx/Dy if not provided, and will return the interior-matched Dx_c, Dy_c 
        # for later use in spectral flux calculation
        # since geostrophic_from_ssh uses centered differences, the returned ug/vg and f/beta are on the interior grid (L-2, P-2), 
        # and the returned lat_c/lon_c are also on that interior grid for consistency in later calculations
        ug, vg, f_c, beta_c, Dx_c, Dy_c, lat_c, lon_c = geostrophic_from_ssh(ssh_c, lat2d, lon2d, Dx=Dx_in, Dy=Dy_in, debug=debug)
        print(f"   --> [Step 3/3] Data for Cycle {cyc} calc geos successfully!", flush=True)

        # spectral flux calculation (on interior grid)
        # compute_sfs_energy_flux will apply the specified filter to ug/vg and compute Pi_L on the interior grid
        # L-4, P-4 because of the additional centered differences in the flux calculation, so the returned flux_pack will be on that smaller grid
        flux_pack = compute_sfs_energy_flux(ug, vg, lat2d=lat_c, lon2d=lon_c, 
                                            sca=sca, Lmin_m=Lmin_m, Lmax_m=Lmax_m, 
                                            filter_method=filter_method,
                                            Dx=Dx_c, Dy=Dy_c, debug=debug)
        

        vort, strain, ow_param = calculate_diagnostics(ug, vg, Dx_c, Dy_c)
        
        ug_c        = ug[1:-1, 1:-1]
        vg_c        = vg[1:-1, 1:-1]
        ssh_used    = ssh_c[1:-1, 1:-1][1:-1, 1:-1]
        Dx_final    = Dx_c[1:-1, 1:-1]
        Dy_final    = Dy_c[1:-1, 1:-1]
        lat_final   = lat_c[1:-1, 1:-1]
        lon_final   = lon_c[1:-1, 1:-1]
        f_final     = f_c[1:-1, 1:-1]
        beta_final  = beta_c[1:-1, 1:-1]
        
        cycle_ds = xr.Dataset(
            data_vars=dict(
                ug=(["along_track", "cross_track"], ug_c),
                vg=(["along_track", "cross_track"], vg_c),
                ssh_used=(["along_track", "cross_track"], ssh_used),
                vorticity=(["along_track", "cross_track"], vort),
                strain=(["along_track", "cross_track"], strain),
                ow=(["along_track", "cross_track"], ow_param),
                Dx_c=(["along_track", "cross_track"], Dx_final),
                Dy_c=(["along_track", "cross_track"], Dy_final),
                lat_c=(["along_track", "cross_track"], lat_final),
                lon_c=(["along_track", "cross_track"], lon_final),
                f_c=(["along_track", "cross_track"], f_final),
                beta_c=(["along_track", "cross_track"], beta_final),
            ),
            coords=dict(
                time=cyc
            )
        )

        if flux_pack is not None and isinstance(flux_pack, xr.Dataset):
            # xarray merge will automatically align on coordinates and combine variables
            cycle_ds = xr.merge([cycle_ds, flux_pack])

        # write to disk immediately after processing each cycle to avoid memory issues
        cycle_ds.to_netcdf(output_filename)
        print(f"Cycle {cyc} saved to {output_filename}")

        results.append({"cycle": cyc, "status": "saved"})

        # delete large arrays to free memory before next cycle
        del (ssh_c, ug, vg, f_c, beta_c, Dx_c, Dy_c, lat_c, lon_c,
             ug_c, vg_c, ssh_used, Dx_final, Dy_final, lat_final, lon_final, f_final, beta_final,
             flux_pack, vort, strain, ow_param, cycle_ds)
        gc.collect()

    return results

