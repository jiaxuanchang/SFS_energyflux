import numpy as np
import datetime
import scipy.signal as signal
import scipy.fft as fft
import xarray as xr
import os
import gc
import cv2
from scipy.signal.windows import tukey
from scipy.ndimage import gaussian_filter, uniform_filter1d, convolve
from scipy.signal import convolve2d

# --- constants ---
g = 9.81
omega = 7.292115e-5    # Earth's rotation rate [rad/s]
R_earth = 6_371_000.0  # [m]


# ---------- Debug helpers ----------
def report(name, arr):
    """Print quick stats for an array."""
    if arr is None:
        print(f"[{name}] None")
        return
    a = np.asarray(arr)
    n = a.size
    n_nan = np.isnan(a).sum()
    n_inf = np.isinf(a).sum()
    finite = a[np.isfinite(a)]
    vmin = np.nanmin(a) if np.isfinite(a).any() else np.nan
    vmax = np.nanmax(a) if np.isfinite(a).any() else np.nan
    print(f"[{name}] shape={a.shape}, finite={finite.size}/{n} "
          f"(nan={n_nan}, inf={n_inf}), min={vmin:.3e}, max={vmax:.3e}")


def assert_same_shape(a, b, namea="A", nameb="B"):
    if np.asarray(a).shape != np.asarray(b).shape:
        raise ValueError(f"Shape mismatch: {namea}{np.asarray(a).shape} vs {nameb}{np.asarray(b).shape}")


# ---------- Grid utilities ----------
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) between two lat/lon arrays of identical shape."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2.0)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2.0)**2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))


def build_dx_dy_from_latlon(lat2d, lon2d):
    """
    Compute centered-difference grid spacing from 2D lat/lon arrays.
    Inputs:  lat2d, lon2d (L, P)
    Returns: Dx, Dy (L-2, P-2) in meters
    """
    Dy = 0.5 * haversine_km(lat2d[2:, 1:-1], lon2d[2:, 1:-1],
                             lat2d[:-2, 1:-1], lon2d[:-2, 1:-1]) * 1000.0
    Dx = 0.5 * haversine_km(lat2d[1:-1, 2:], lon2d[1:-1, 2:],
                             lat2d[1:-1, :-2], lon2d[1:-1, :-2]) * 1000.0
    return Dx, Dy


def geostrophic_from_ssh(ssh2d, lat2d, lon2d, Dx=None, Dy=None, debug=False):
    """
    Compute geostrophic velocities from SSH using centered differences.
    Inputs:
      ssh2d, lat2d, lon2d : (L, P)
      Dx, Dy              : (L-2, P-2) grid spacing in meters. If None, computed from lat/lon.
    Returns:
      ug, vg, f_c, beta_c, Dx, Dy, lat_c, lon_c — all on interior grid (L-2, P-2)
    """
    if Dx is None or Dy is None:
        Dx, Dy = build_dx_dy_from_latlon(lat2d, lon2d)

    f    = 2.0 * omega * np.sin(np.radians(lat2d))
    beta = 2.0 * omega * np.cos(np.radians(lat2d)) / R_earth

    dssh_dy = (ssh2d[2:, 1:-1] - ssh2d[:-2, 1:-1]) / (2.0 * Dy)
    dssh_dx = (ssh2d[1:-1, 2:] - ssh2d[1:-1, :-2]) / (2.0 * Dx)

    f_c    = f[1:-1, 1:-1]
    beta_c = beta[1:-1, 1:-1]
    lat_c  = lat2d[1:-1, 1:-1]
    lon_c  = lon2d[1:-1, 1:-1]

    assert_same_shape(dssh_dy, dssh_dx, "dssh_dy", "dssh_dx")
    assert_same_shape(dssh_dy, f_c, "dssh_dy", "f_c")
    assert np.isfinite(Dx).any() and np.isfinite(Dy).any(), "Dx/Dy all-NaN!"

    if debug:
        report("|f|", np.abs(f_c))
        print("[check] any |f| < 1e-6 ? ->", np.any(np.abs(f_c) < 1e-6))
        report("Dx (m)", Dx)
        report("Dy (m)", Dy)

    ug = -(g / f_c) * dssh_dy
    vg =  (g / f_c) * dssh_dx

    if debug:
        report("ug", ug)
        report("vg", vg)

    return ug, vg, f_c, beta_c, Dx, Dy, lat_c, lon_c


def calculate_diagnostics(u, v, Dx, Dy):
    """
    Compute vorticity, total strain, and Okubo-Weiss parameter.
    u, v   : (Ny, Nx) velocity fields
    Dx, Dy : (Ny, Nx) grid spacing in meters
    Returns vorticity, total_strain, ow_param : (Ny-2, Nx-2)
    """
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])
    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])

    vorticity    = dv_dx - du_dy
    sn           = du_dx - dv_dy   # normal strain
    ss           = dv_dx + du_dy   # shear strain
    total_strain = np.sqrt(sn**2 + ss**2)
    ow           = total_strain**2 - vorticity**2

    return vorticity, total_strain, ow


def matlab_to_python_datetime(matlab_date):
    # Matlab datenum offset: day 1 = 0000-01-01; Python ordinal 1 = 0001-01-01
    return datetime.datetime.fromordinal(int(matlab_date)) + datetime.timedelta(days=-366)


# ---------- Spatial filters ----------

def filter_1d_spatial_butterworth(field, sca, Dx, Dy, axis=0, order=1):
    """
    1D zero-phase Butterworth low-pass filter along one axis.
    sca  : cutoff scale (meters)
    axis : 0 = along-track, 1 = cross-track
    """
    delta_mean = np.nanmean(Dy) if axis == 0 else np.nanmean(Dx)
    wn = np.clip(2.0 * delta_mean / sca, 0.001, 0.999)  # normalized cutoff; butter() requires (0, 1)
    b, a = signal.butter(order, wn, btype='low')
    return signal.filtfilt(b, a, field, axis=axis, padtype='odd')


def filter_2d_spatial_butterworth(field, sca, Dx, Dy, order=1):
    """
    2D zero-phase Butterworth low-pass filter (applied sequentially: Y then X).
    sca : cutoff scale (meters)
    """
    wn_y = np.clip(2.0 * np.nanmean(Dy) / sca, 0.001, 0.999)
    wn_x = np.clip(2.0 * np.nanmean(Dx) / sca, 0.001, 0.999)
    b_y, a_y = signal.butter(order, wn_y, btype='low')
    b_x, a_x = signal.butter(order, wn_x, btype='low')
    f_y = signal.filtfilt(b_y, a_y, field, axis=0, padtype='odd')
    return signal.filtfilt(b_x, a_x, f_y, axis=1, padtype='odd')


def filter_1d_spatial_gaussian(field, sca, Dx, Dy, axis=0):
    """
    1D Gaussian low-pass filter along one axis.
    sca  : cutoff scale L (meters); sigma = L / (2π * dx)
    axis : 0 = along-track, 1 = cross-track
    """
    sigma_y = sca / (2 * np.pi * np.nanmean(Dy)) if axis == 0 else 0.0
    sigma_x = sca / (2 * np.pi * np.nanmean(Dx)) if axis == 1 else 0.0
    return gaussian_filter(field, sigma=(sigma_y, sigma_x), mode='reflect')


def filter_2d_spatial_gaussian(field, sca, Dx, Dy):
    """
    2D Gaussian low-pass filter.
    sca : cutoff scale L (meters); sigma = L / (2π * dx)
    """
    sigma_y = sca / (2 * np.pi * np.nanmean(Dy))
    sigma_x = sca / (2 * np.pi * np.nanmean(Dx))
    return gaussian_filter(field, sigma=(sigma_y, sigma_x), mode='reflect')


def filter_1d_spatial_tophat(field, sca, Dx, Dy, axis=0):
    """
    1D top-hat (boxcar) filter along one axis.
    sca  : cutoff diameter (meters)
    axis : 0 = along-track, 1 = cross-track
    Boundary points within half the kernel width are set to NaN.
    """
    delta_mean = np.nanmean(Dy) if axis == 0 else np.nanmean(Dx)
    size = int(np.round(sca / delta_mean))
    if size % 2 == 0:
        size += 1
    size = max(size, 3)
    r = size // 2

    filtered = uniform_filter1d(field, size=size, axis=axis, mode='reflect')

    if axis == 0:
        filtered[:r, :] = np.nan
        filtered[-r:, :] = np.nan
    else:
        filtered[:, :r] = np.nan
        filtered[:, -r:] = np.nan

    return filtered


def _build_circular_kernel(sca, dy_mean):
    """
    Build a normalized circular top-hat convolution kernel.
    Size is forced odd so the kernel is symmetric about the center pixel.
    Returns (kernel, r) where r = size // 2 is the half-width in pixels.
    """
    r_pixel = (sca / 2.0) / dy_mean
    size = max(int(2 * r_pixel + 1), 3)
    if size % 2 == 0:
        size += 1
    # ogrid[-size//2 : size//2+1] gives exactly `size` points centered at 0
    y, x = np.ogrid[-size//2 : size//2 + 1, -size//2 : size//2 + 1]
    mask = (x**2 + y**2 <= r_pixel**2).astype(float)
    if mask.sum() == 0:
        mask[size//2, size//2] = 1.0
    return mask / mask.sum(), size // 2


def filter_2d_spatial_tophat(field, sca, Dx, Dy):
    """
    2D circular top-hat filter using OpenCV filter2D.
    sca : cutoff diameter (meters)
    Boundary points within half the kernel width are set to NaN.
    """
    kernel, r = _build_circular_kernel(sca, np.nanmean(Dy))
    filtered = cv2.filter2D(field, ddepth=-1, kernel=kernel,
                            borderType=cv2.BORDER_REFLECT_101)
    if r > 0:
        filtered[:r, :]  = np.nan
        filtered[-r:, :] = np.nan
        filtered[:, :r]  = np.nan
        filtered[:, -r:] = np.nan
    return filtered


def filter_2d_spatial_tophat_scipyndimage(field, sca, dx, dy):
    """
    2D circular top-hat filter using scipy.ndimage.convolve.
    sca : cutoff diameter (meters)
    """
    kernel, _ = _build_circular_kernel(sca, np.nanmean(dy))
    return convolve(field, kernel, mode='reflect')


def filter_2d_spatial_tophat_scipyconv2(field, sca, Dx, Dy):
    """
    2D circular top-hat filter using scipy.signal.convolve2d (float64).
    sca : cutoff diameter (meters)
    Boundary points within half the kernel width are set to NaN.
    """
    kernel, r = _build_circular_kernel(sca, np.nanmean(Dy))
    filtered = convolve2d(field.astype(np.float64), kernel.astype(np.float64),
                          mode='same', boundary='symm')
    if r > 0:
        filtered[:r, :]  = np.nan
        filtered[-r:, :] = np.nan
        filtered[:, :r]  = np.nan
        filtered[:, -r:] = np.nan
    return filtered


FILTER_REGISTRY = {
    "2d_spatial_gaussian":            filter_2d_spatial_gaussian,
    "2d_spatial_butterworth":         filter_2d_spatial_butterworth,
    "2d_spatial_tophat":              filter_2d_spatial_tophat,
    "2d_spatial_tophat_scipyndimage": filter_2d_spatial_tophat_scipyndimage,
    "2d_spatial_tophat_scipyconv2":   filter_2d_spatial_tophat_scipyconv2,
    "1d_spatial_gaussian":            filter_1d_spatial_gaussian,
    "1d_spatial_butterworth":         filter_1d_spatial_butterworth,
    "1d_spatial_tophat":              filter_1d_spatial_tophat,
}


class SpectralFilterManager:
    """
    FFT-based spectral filter manager for SFS energy flux computation.

    FFTs of all required fields are computed once at initialization.
    get_filtered_field() applies different cutoff scales without re-transforming.

    Supports:
      - 2D spectral filters (method name contains "2d_spectral")
      - 1D directional filters (axis=0 along-track, axis=1 cross-track)

    Windowing: a Tukey window is applied once to both linear (u, v) and
    quadratic (uu, vv, uv) terms after per-axis demeaning, so all terms
    see the same window weight (avoids W² bias on quadratic terms).
    """
    def __init__(self, method_name, u_prime, v_prime, Dx, Dy, axis=0, alpha=0.2):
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
            self.is_2d_fft = True

            W_raw = np.outer(tukey(self.ny, alpha=alpha), tukey(self.nx, alpha=alpha))
            W2d = W_raw / np.sqrt(np.mean(W_raw**2))  # energy-corrected window

            # Apply W once to linear and quadratic terms for consistent treatment
            u_p  = u_prime * W2d
            v_p  = v_prime * W2d
            uu_p = (u_prime ** 2) * W2d
            vv_p = (v_prime ** 2) * W2d
            uv_p = (u_prime * v_prime) * W2d

            self.FFT_DATA = {
                "u":  fft.fft2(u_p),
                "v":  fft.fft2(v_p),
                "uu": fft.fft2(uu_p),
                "vv": fft.fft2(vv_p),
                "uv": fft.fft2(uv_p),
            }

        else:
            self.is_2d_fft = False

            if axis == 0:
                self.k = 2.0 * np.pi * fft.fftfreq(self.ny, d=self.dy)
                W_raw = tukey(self.ny, alpha=alpha)
                # Per-column demeaning to reduce spectral leakage along the filter axis
                u_col = u_prime - u_prime.mean(axis=0, keepdims=True)
                v_col = v_prime - v_prime.mean(axis=0, keepdims=True)
                W_bc = W_raw[:, np.newaxis]
            else:
                self.k = 2.0 * np.pi * fft.fftfreq(self.nx, d=self.dx)
                W_raw = tukey(self.nx, alpha=alpha)
                # Per-row demeaning
                u_col = u_prime - u_prime.mean(axis=1, keepdims=True)
                v_col = v_prime - v_prime.mean(axis=1, keepdims=True)
                W_bc = W_raw[np.newaxis, :]

            W_bc = W_bc / np.sqrt(np.mean(W_raw**2))  # energy-corrected window

            # Apply W once to linear and quadratic terms for consistent treatment
            u_p  = u_col * W_bc
            v_p  = v_col * W_bc
            uu_p = (u_col ** 2) * W_bc
            vv_p = (v_col ** 2) * W_bc
            uv_p = (u_col * v_col) * W_bc

            self.FFT_DATA = {
                "u":  fft.fft(u_p,  axis=self.axis),
                "v":  fft.fft(v_p,  axis=self.axis),
                "uu": fft.fft(uu_p, axis=self.axis),
                "vv": fft.fft(vv_p, axis=self.axis),
                "uv": fft.fft(uv_p, axis=self.axis),
            }

    def get_filtered_field(self, field_name, L):
        """Apply spectral low-pass at cutoff scale L (meters); return real-space result."""
        kc = 2.0 * np.pi / L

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

        filtered_fft = self.FFT_DATA[field_name] * filter_mask

        if self.is_2d_fft:
            return np.real(fft.ifft2(filtered_fft))
        else:
            return np.real(fft.ifft(filtered_fft, axis=self.axis))


def compute_sfs_energy_flux(ug, vg, lon2d, lat2d, Dx, Dy,
                            sca=1.2, Lmin_m=1e3, Lmax_m=1e7,
                            debug=False,
                            filter_method=None):
    """
    Compute Sub-Filter-Scale (SFS) energy flux Pi_L across a range of scales.

    Parameters:
      ug, vg       : geostrophic velocity fields (Ny, Nx)
      lon2d, lat2d : coordinate arrays (Ny, Nx)
      Dx, Dy       : grid spacing arrays (Ny, Nx) in meters
      sca          : scale growth factor (e.g. 1.2 gives ~17 scales per decade)
      Lmin_m       : minimum cutoff scale (meters)
      Lmax_m       : maximum cutoff scale (meters)
      filter_method: key from FILTER_REGISTRY or spectral method name

    Returns:
      xr.Dataset with energy_flux and filtered fields at each scale (nscale, Ny-2, Nx-2)
    """
    Ny, Nx = ug.shape

    if debug:
        Ly_est = float(np.nanmean(np.nansum(Dy, axis=0)))
        Lx_est = float(np.nanmean(np.nansum(Dx, axis=1)))
        print(f"[SFS] Input: Ny={Ny}, Nx={Nx}, domain ~{Ly_est/1e3:.1f}x{Lx_est/1e3:.1f} km")

    # Global demeaning before filtering
    u_prime = ug - np.nanmean(ug)
    v_prime = vg - np.nanmean(vg)

    if "spectral" in filter_method:
        spec_manager = SpectralFilterManager(filter_method, u_prime, v_prime, Dx, Dy, axis=0)
        u_filter  = lambda L: spec_manager.get_filtered_field("u",  L)
        v_filter  = lambda L: spec_manager.get_filtered_field("v",  L)
        uu_filter = lambda L: spec_manager.get_filtered_field("uu", L)
        vv_filter = lambda L: spec_manager.get_filtered_field("vv", L)
        uv_filter = lambda L: spec_manager.get_filtered_field("uv", L)
    else:
        if filter_method not in FILTER_REGISTRY:
            raise ValueError(f"Unknown filter method: {filter_method}")
        spatial_func = FILTER_REGISTRY[filter_method]
        uu_prime = u_prime ** 2
        vv_prime = v_prime ** 2
        uv_prime = u_prime * v_prime
        u_filter  = lambda L: spatial_func(u_prime,  L, Dx, Dy)
        v_filter  = lambda L: spatial_func(v_prime,  L, Dx, Dy)
        uu_filter = lambda L: spatial_func(uu_prime, L, Dx, Dy)
        vv_filter = lambda L: spatial_func(vv_prime, L, Dx, Dy)
        uv_filter = lambda L: spatial_func(uv_prime, L, Dx, Dy)

    # Log-spaced cutoff scales
    nscale = int(np.log(Lmax_m / Lmin_m) / np.log(sca))
    scales = np.array([Lmin_m * (sca ** i) for i in range(nscale)])

    Ny_c, Nx_c = Ny - 2, Nx - 2
    pi_3d     = np.zeros((nscale, Ny_c, Nx_c))
    u_bar_3d  = np.zeros((nscale, Ny_c, Nx_c))
    v_bar_3d  = np.zeros((nscale, Ny_c, Nx_c))
    uu_bar_3d = np.zeros((nscale, Ny_c, Nx_c))
    vv_bar_3d = np.zeros((nscale, Ny_c, Nx_c))
    uv_bar_3d = np.zeros((nscale, Ny_c, Nx_c))

    for s_idx, L in enumerate(scales):
        u_bar  = u_filter(L)
        v_bar  = v_filter(L)
        uu_bar = uu_filter(L)
        vv_bar = vv_filter(L)
        uv_bar = uv_filter(L)

        # SFS stress tensor: tau_ij = bar(u_i u_j) - bar(u_i) bar(u_j)
        tau_uu = uu_bar - u_bar ** 2
        tau_vv = vv_bar - v_bar ** 2
        tau_uv = uv_bar - u_bar * v_bar

        # Velocity gradients via centered differences on interior
        du_dy = (u_bar[2:, 1:-1] - u_bar[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
        du_dx = (u_bar[1:-1, 2:] - u_bar[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])
        dv_dy = (v_bar[2:, 1:-1] - v_bar[:-2, 1:-1]) / (2.0 * Dy[1:-1, 1:-1])
        dv_dx = (v_bar[1:-1, 2:] - v_bar[1:-1, :-2]) / (2.0 * Dx[1:-1, 1:-1])

        # Pi_L = -tau_ij S_ij (energy flux to sub-filter scales)
        pi_l = -(tau_uu[1:-1, 1:-1] * du_dx
                 + tau_uv[1:-1, 1:-1] * (du_dy + dv_dx)
                 + tau_vv[1:-1, 1:-1] * dv_dy)

        pi_3d[s_idx]     = pi_l
        u_bar_3d[s_idx]  = u_bar[1:-1, 1:-1]
        v_bar_3d[s_idx]  = v_bar[1:-1, 1:-1]
        uu_bar_3d[s_idx] = uu_bar[1:-1, 1:-1]
        vv_bar_3d[s_idx] = vv_bar[1:-1, 1:-1]
        uv_bar_3d[s_idx] = uv_bar[1:-1, 1:-1]

    lat2d_c = lat2d[1:-1, 1:-1]
    lon2d_c = lon2d[1:-1, 1:-1]

    ds = xr.Dataset(
        data_vars={
            "energy_flux": (("scale", "along_track", "cross_track"), pi_3d),
            "u_bar":       (("scale", "along_track", "cross_track"), u_bar_3d),
            "v_bar":       (("scale", "along_track", "cross_track"), v_bar_3d),
            "uu_bar":      (("scale", "along_track", "cross_track"), uu_bar_3d),
            "vv_bar":      (("scale", "along_track", "cross_track"), vv_bar_3d),
            "uv_bar":      (("scale", "along_track", "cross_track"), uv_bar_3d),
        },
        coords={
            "scale": scales / 1000.0,  # convert to km
            "lat":   (("along_track", "cross_track"), lat2d_c),
            "lon":   (("along_track", "cross_track"), lon2d_c),
        }
    )

    return ds


def run_sfs_flux_pipeline(ds, ssh_var="ssha_noiseless",
                          Distx=None, Disty=None,
                          ntime=None,
                          sca=1.2,
                          Lmin_m=1e3, Lmax_m=1e7,
                          base_folder=None,
                          data_source=None,
                          filter_method=None,
                          debug=False):
    """
    Run the full SFS energy flux pipeline over all time cycles.

    Parameters:
      ds          : xarray.Dataset with dims (time, num_lines, num_pixels)
                    and 2D coords lat, lon
      ssh_var     : variable name for SSH in ds
      Distx/Disty : (num_lines, num_pixels) grid spacing in meters.
                    If None, computed from lat/lon.
      ntime       : limit to first ntime time steps (for testing)
      sca, Lmin_m, Lmax_m : scale parameters passed to compute_sfs_energy_flux
      base_folder, data_source, filter_method : output saved to
                    {base_folder}/{data_source}/{filter_method}/result_cycle_{cycle}.nc

    Returns:
      list of dicts with keys "cycle" and "status" ("saved" or "exists")
    """
    if any(param is None for param in [base_folder, data_source, filter_method]):
        raise ValueError("base_folder, data_source, and filter_method cannot be None.")

    if ds["lat"].ndim == 1 and ds["lon"].ndim == 1:
        lat2d, lon2d = np.meshgrid(ds["lat"].values, ds["lon"].values, indexing='ij')
    elif ds["lat"].ndim == 2 and ds["lon"].ndim == 2:
        lat2d = ds["lat"].values
        lon2d = ds["lon"].values

    if debug:
        print("=== DATASET QUICK CHECK ===")
        print("dims:", dict(ds.dims))
        if "time" in ds:
            print("time:", ds["time"].values[:5], "...")

    output_dir = os.path.join(base_folder, data_source, filter_method)
    os.makedirs(output_dir, exist_ok=True)
    results = []

    ssh_data = ds[ssh_var]
    if ntime is not None:
        print(f"Limiting to first {ntime} time steps.", flush=True)
        ssh_data = ssh_data.isel(time=slice(0, ntime))

    # skipna=False preserves the NaN mask consistently across all cycles
    print("Computing temporal mean for SSH...", flush=True)
    ssh_mean = ssh_data.mean("time", skipna=False)
    anom = ssh_data - ssh_mean

    print("Loading SSH anomaly into RAM...", flush=True)
    anom = anom.load()

    time_np      = ds["time"].values
    total_cycles = int(anom.sizes["time"])
    print(f"Ready. Total cycles to process: {total_cycles}", flush=True)

    for ic in range(total_cycles):
        cyc = int(time_np[ic])
        print(f"\n[Pipeline] Cycle {cyc} ({ic+1}/{total_cycles})", flush=True)

        output_filename = os.path.join(output_dir, f"result_cycle_{cyc}.nc")
        if os.path.exists(output_filename):
            print(f"  Cycle {cyc} already exists, skipping.")
            results.append({"cycle": cyc, "status": "exists"})
            continue

        print(f"  [1/3] Loading data...", flush=True)
        ssh_c = np.array(anom.isel(time=ic))  # (L, P)

        print(f"  [2/3] Computing geostrophic velocities...", flush=True)
        Dx_in = None if Distx is None else np.array(Distx)[1:-1, 1:-1]
        Dy_in = None if Disty is None else np.array(Disty)[1:-1, 1:-1]
        ug, vg, f_c, beta_c, Dx_c, Dy_c, lat_c, lon_c = geostrophic_from_ssh(
            ssh_c, lat2d, lon2d, Dx=Dx_in, Dy=Dy_in, debug=debug)

        print(f"  [3/3] Computing SFS energy flux...", flush=True)
        flux_pack = compute_sfs_energy_flux(
            ug, vg, lat2d=lat_c, lon2d=lon_c,
            sca=sca, Lmin_m=Lmin_m, Lmax_m=Lmax_m,
            filter_method=filter_method,
            Dx=Dx_c, Dy=Dy_c, debug=debug)

        vort, strain, ow_param = calculate_diagnostics(ug, vg, Dx_c, Dy_c)

        # Trim to innermost grid: 2 layers from geostrophy + 2 from flux gradients = 4 total
        ug_c       = ug[1:-1, 1:-1]
        vg_c       = vg[1:-1, 1:-1]
        ssh_used   = ssh_c[1:-1, 1:-1][1:-1, 1:-1]
        Dx_final   = Dx_c[1:-1, 1:-1]
        Dy_final   = Dy_c[1:-1, 1:-1]
        lat_final  = lat_c[1:-1, 1:-1]
        lon_final  = lon_c[1:-1, 1:-1]
        f_final    = f_c[1:-1, 1:-1]
        beta_final = beta_c[1:-1, 1:-1]

        cycle_ds = xr.Dataset(
            data_vars=dict(
                ug        =(["along_track", "cross_track"], ug_c),
                vg        =(["along_track", "cross_track"], vg_c),
                ssh_used  =(["along_track", "cross_track"], ssh_used),
                vorticity =(["along_track", "cross_track"], vort),
                strain    =(["along_track", "cross_track"], strain),
                ow        =(["along_track", "cross_track"], ow_param),
                Dx_c      =(["along_track", "cross_track"], Dx_final),
                Dy_c      =(["along_track", "cross_track"], Dy_final),
                lat_c     =(["along_track", "cross_track"], lat_final),
                lon_c     =(["along_track", "cross_track"], lon_final),
                f_c       =(["along_track", "cross_track"], f_final),
                beta_c    =(["along_track", "cross_track"], beta_final),
            ),
            coords=dict(time=cyc)
        )

        if flux_pack is not None and isinstance(flux_pack, xr.Dataset):
            cycle_ds = xr.merge([cycle_ds, flux_pack])

        cycle_ds.to_netcdf(output_filename)
        print(f"  Saved: {output_filename}")
        results.append({"cycle": cyc, "status": "saved"})

        del (ssh_c, ug, vg, f_c, beta_c, Dx_c, Dy_c, lat_c, lon_c,
             ug_c, vg_c, ssh_used, Dx_final, Dy_final, lat_final, lon_final,
             f_final, beta_final, flux_pack, vort, strain, ow_param, cycle_ds)
        gc.collect()

    return results
