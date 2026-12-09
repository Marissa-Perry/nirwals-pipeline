# ---------------------------------------------------------------------------- #
'''
SALT NIRWALS science pipeline:
- nirwalsreduce controls the science reduction of NIRWALS exposures
'''
# ---------------------------------------------------------------------------- #

# Standard library imports
import os
import sys
import time
import glob
import copy
from datetime import datetime

# numpy import
import numpy as np
# scipy imports
from scipy.signal import find_peaks
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
from scipy.interpolate import make_smoothing_spline
# astropy imports
from astropy.io import fits
from astropy.stats import sigma_clip, mad_std
# matplotlib imports
import matplotlib.pyplot as plt
import matplotlib.gridspec as grid
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import EllipseCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Local application imports
# - saltutility.keys
from .....saltutility.keys import key_values
from .....saltutility.keys import key_values_id
# - saltutility.dirs
from .....saltutility.dirs import make_directory
# - saltutility.files
from .....saltutility.files import load_log_file
from .....saltutility.files import load_json_file
from .....saltutility.files import dump_json_file
# - saltutility.logging
from .....saltutility.logging import logging

# Application imports
# - functions
from ...functions import Fit1D
from ...functions import air_to_vac
from ...functions import get_evenly_spaced_array
# - primary
from ...primary.primary_reductions import set_dark_file
# - spectroscopy.ifu
from ...spectroscopy.ifu import extract_fibres
from ...spectroscopy.ifu import get_plot_dir
from ...spectroscopy.ifu import plot_flat_fielding
from ...spectroscopy.ifu import set_fibre
from ...spectroscopy.ifu import set_fibre_array
# - spectroscopy.spectrograph
from ...spectroscopy.spectrograph import set_spectrograph
# - spectroscopy.spectrum
from ...spectroscopy.spectrum import artificial_spectrum
# - spectroscopy.wavelength (wavelength calibration utilities)
from ...spectroscopy.wavelength import fit_zero_point
# - spectroscopy.wavelength (wavelength calibration utilities)
from ...spectroscopy.wavelength import calculate_wavelength_fit
# - spectroscopy.wavelength.WavelengthFit
from ...spectroscopy.wavelength.WavelengthFit import WavelengthFit

# ---------------------------------------------------------------------------- #

MYNAME = 'nirwalsreduce'

# ---------------------------------------------------------------------------- #

# Primary fits extension
PRIMARY = 'Primary'
# Science fits extension
SCI = 'SCI'
# Science error fits extension
ERR = 'ERR'
# Bad pixel map fits extension
BPM = 'BPM'
# Good pixel count fits extension
GPCNT = 'GPCNT'
# Spectral resolution fits extension
SPECRES = 'SPECRES'
# Observation log file
OBSLOG = '{0}{1}OBSLOG.fits'
# Observation date format for SALT data archive directory
OBSDATE = '{0}/{1}'
# Wavelength decimal precision
DEC = 8
# Default kernel to convolve arrays
KERN = [0, -1, -2, -3, -2, -1, 0, 1, 2, 3, 2, 1, 0]
# Superflat smoothing spline: follows the lamp shape on >~200 A scales, so narrower response features (e.g. filter) are flat-fielded
SUPERFLAT_LAM = 1e6
# Skyline-residual chi axis range in the sky-subtraction diagnostic plots
CHI_LIM = 2.

# ---------------------------------------------------------------------------- #
def reduce_data(obs_date, log_file, **kwargs):
# ---------------------------------------------------------------------------- #

    '''
    Control the science reduction of NIR exposures. The processing steps are
    determined from the relevant parameters.

    obs_date    : Observation date [CCYYMMDD] <str>
    log_file    : Log file <str>
    kwargs      : Various keyword arguments <dict>
    '''

    # Set current module object
    me = sys.modules[__name__]

    # Check if 'params' is not a dictionary
    if not isinstance(kwargs['params'], dict):
        # Set parameter file name
        params_file = os.path.join(kwargs['param_dir'], kwargs['params'])
        # Load parameters (JSON input file)
        params = load_json_file(params_file)
        # Set parameters in keyword arguments
        kwargs['params'] = params

    # Set SALT data archive directory with observation date format
    saltdata_dir = os.path.join(kwargs['saltdata_dir'], OBSDATE)
    # Set date directory
    date_dir = kwargs['work_dir']
    # Set data work directory
    data_dir = kwargs['params']['data_dir']
    # Set main work (output) directory
    wrk_dir = os.path.join(data_dir, kwargs['params']['wrk_dir'])
    # Set output sub directories from keyword arguments
    sub_dirs = kwargs['params']['sub_dirs']
    # Set product data work directory
    prd_dir = os.path.join(data_dir, 'product')
    # Set config directory from keyword arguments
    config_dir = kwargs['config_dir']

    # Set with stdout indicator
    with_ = kwargs['with_stdout']
    # Set only stdout indicator
    only_ = kwargs['only_stdout']

    # Start log
    with logging(log_file, with_stdout=with_, only_stdout=only_) as log:

        # Check if product directory for observation date doesn't exist
        if not os.path.isdir(prd_dir):
            # Add message to log
            msg = '{0} -- No data'.format(MYNAME.upper())
            log.message(msg)
            # Get out!
            return

        # Set observation log file name
        obslog_name = OBSLOG.format(kwargs['params']['raw_prefix'], obs_date)
        # Add product directory to observation log file name
        obslog_file = os.path.join(prd_dir, obslog_name)
        # Check observation log file
        if not os.path.isfile(obslog_file):
            # Add message to log
            msg = '{0} -- No observation log\n'.format(MYNAME.upper())
            log.message(msg)
            # No observation log file... Get out!
            return
        # Load observation log of instrument files
        obslog = load_log_file(obslog_file, 'OBSLOG')
        # Get all files, observation modes, detector modes and exposure types
        all_files = obslog.field('FILENAME')
        exp_types = obslog.field('OBSTYPE')

        # Loop for task action(s)...
        for action in kwargs['actions']:

            # Check action status
            if action['status'] != 1:
                # Move on!
                continue

            # Check if action has specific parameters
            if action['params']:
                # Add action specific parameters to keyword arguments
                kwargs['params'] = {**kwargs['params'], **action['params']}

            # Set reduce config file name
            config_file = kwargs['params']['config']
            # Add config directory config file name
            config_file = os.path.join(config_dir, config_file)
            # Load reduce (work) config (JSON input file)
            config_r = load_json_file(config_file)

            # Set exposure type associated with this action
            exp_type = config_r[action['name']]['exp_type']
            # Set mask for exposure type
            e_mask = exp_types==exp_type
            # Get raw file names for file mask
            raw_names = all_files[e_mask]

            # If raw files exist...
            if raw_names.size > 0:
                # Set product file prefix
                prefix = kwargs['params']['prd_prefix']
                # Add product file prefix to file names
                prd_names = ['{0}{1}'.format(prefix, f) for f in raw_names]
                # Add product data work directory path to product file names
                prd_files = [os.path.join(prd_dir, f) for f in prd_names]

                # Set observation date in reduce config
                config_r['obs_date'] = obs_date
                # Set exposure type in reduce config
                config_r['exp_type'] = exp_type.lower()
                # Set recalc indicator in reduce config
                config_r['recalc'] = kwargs['params']['recalc']
                # Set raw prefix in reduce config
                config_r['raw_prefix'] = kwargs['params']['raw_prefix']

                # Set SALT data archive directory in reduce config
                config_r['saltdata_dir'] = saltdata_dir
                # Set config directory in reduce config
                config_r['config_dir'] = config_dir
                # Set date directory in reduce config
                config_r['date_dir'] = date_dir
                # Set product directory (with date directory) in reduce config
                config_r['prd_dir'] = prd_dir
                # Set work directory in reduce config
                config_r['wrk_dir'] = wrk_dir

                # Set db fibre traces config file
                config_file = os.path.join(config_dir, config_r['fibre_traces_db'])
                # Update db fibre traces config file in reduce config
                config_r['fibre_traces_db'] = config_file
                # Set work fibre traces config file
                config_file = os.path.join(wrk_dir, config_r['fibre_traces_wrk'])
                # Update work fibre traces config file in reduce config
                config_r['fibre_traces_wrk'] = config_file

                # Set spectrograph config file
                config_file = os.path.join(config_dir, config_r['spectrograph'])
                # Set spectrograph config file in reduce config
                config_r['spectrograph'] = config_file
                # Set db wavelength solutions config file
                config_file = os.path.join(config_dir, config_r['solutions_db'])
                # Update db wavelength solutions file in reduce config
                config_r['solutions_db'] = config_file
                # Set work wavelength solutions config file
                config_file = os.path.join(wrk_dir, config_r['solutions_wrk'])
                # Update work wavelength solutions file in reduce config
                config_r['solutions_wrk'] = config_file
                # Set work exposures file
                exp_file = os.path.join(wrk_dir, config_r['exposures_wrk'])
                # Update work exposures in reduce config
                config_r['exposures_wrk'] = exp_file

                # Make work directory (in needed)
                make_directory(wrk_dir)
                # Add work directory path to output directory
                out_dir = os.path.join(wrk_dir, sub_dirs[exp_type])
                # Make work output directory
                make_directory(out_dir)
                # Set output directory in reduce config
                config_r['output']['dir'] = out_dir

                # Add message to log
                msg = '{0} -- Reduce {1} files:\n'
                log.message(msg.format(MYNAME.upper(), exp_type.lower()))

                # Call action procedure dynamically
                getattr(me, action['name'])(config_r, prd_files, log)

            else:
                # Add message to log
                msg = '{0} -- Reduce {1} files: No data\n'
                log.message(msg.format(MYNAME.upper(), exp_type.lower()))

    return

# ---------------------------------------------------------------------------- #
def reduce_arc(config_r, fits_files, log):
# ---------------------------------------------------------------------------- #

    # Set raw prefix and observation date
    raw_prefix, obs_date = config_r['raw_prefix'], config_r['obs_date']
    # Set wildcard for combined arc file(s)
    wildcard = '{0}{1}Arc*.fits'.format(raw_prefix, obs_date)
    # Add product data directory to wildcard
    wildcard = os.path.join(config_r['prd_dir'], wildcard)
    # Get combined arc file(s) with wildcard in product data directory
    combined_files = sorted(glob.glob(wildcard))
    # Prepend combined arc files BEFORE other arc files
    fits_files = combined_files + fits_files

    # Reduce arc product fits files
    reduce_files(config_r, fits_files, log)

    return

# ---------------------------------------------------------------------------- #
def reduce_sky(config_r, fits_files, log):
# ---------------------------------------------------------------------------- #

    # Reduce sky product fits files
    reduce_files(config_r, fits_files, log)

    return

# ---------------------------------------------------------------------------- #
def reduce_object(config_r, fits_files, log):
# ---------------------------------------------------------------------------- #

    # Reduce science product fits files
    reduce_files(config_r, fits_files, log)

    return

# ---------------------------------------------------------------------------- #
def reduce_files(config_r, fits_files, log):
# ---------------------------------------------------------------------------- #

    # Set exposures
    set_exposures(config_r)
    # Initialise fibres config dictionary
    config_f = {}
    # Load db fibre traces config (JSON input file) dictionary
    config_f['db'] = load_json_file(config_r['fibre_traces_db'])
    # Load work fibre traces config (JSON input file) dictionary
    config_f['wrk'] = load_json_file(config_r['fibre_traces_wrk'])
    # Set wavelength solutions
    solutions = set_wavelength_solutions(config_r)

    # Loop for product fits files...
    for fits_file in fits_files:

        # Set fits name (without full path)
        fits_name = os.path.basename(fits_file)
        # Initialise work dictionary as a copy of reduce config
        work = config_r.copy()
        # Set fits file name (without extension) in work dictionary
        work['file'] = os.path.splitext(fits_name)[0]

        # Add message to log
        now = datetime.now().strftime('%H:%M:%S')
        msg = ' {0} ({1})\n'.format(fits_name, now)
        log.message(msg, with_header=False)

        # Open product science fits file
        with fits.open(fits_file, mode='readonly') as hdu:

            # Set exposure config ids
            set_exposure_config_ids(hdu, work)

            # Check if exposure type is arc, i.e., reference spectrum
            if work['exp_type'] == 'arc' and work['check_combined_solution']:
                # Check if solution already exists for a combined arc
                found = check_combined_arc_solution(fits_name, solutions, work)
                # Check found indicator
                if found:
                    # Add message to log
                    msg = (' - combined arc solution ({0}) found!\n'
                           ).format(work['wrk_config'])
                    log.message(msg, with_header=False)
                    # We'll go with the combined solution, so move on!
                    continue

            # Set fibre traces
            traces = set_fibre_traces(config_f, work, log)
            # Check traces dictionary
            if not traces:
                # Add message to log
                msg = (' - fibre traces ({0}) not found!\n'
                       ).format(work['db_config'])
                log.message(msg, with_header=False)
                # Move on!
                continue

            # Set flat field file with the exposure filter
            match_flat_filter(hdu, work, log)

            # Set other work variables
            set_other_work_variables(hdu, traces, work)
            # Initialise good pixels dictionary in work dictionary
            work['good_pixels'] = {}
            # Extract fibres
            fibres = extract_fibres_from_image(hdu, traces, work, log)

            # Check if exposure type is arc, i.e., reference spectrum
            if work['exp_type'] == 'arc':
                # Reduce reference (arc) exposure
                reduce_reference(hdu, solutions, traces, fibres, work, log)

            else:
                # Reduce science (sky and object) exposure
                reduce_science(hdu, solutions, traces, fibres, work, log)

        # Beautify log
        log.message('', with_header=False)

    # Link exposure files to proposal directory
    link_exposure_files(work, log)
    # Dump exposures dictionary
    dump_exposures(work, log)

    # Dump wavelength solutions after arc (creates them) and after sky (adds SPECRES)
    if config_r['exp_type'] in ('arc', 'sky'):
        dump_wavelength_solutions(solutions, work, log)

    # Beautify log
    log.message('', with_header=False)

    return

# ---------------------------------------------------------------------------- #
def set_exposures(config_r):
# ---------------------------------------------------------------------------- #

    # Load exposures dictionary (JSON input file)
    exposures = load_json_file(config_r['exposures_wrk'])
    # Check if exposures dictionary is None
    if exposures is None:
        # Initialise exposures dictionary with exposure type being processed
        exposures = {config_r['exp_type']: {}}

    else:
        # Re-initialise exposure type being processed
        exposures[config_r['exp_type']] = {}

    # Update exposures dictionary in reduce config
    config_r['exposures'] = exposures

    return

# ---------------------------------------------------------------------------- #
def set_wavelength_solutions(config_r):
# ---------------------------------------------------------------------------- #

    # Initialise solutions
    solutions = {}
    # Set 'empty' solutions dictionary
    empty = {'obs_date': config_r['obs_date'], 'solutions': {}}
    # Load db wavelength solutions config (JSON input file)
    solutions['db'] = load_json_file(config_r['solutions_db'])
    # Load work wavelength solutions config (JSON input file)
    solutions['wrk'] = load_json_file(config_r['solutions_wrk'], default=empty)

    # Check if exposure type is arc, i.e., reference spectrum, and recalc
    if config_r['exp_type'] == 'arc' and config_r['recalc']:
        # Re-initialise work wavelength solutions config
        solutions['wrk'] = empty

    return solutions

# ---------------------------------------------------------------------------- #
def set_exposure_config_ids(hdu, work):
# ---------------------------------------------------------------------------- #

    # Loop for exposure config key lists...
    for key, key_list in work['config_key']['lists'].items():

        # Get exposure config key value dictionary
        key_dict = key_values(hdu, key_list, include_blank=False)
        # Set exposure config id in work dictionary
        work[key] = key_values_id(work['config_key']['frmts'], key_dict)

    # Check if work config id is not in exposures dictionary for exposure type
    if work['wrk_config'] not in work['exposures'][work['exp_type']]:
        # Initialise exposures list for work config id
        work['exposures'][work['exp_type']][work['wrk_config']] = {}

    return

# ---------------------------------------------------------------------------- #
def check_combined_arc_solution(fits_name, solutions, work):
# ---------------------------------------------------------------------------- #

    # Initialise found indicator: False
    found = False

    # Set combined arc file name (without file extension)
    combined_arc = '{0}{1}Arc{2}'.format(
        work['raw_prefix'], work['obs_date'], work['wrk_config'])

    # Check if current exposure is not combined arc
    if os.path.splitext(fits_name)[0] != combined_arc:
        # Check if solution exists for work config id
        if work['wrk_config'] in solutions['wrk']['solutions'].keys():
            # Set work solution for work config id
            solution = solutions['wrk']['solutions'][work['wrk_config']]
            # Check if solution is for combined arc
            if solution['reference'] == combined_arc:
                # Set found indicator: True
                found = True

    return found

# ---------------------------------------------------------------------------- #
def set_fibre_traces(config_f, work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - set fibre traces'
    log.message(msg, with_header=False)

    # Initialise traces dictionary
    traces_dict = {}
    # Set exposure config id as db config id
    config = work['db_config']

    # Check if exposure config id is in work fibre traces
    if config_f['wrk'] and config in config_f['wrk']['traces'].keys():
        # Set existing fibre traces dictionary for db config id
        traces_dict = config_f['wrk']['traces'][config]

    # Else check if exposure config id is in db fibre traces
    elif config_f['db'] and config in config_f['db']['traces'].keys():
        # Set dates for db config
        dates = sorted(config_f['db']['traces'][config], reverse=True)
        # Set date <= work observation date
        date = next((o for o in dates if o <= work['obs_date']), None)
        # Check date <= work observation date not found
        if not date:
            # Re-sort dates for db config
            dates = sorted(config_f['db']['traces'][config], reverse=False)
            # Set date > work observation date
            date = next((o for o in dates if o > work['obs_date']), None)

        # Check if date was found
        if date:
            # Load archive fibre traces dictionary
            archive = load_archive_dictionary(
                date, work['fibre_traces_wrk'], work)
            # Check archive dictionary
            if archive and config in archive['traces'].keys():
                # Set archive fibre traces dictionary for db config id
                traces_dict = archive['traces'][config]

    # Check traces dictionary
    if traces_dict:
        # Add message to log
        msg = '   - set for key: {0}'.format(config)
        log.message(msg, with_header=False)
        # Set traces as the fibres dictionary
        traces = traces_dict['fibres']
        # Set flat field image file name
        flat_file = traces_dict['reference']
        # Add message to log
        msg = '   - set flat field file: {0}'.format(flat_file)
        log.message(msg, with_header=False)
        # Add product directory to file name
        flat_file = os.path.join(work['prd_dir'], flat_file)
        # Set flat field image file name in work dictionary
        work['flat']['reference'] = flat_file

    else:
        # Set empty traces
        traces = {}

    return traces

# ---------------------------------------------------------------------------- #
def match_flat_filter(hdu, work, log):
# ---------------------------------------------------------------------------- #

    # Set exposure filter (camera filter wheel)
    cfw = hdu[PRIMARY].header.get('CFW')
    # Set traces flat field file
    flat_file = work['flat']['reference']

    # Check if traces flat field filter matches exposure filter
    if cfw is None or fits.getheader(flat_file).get('CFW') == cfw:
        return

    # Loop for same-night flat field files...
    for candidate in sorted(glob.glob(os.path.join(os.path.dirname(flat_file), '*Flat[0-9]*.fits'))):
        with fits.open(candidate, mode='readonly') as fltlist:
            # Set flat field db config id
            key_dict = key_values(fltlist, work['config_key']['lists']['db_config'], include_blank=False)
            config = key_values_id(work['config_key']['frmts'], key_dict)
            # Check flat field config id and filter
            if config == work['db_config'] and fltlist[PRIMARY].header.get('CFW') == cfw:
                # Add message to log
                msg = '   - set flat field file: {0} (matches {1})'.format(os.path.basename(candidate), cfw)
                log.message(msg, with_header=False)
                # Set flat field image file name in work dictionary
                work['flat']['reference'] = candidate
                return

    # Add message to log
    msg = '   - WARNING: no flat field file matches {0}; keeping {1}'.format(cfw, os.path.basename(flat_file))
    log.message(msg, with_header=False)

    return

# ---------------------------------------------------------------------------- #
def set_other_work_variables(hdu, traces, work):
# ---------------------------------------------------------------------------- #

    # Set dispersion axis (0=vertical, 1=horizontal)
    work['axis'] = hdu[PRIMARY].header['DISPAXIS']
    # Set data shape (rows and columns)
    work['rows'], work['cols'] = hdu[SCI].data.shape
    # Set 1D wavelength pixel (columns) array
    work['p'] = np.arange(work['cols'], dtype=np.float32)
    # Set spatial pixel (fibre rows) array
    work['r'] = np.zeros(work['nr_of_fibres'], dtype=np.float32)
    # Set wavelength zero points array
    work['zps'] = np.zeros(work['nr_of_fibres'], dtype=np.float32)
    # Set slit id for 'centre' fibre id
    work['slit_id'] = traces[work['centre_id']]['slit_id']

    return


# ---------------------------------------------------------------------------- #
def set_read_noise(hdu, work):
# ---------------------------------------------------------------------------- #
    '''
    Select per-pixel read noise [e-] by nearest EXPTIME from config lookup.
    '''
    exp_time = hdu[PRIMARY].header['EXPTIME']  # exp time from header
    read_noise_map = work['extract']['read_noise_electrons']  # read noise as a function of exp time computed during up-the-ramp sampling in pre-processing. 
    exp_times = np.array([float(k) for k in read_noise_map.keys()])  # get list of exp times
    closest_exp_idx = np.argmin(np.abs(exp_times - exp_time))  # get closest one
    closest_exp = exp_times[closest_exp_idx] 
    read_noise = read_noise_map[str(int(closest_exp))]  # get associated read noise
    return read_noise


# ---------------------------------------------------------------------------- #
def extract_fibres_from_image(hdu, traces, work, log):
# ---------------------------------------------------------------------------- #

    '''
    hdu: <list> opened fits list of data units
    traces: <dictionary> fibre traces dictionary
    work: <dictionary> work dictionary

    return: <dictionary> extracted fibres and good pixels dictionaries
    '''

    # Check if debug
    if work['debug']:
        # Load previously extratced fibres (if any)
        fibres = load_extracted_fibres(work)
        # Check extracted fibres
        if fibres:
            # All done! Return extracted fibres dictionary...
            return fibres

    # Set science image
    sci = hdu[SCI].data.copy()

    # Set good-pixel mask
    bpm = hdu[BPM].data.copy()
    gpm = np.ones(bpm.shape, dtype=np.float32)
    if work['apply_gpm']:
        gpm[bpm == 1] = 0.

    # Subtract the scattered light (fit to the gaps outside the fibre apertures)
    scatter = np.zeros(sci.shape, dtype=np.float32)
    # skip scattered light correction for arcs since they only need line centers
    if work['exp_type'] != 'arc':
        scatter, gap, points = fit_scattered_light(sci, gpm, traces, work)
        scattered_light_plot(work, sci, gap, scatter, points)
        sci -= scatter
        # Add message to log
        msg = ' - subtract scattered light: median {0:.3f} counts/s/px'.format(np.median(scatter))
        log.message(msg, with_header=False)
        # Add scattered light subtracted header key
        value = time.asctime(time.localtime())
        hdu['Primary'].header['SCATSUB'] = (value, 'Scattered light subtracted')

    # saving science image without bad-pixel masking for optimal extraction
    sci_unmasked = sci.copy()
    # science image with bad-pixel masking
    sci *= gpm

    # save extraction method and what type of flat fielding to apply
    method = work.get('extract_method', 'optimal')  # default to optimal if not set
    flat_type = work['flat']['type'][work['exp_type']]

    # Initialise flat field / continuum fit image as None
    flt = None
    # Check if flat exposure is needed for extraction
    need_flat = (flat_type == 'flat') or (method == 'optimal')
    if need_flat and (work['flat']['reference'] is not None):

        # Open flat field image file
        with fits.open(work['flat']['reference'], mode='readonly') as fltlist:
            # Set flat field image
            flt = fltlist[SCI].data.copy()
        # Subtract the flat's own scattered light
        flt_scatter, _, _ = fit_scattered_light(flt, gpm, traces, work)
        flt -= flt_scatter
        # Add message to log
        msg = ' - subtract scattered light (flat): median {0:.1f} counts/s/px'.format(np.median(flt_scatter))
        log.message(msg, with_header=False)
        # Flat with bad pixels interpolated along each row: superflat free of bad-pixel losses
        flt_filled = flt.copy()
        cols = np.arange(flt.shape[1])
        for r in np.flatnonzero(((gpm == 0).any(axis=1)) & ((gpm != 0).sum(axis=1) > 1)):
            good = gpm[r] != 0
            flt_filled[r, ~good] = np.interp(cols[~good], cols[good], flt[r, good])
        # Set flat field with gpm applied
        flt *= gpm

    # initialise dark-rate image
    dark_rate = None
    # Check if dark rate is needed (optimal extraction)
    need_dark = (method == 'optimal')
    if need_dark and (work['flat']['reference'] is not None):
        prd_dir = os.path.dirname(work['flat']['reference'])
        exp_time = hdu[PRIMARY].header['EXPTIME']
        dark_file = set_dark_file(exp_time, prd_dir, work['obs_date'])
        # Open matching master dark file
        with fits.open(dark_file) as dh:
            dark_rate = np.asarray(dh[SCI].data, dtype=np.float32)
        # ensure non-negative dark rate
        dark_rate = np.clip(dark_rate, 0.0, None)

    # set gain and read noise -- GAIN in the header is unreliable (see work['extract'] notes)
    gain = work['extract']['gain_default']
    read_noise = set_read_noise(hdu, work)
    exptime = hdu[PRIMARY].header['EXPTIME']

    # fiber extraction
    fibres, good_pixels, variances, flat_spectra = extract_fibres(sci, sci_unmasked, gpm, flt, dark_rate, scatter, traces, gain, read_noise, exptime, work, log)

    # Set good pixels, per-pixel variance, and extracted flat dictionaries in work dictionary
    work['good_pixels'] = good_pixels
    work['variances'] = variances
    work['flat_spectra'] = flat_spectra
    # Bad-pixel-filled flat over the same apertures, for the superflat
    work['flat_spectra_filled'] = {fid: set_fibre_array(flt_filled, *set_fibre(traces[fid], work), work) for fid in flat_spectra}

    # Check if debug
    if work['debug']:
        # Dump extracted fibres to file
        dump_extracted_fibres(fibres, work)

    return fibres

# ---------------------------------------------------------------------------- #
def fit_scattered_light(image, gpm, traces, work):
# ---------------------------------------------------------------------------- #
    '''
    Smooth 2D model of the scattered light, fit to the detector pixels outside all fibre apertures
    (gaps between v-groove blocks and beyond the outermost fibres).

    return: <array> scattered-light image, <array> gap pixel mask
    '''
    rows, cols = image.shape

    # Pixels at least 3 px outside every fibre aperture
    margin = 3
    covered = np.zeros(image.shape, dtype=bool)
    col_idx = np.arange(cols)
    # Loop for fibre traces...
    for fibre in traces.values():
        # Skip catalog placeholders without traces
        if len(fibre['lower_trace']) == 0:
            continue
        l_rows = Fit1D([], [], coef=fibre['lower_trace'], **work['trace']['fit'])(work['p'])
        u_rows = Fit1D([], [], coef=fibre['upper_trace'], **work['trace']['fit'])(work['p'])
        r_lo = np.floor(l_rows - margin).astype(int)
        r_hi = np.ceil(u_rows + margin).astype(int)
        # Flag the aperture (+ margin) rows in every column
        for k in range(int((r_hi - r_lo).max()) + 1):
            r = r_lo + k
            inside = (r <= r_hi) & (r >= 0) & (r < rows)
            covered[r[inside], col_idx[inside]] = True
    gap = ~covered & (gpm != 0)
    # Exclude the 4 reference pixel rows and columns at the detector edges
    gap[:4], gap[-4:], gap[:, :4], gap[:, -4:] = False, False, False, False

    # Median of the gap pixels in each row, in bins of 32 columns (rows with at least half the bin)
    bin_w = 32
    pr, pc, pv = [], [], []
    for c0 in range(0, cols, bin_w):
        g = gap[:, c0:c0 + bin_w]
        use = g.sum(axis=1) >= bin_w // 2
        if not use.any():
            continue
        r = np.flatnonzero(use)
        v = np.nanmedian(np.where(g[use], image[use, c0:c0 + bin_w], np.nan), axis=1)
        # One point per gap (contiguous rows), so wide gaps do not outweigh narrow ones
        gap_id = np.cumsum(np.r_[0, np.diff(r) > 1])
        for k in np.unique(gap_id):
            pr.append(r[gap_id == k].mean())
            pv.append(np.median(v[gap_id == k]))
            pc.append(c0 + 0.5 * (g.shape[1] - 1))
    pr, pc, pv = np.array(pr), np.array(pc), np.array(pv)

    # Polynomial surface: order 2 across the slit (rows), 6 along the dispersion (columns)
    ny, nx = 2, 6
    y = 2. * pr / (rows - 1) - 1.
    x = 2. * pc / (cols - 1) - 1.
    A = np.column_stack([y ** i * x ** j for i in range(ny + 1) for j in range(nx + 1)])
    use = np.isfinite(pv)
    points = {'row': pr, 'col': pc, 'value': pv, 'used': use}
    # Too few gap points to fit: no scattered light subtracted
    if use.sum() <= A.shape[1]:
        return np.zeros(image.shape, dtype=np.float32), gap, points
    # Iterative 3-sigma clipping of the binned points
    for _ in range(3):
        # Points in the final fit
        points['used'] = use
        coef = np.linalg.lstsq(A[use], pv[use], rcond=None)[0]
        resid = pv - np.dot(A, coef)
        keep = use & (np.abs(resid) <= 3 * mad_std(resid[use]))
        if np.array_equal(keep, use):
            break
        use = keep

    # Model image: rows x coefficients x columns
    Y = np.vstack([np.linspace(-1., 1., rows) ** i for i in range(ny + 1)]).T
    X = np.vstack([np.linspace(-1., 1., cols) ** j for j in range(nx + 1)]).T
    model = np.dot(np.dot(Y, coef.reshape(ny + 1, nx + 1)), X.T)
    # Reference pixels hold no light: no scattered light there
    model[:4], model[-4:], model[:, :4], model[:, -4:] = 0., 0., 0., 0.

    return model.astype(np.float32), gap, points

# ---------------------------------------------------------------------------- #
def scattered_light_plot(work, image, gap, model, points):
# ---------------------------------------------------------------------------- #
    '''
    Top: cross-dispersion profile of the exposure, gap pixels and scattered-light model (median of the central columns).
    Middle: dispersion profile of each gap (fit points, clipped points excluded) and the model at the same rows.
    Bottom: residuals (exposure - model) of the fit points on the detector [counts / s], over the flat field.
    '''
    rows, cols = image.shape
    row_idx, col_idx = np.arange(rows), np.arange(cols)
    centre = slice(cols // 2 - 128, cols // 2 + 128)
    gap_image = np.where(gap, image, np.nan)
    gap_rows = gap[:, centre].any(axis=1)
    model_color = '#6399bb'

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 13), gridspec_kw={'hspace': 0.55})

    # Across the slit
    ax1.plot(row_idx, np.nanmedian(image[:, centre], axis=1), color='grey', lw=0.5)
    ax1.scatter(row_idx[gap_rows], np.nanmedian(gap_image[gap_rows, centre], axis=1), s=6, color='black', zorder=3, label='gap pixels')
    ax1.plot(row_idx, np.median(model[:, centre], axis=1), color=model_color, lw=1.5, zorder=4, label='scattered-light model')
    ax1.set_ylim(min(0., np.min(model[:, centre])), 4 * np.max(model[:, centre]))
    ax1.set_xlabel('row [pixel]', fontsize=15, labelpad=15)
    ax1.set_ylabel('counts / s', fontsize=15, labelpad=15)
    ax1.set_title('cross-dispersion profile (median of central {0} columns)'.format(centre.stop - centre.start), fontsize=15, pad=15)
    ax1.legend(fontsize=11, loc='upper right')

    # Along the dispersion: each gap (contiguous gap rows in at least 10% of columns), coloured by row
    r = np.flatnonzero(gap.mean(axis=1) >= 0.1)
    gap_id = np.cumsum(np.r_[0, np.diff(r) > 1])
    n_gaps = gap_id.max() + 1 if r.size else 0
    # Points in the fit (clipped points excluded)
    used = points['used']
    pr, pc, pv = points['row'][used], points['col'][used], points['value'][used]
    curves = []
    for k in range(n_gaps):
        g_rows = r[gap_id == k]
        color = plt.cm.rainbow(k / max(n_gaps - 1, 1))
        in_gap = (pr >= g_rows[0]) & (pr <= g_rows[-1])
        # Model where the gap has pixels
        fit = np.where(gap[g_rows].any(axis=0), np.median(model[g_rows], axis=0), np.nan)
        ax2.scatter(pc[in_gap], pv[in_gap], s=12, color=color, alpha=0.4, edgecolors='none')
        ax2.plot(col_idx, fit, color=color, lw=1.5, label='rows {0}-{1}'.format(g_rows[0], g_rows[-1]))
        curves.append(fit)
    if curves:
        lo, hi = np.nanmin(curves), np.nanmax(curves)
        ax2.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax2.set_xlabel('column [pixel]', fontsize=15, labelpad=15)
    ax2.set_ylabel('counts / s', fontsize=15, labelpad=15)
    ax2.set_title('dispersion profile per gap (median over every 32 columns)', fontsize=15, pad=15)
    ax2.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1.0))

    # Residual of the fit points on the detector [counts / s]
    resid = pv - model[np.round(pr).astype(int), np.round(pc).astype(int)]
    # Flat field underneath
    if work['flat']['reference'] is not None:
        with fits.open(work['flat']['reference'], mode='readonly') as fltlist:
            flt = fltlist[SCI].data
        vmin, vmax = np.nanpercentile(flt[4:-4, 4:-4], [1, 99])
        ax3.imshow(flt, origin='lower', cmap='Greys_r', vmin=vmin, vmax=vmax, extent=[0, cols, 0, rows], aspect='auto', alpha=0.35)
    lim = np.nanpercentile(np.abs(resid), 99) if np.isfinite(resid).any() else 0.01
    sc = ax3.scatter(pc, pr, c=resid, s=10, marker='o', cmap='berlin', vmin=-lim, vmax=lim)
    cb = fig.colorbar(sc, ax=ax3, pad=0.02)
    cb.set_label('residual [counts / s]', fontsize=12, labelpad=12)
    # Pad the limits so the slit-end rows are visible
    ax3.set_xlim(-0.02 * cols, 1.02 * cols)
    ax3.set_ylim(-0.04 * rows, 1.04 * rows)
    ax3.set_xlabel('column [pixel]', fontsize=15, labelpad=15)
    ax3.set_ylabel('row [pixel]', fontsize=15, labelpad=15)
    ax3.set_title('V-groove block gap residuals (exp - model)', fontsize=15, pad=15)

    plot_dir = get_plot_dir(work, 'scattered_light')
    png_file = '{0}_scattered_light.png'.format(work['file'])
    fig.savefig(os.path.join(plot_dir, png_file), dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

    return


# ---------------------------------------------------------------------------- #
def load_extracted_fibres(work):
# ---------------------------------------------------------------------------- #

    # Initialise extracted fibres dictionary
    fibres = {}

    # Set extracted fibres output file name (JSON file)
    fibres_file = '{0}_extracted.json'.format(work['file'])
    # Add output directory to extracted fibres output file name
    fibres_file = os.path.join(work['output']['dir'], fibres_file)
    # Load extracted fibres from file (if it exists)
    fibres_out = load_json_file(fibres_file)
    # Check extracted fibres
    if fibres_out:
        # Convert extracted fibres lists to arrays
        fibres = {k: np.array(v) for (k, v) in fibres_out.items()}

    return fibres

# ---------------------------------------------------------------------------- #
def dump_extracted_fibres(fibres, work):
# ---------------------------------------------------------------------------- #

    # Set extracted fibres output file name (JSON file)
    fibres_file = '{0}_extracted.json'.format(work['file'])
    # Add output directory to extracted fibres output file name
    fibres_file = os.path.join(work['output']['dir'], fibres_file)
    # Convert extracted fibres arrays to lists
    fibres_out = {k: v.tolist() for (k, v) in fibres.items()}
    # Dump extracted fibres to file
    dump_json_file(fibres_out, fibres_file)

    return

# ---------------------------------------------------------------------------- #
def reduce_reference(hdu, solutions, traces, fibres, work, log):
# ---------------------------------------------------------------------------- #

    # Check lamp id for 'on-detector-combined' format
    if '-' in hdu[PRIMARY].header['LAMPID']:
        # Split lamp id entry on '-'
        lamp_list = hdu[PRIMARY].header['LAMPID'].split('-')
        # Set sorted combined lamp id
        lamp = ''.join(sorted(lamp_list))

    else:
        # Set lamp id as is
        lamp = hdu[PRIMARY].header['LAMPID']

    # Set arc dictionary in work dictionary:
    # - lamp (without any spaces)
    work['arc']['lamp'] = lamp.replace(' ', '')
    # - grating
    work['arc']['grating'] = hdu[PRIMARY].header['GRATING']
    # - camera angle
    work['arc']['camang'] = hdu[PRIMARY].header['CAMANG']
    # - grating tilt
    work['arc']['grtilt'] = hdu[PRIMARY].header['GRTILT']
    # - wavelength key (vac or air)
    work['arc']['wavelength_key'] = work['wavelength_key']

    # Load line list for lamp and grating
    swarr, sfarr, starr = load_line_list(work, log)
    # Create artificial spectrum from line list arrays
    aswarr, asfarr = artificial_spectrum(
        swarr, sfarr, **work['artificial_spectrum'])
    # Set line list dictionary in work dictionary
    work['line_list'] = {'swarr': swarr, 'sfarr': sfarr, 'starr': starr,
                         'aswarr': aswarr, 'asfarr': asfarr}

    # Add message to log
    msg = ' - set observed 1D flux array'
    log.message(msg, with_header=False)
    # Set 'centre' fibre 1D flux array in work dictionary
    work['f'] = fibres[work['centre_id']].copy()

    ###### DEBUGGING #######
    # flip flux array to correct for detector geometry
    work['f'] = orient_fibre_flux(work['f'])
    ########################

    # Smooth 'centre' fibre 1D flux array (if needed)
    work['f'] = smooth_flux_array(work['f'], **work['smooth']['arc'])
    ####>
    # # Fit and subtract continuum
    # work['f'] = fit_and_subtract_continuum_for_fibre(
    #     'arc', work['centre_id'], work, log)
    ####<
    # Set wavelength solution
    ws = set_wavelength_solution(solutions, work, log)
    # Set wavelength solution in work dictionary
    work['ws'] = ws

    # Initialise wavelength fit
    wf, w = initialise_wavelength_fit(hdu, traces, ws, work, log)

    # Check wavelength fit
    if not wf:
        # Add message to log
        msg = '   - wavelength fit not initialised!'
        log.message(msg, with_header=False)
        # Get outa here!
        return

    # Check if either recalc or different obs date
    if work['recalc'] or work['obs_date'] != ws['obs_date']:
        # Determine new wavelength fit
        wf, w = determine_new_wavelength_fit(ws, wf, work, log)
        # Check wavelength fit
        if not wf:
            # Add message to log
            msg = '   - new wavelength fit not found!'
            log.message(msg, with_header=False)
            # Get outa here!
            return

        # Check wavelength range
        if (abs(w.min() - work['w_mod']['min']) > work['w_mod']['tol'] or
          abs(w.max() - work['w_mod']['max']) > work['w_mod']['tol']):
            # Add message to log
            msg = "   - 'bad' wavelength fit (wavelength range outside tolerance)!"
            log.message(msg, with_header=False)
            # Get outa here!
            return

        # Check wavelength fit rms
        if (ws['w_rms'] < work['w_rms_tol']['min'] or
          ws['w_rms'] > work['w_rms_tol']['max']):
            # Add message to log
            msg = "   - 'bad' wavelength fit (rms outside tolerance)!"
            log.message(msg, with_header=False)
            # Get outa here!
            return

        # Get evenly spaced interpolation wavelength array
        we, w1, dw = get_evenly_spaced_array(w.min(), w.max(), w.size)

        # Set wavelength array extend
        ext = work['wavelength']['extend']
        # Extend evenly spaced interpolation wavelength array to shorter wavelengths
        we = np.concatenate((np.arange(w1 - ext * dw, w1 - 1e-8, dw), we))
        # Reset w1
        w1 = we.min()
        # Reset columns in work dictionary
        work['cols'] = len(we)

        # Interpolate 1D row flux array for evenly spaced wavelength array
        f = np.interp(we, w, work['f'], left=0., right=0.)
        # Set flux and wavelength arrays, ref and dispersion in work dictionary
        work['f'] = f; work['we'] = we; work['w1'] = w1; work['dw'] = dw

    # Plot wavelength fit
    plot_wavelength_fit(ws, work, log)

    # Check if either recalc or different obs date
    if work['recalc'] or work['obs_date'] != ws['obs_date']:
        # Reset fibre offsets dictionary
        ws['fibre_offsets'] = {}
        # Fit wavelength coordinates to image (zero points fit)
        zf = fit_wavelength_coordinates(traces, fibres, ws, wf, work, log)
        # Check zero points fit
        if not zf:
            # Add message to log
            msg = '   - zero points fit not found!'
            log.message(msg, with_header=False)
            # Get outa here!
            return

        # Check zero points fit rms
        if (ws['z_rms'] < work['z_rms_tol']['min'] or
          ws['z_rms'] > work['z_rms_tol']['max']):
            # Add message to log
            msg = "   - 'bad' zero points fit (rms outside tolerance)!"
            log.message(msg, with_header=False)
            # Get outa here!
            return

    # Plot zero points fit
    plot_zero_points_fit(ws, work, log)

    # Rectify extracted fibres
    rectify_fibres(traces, fibres, ws, wf, work, log)

    # Stack fibre flux image: fibre type 'all'
    fibre_image = stack_fibre_image(traces, fibres)
    # Stack good pixels count image: fibre type 'all'
    gpcnt_image = stack_fibre_image(traces, work['good_pixels'])
    # Stack per-pixel variance image: fibre type 'all'
    variance_image = stack_fibre_image(traces, work['variances'])

    # Compute spectral resolution from this lamp's arc lines and attach it to the wavelength solution
    log.message(' - computing spectral resolution', with_header=False)
    try:
        res = compute_spectral_resolution(fibre_image, work, log)
    except Exception as e:
        log.message(f'   - resolution: failed for lamp {work["arc"].get("lamp", "?")} ({e}); skipping', with_header=False)
        res = None
    if res is not None:
        specres = {k: v for k, v in res.items() if k != 'R'}
        ws['specres'] = specres                 # writes SPECRES into the arc 'a'
        work['specres_fit'] = res
        # persist into every saved solution for this base config (BV suffix stripped)
        base_config = work['db_config']
        for key, saved in solutions['wrk']['solutions'].items():
            if key.split('BV')[0] == base_config:
                saved['specres'] = specres

    # Add rectified (wavelength calibrated) header key
    value = time.asctime(time.localtime())
    comment = 'Image has been wavelength calibrated'
    hdu['Primary'].header['WAVECAL'] = (value, comment)
    # Write new fits file
    write_new_fits(hdu, fibre_image, gpcnt_image, '', 'a', work, log, variance_image=variance_image)

    # Add work wavelength solution (as needed)
    add_wavelength_solution(ws, solutions, work, log)

    return

# ---------------------------------------------------------------------------- #
def reduce_science(hdu, solutions, traces, fibres, work, log):
# ---------------------------------------------------------------------------- #

    # Set wavelength solution
    ws = set_wavelength_solution(solutions, work, log)
    # Set wavelength solution in work dictionary
    work['ws'] = ws
    # Check wavelength solution
    if not ws:
        # Add message to log
        msg = '   - wavelength solution not found!'
        log.message(msg, with_header=False)
        # Get outa here!
        return

    if ws.get('specres') is not None:
        work['specres_fit'] = ws['specres']

    # Set wavelength fit
    wf, w = set_wavelength_fit(ws, work, log)
    # Get evenly spaced interpolation wavelength array
    we, w1, dw = get_evenly_spaced_array(w.min(), w.max(), w.size)

    # Set wavelength array extend
    ext = work['wavelength']['extend']
    # Extend evenly spaced interpolation wavelength array to shorter wavelengths
    we = np.concatenate((np.arange(w1 - ext * dw, w1 - 1e-8, dw), we))
    # Reset w1
    w1 = we.min()
    # Set wavelength array, ref and dispersion in work dictionary
    work['we'] = we; work['w1'] = w1; work['dw'] = dw
    # Reset columns in work dictionary
    work['cols'] = len(we)

    # Band (from GRTILT), used to pick a per-band continuum fit order
    work['band'] = work['continuum']['grtilt_bands'].get(str(float(hdu[PRIMARY].header['GRTILT'])), work['continuum']['default_band'])

    # Build the catalog-based skyline mask now that 'we' and 'specres_fit' are both set
    work['skyline_mask'] = build_skyline_mask(work, log)
    if work['skyline_mask'] is None:
        msg = '   - skyline mask not built, aborting!'
        log.message(msg, with_header=False)
        return

    # Add message to log
    msg = '   - solution wavelength range: {0:.3f} - {1:.3f}'
    log.message(msg.format(ws['w_min'], ws['w_max']), with_header=False)
    # Add message to log
    msg = '   - wavelength fit rms: {0:.4f}'
    log.message(msg.format(ws['w_rms']), with_header=False)
    # Add message to log
    msg = '   - zero points fit rms: {0:.4f}'
    log.message(msg.format(ws['z_rms']), with_header=False)

    # Skyline fibre offsets of the target's sky frame, so both exposures share the same correction
    sky_offsets = None
    if work['exp_type'] == 'science' and work['sky_scaling']['sky'] == 'sky_frame':
        sky_offsets = load_sky_fibre_offsets(hdu[PRIMARY].header['OBJECT'], traces, work, log)
    # Rectify extracted fibres
    sky_offsets = rectify_fibres(traces, fibres, ws, wf, work, log, sky_offsets=sky_offsets)
    # Stack fibre flux image: fibre type 'all'
    fibre_image = stack_fibre_image(traces, fibres)
    # Stack good pixels count image: fibre type 'all'
    gpcnt_image = stack_fibre_image(traces, work['good_pixels'])
    # Stack per-pixel variance image: fibre type 'all'
    variance_image = stack_fibre_image(traces, work['variances'])
    # Row identity (IFU_ID/TYPE/BLOCK) and applied skyline offset, same order as the stacked images above
    fibermap = {
        'ifu_id': [traces[fid]['ifu_id'] for fid in fibres.keys()],
        'type': [traces[fid]['type'] for fid in fibres.keys()],
        'block': [traces[fid]['block'] for fid in fibres.keys()],
        'sky_offset': [sky_offsets[fid][0] for fid in fibres.keys()],
        'sky_slope': [sky_offsets[fid][1] for fid in fibres.keys()],
    }

    # Add rectified (wavelength calibrated) header key
    value = time.asctime(time.localtime())
    comment = 'Image has been wavelength calibrated'
    hdu['Primary'].header['WAVECAL'] = (value, comment)
    # Write new fits file: extracted 'all' fibres
    write_new_fits(hdu, fibre_image, gpcnt_image, '', 'a', work, log, variance_image=variance_image, fiber_ids=fibermap)

    # Reset 1D wavelength pixel (columns) array for original nr of columns
    work['p'] = np.arange(work['cols'], dtype=np.float32)
    # Stack fibre flux image: all fibres (object + sky bundle)
    image = stack_fibre_image(traces, fibres)
    # Stack good pixels count image: all fibres (object + sky bundle)
    gpcnt_image = stack_fibre_image(traces, work['good_pixels'])
    # Row mask for the sky-bundle fibres, same row order as image/gpcnt_image
    sky_bundle_mask = np.array([traces[fid]['type'] == 'sky' for fid in fibres.keys()])
    # Slit position of each fibre
    mid_col = hdu[SCI].data.shape[1] / 2.
    work['slit_pos'] = np.array([get_fibre_centre(traces[fid], mid_col, work) for fid in fibres.keys()], dtype=float)
    # IFU id of each fibre, same row order
    work['ifu_id'] = np.array([traces[fid]['ifu_id'] for fid in fibres.keys()])

    # Fit and subtract continuum, using the sky exposure's own skyline mask for the science frame
    cf_image, cs_image = fit_and_subtract_continuum_for_image(hdu, 'sci', image, work, log, sky_bundle_mask, gpcnt_image)
    # Write new fits file: continuum fit
    write_new_fits(hdu, cf_image, None, '', 'cf', work, log, fiber_ids=fibermap)
    # Write new fits file: continuum subtracted
    write_new_fits(hdu, cs_image, None, '', 'cs', work, log, fiber_ids=fibermap)

    # Check if exposure type is 'science'
    if work['exp_type'] == 'science':
        # Subtract sky (object-bundle fibers only)
        sci_image, sci_image_with_cont, sky_cs_scaled, sky_cf_image, variance_image_sky_sub, fiber_ids_obj = subtract_sky(
            hdu, cf_image, cs_image, sky_bundle_mask, variance_image, gpcnt_image, list(fibres.keys()), work, log)
        skycorr_ss = sky_cs_scaled
        skycorr_ssc = skycorr_ss
        if sky_cs_scaled is not None and sky_cf_image is not None:
            skycorr_ssc = sky_cs_scaled + sky_cf_image
        # Match gpcnt_image to subtract_sky's object-bundle-only rows
        obj_bundle_mask = ~sky_bundle_mask
        gpcnt_image_obj = gpcnt_image[obj_bundle_mask]
        # Row identity (IFU_ID/TYPE/BLOCK) and applied skyline offset, same order as subtract_sky's object-bundle-only rows
        fibermap_obj = {
            'ifu_id': [traces[fid]['ifu_id'] for fid in fiber_ids_obj],
            'type': [traces[fid]['type'] for fid in fiber_ids_obj],
            'block': [traces[fid]['block'] for fid in fiber_ids_obj],
            'sky_offset': [sky_offsets[fid][0] for fid in fiber_ids_obj],
            'sky_slope': [sky_offsets[fid][1] for fid in fiber_ids_obj],
        }
        # Write new fits file: sky subtracted without continuum
        write_new_fits(hdu, sci_image, gpcnt_image_obj, '', 'ss', work, log, skycorr=skycorr_ss, variance_image=variance_image_sky_sub, fiber_ids=fibermap_obj)
        # Write new fits file: sky subtracted with continuum
        write_new_fits(hdu, sci_image_with_cont, gpcnt_image_obj, '', 'ssc', work, log, skycorr=skycorr_ssc, variance_image=variance_image_sky_sub, fiber_ids=fibermap_obj)

    return

# ---------------------------------------------------------------------------- #
def set_wavelength_solution(solutions, work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - set wavelength solution'
    log.message(msg, with_header=False)

    # Initialise wavelength solution dictionary as None
    ws = None
    # Set work config id
    wrk_config = work['wrk_config']
    # Set db config id
    db_config = work['db_config']

    # Check if exposure type is arc, i.e., reference spectrum
    if work['exp_type'].lower() == 'arc':
        # Add message to log
        msg = '   - initialise for new key: {0}'.format(wrk_config)
        log.message(msg, with_header=False)
        # Set 'empty' wavelength solution dictionary
        ws = work['solution'].copy()
        return ws

    # Set existing work wavelength solutions
    solutions_wrk = solutions['wrk']

    # Check if work config id is in existing work wavelength solutions
    if wrk_config in solutions_wrk['solutions'].keys():
        # Add message to log
        msg = '   - set for existing key: {0}'.format(wrk_config)
        log.message(msg, with_header=False)
        # Set wavelength solution
        ws = solutions_wrk['solutions'][wrk_config].copy()
        # Set 'model' wavelength range in work dictionary
        work['w_mod']['min'], work['w_mod']['max'] = ws['w_min'], ws['w_max']
        # Add message to log
        msg = ('solution wavelength range: {0:.3f} - {1:.3f}'
               ).format(ws['w_min'], ws['w_max'])
        log.message('     - {0}'.format(msg), with_header=False)
        return ws

    # Loop for existing work wavelength solutions keys...
    for key in solutions_wrk['solutions'].keys():

        # Check for config match
        if db_config == key.split('BV')[0]:
            # Add message to log
            msg = '   - set for existing key: {0} ({1})'.format(db_config, key)
            log.message(msg, with_header=False)
            # Set wavelength solution
            ws = solutions_wrk['solutions'][key].copy()
            # Set 'model' wavelength range in work dictionary
            work['w_mod']['min'], work['w_mod']['max'] = ws['w_min'], ws['w_max']
            # Add message to log
            msg = ('solution wavelength range: {0:.3f} - {1:.3f}'
                   ).format(ws['w_min'], ws['w_max'])
            log.message('     - {0}'.format(msg), with_header=False)
            return ws

    # Set existing db solutions
    solutions_db = solutions['db']
    # Check if db exposure config id is in existing db solutions
    if db_config in solutions_db['solutions'].keys():
        # Set dates for db config
        dates = sorted(solutions_db['solutions'][db_config], reverse=True)
        # Set date <= work observation date
        date = next((o for o in dates if o <= work['obs_date']), None)

        # Check date <= work observation date not found
        if not date:
            # Re-sort dates for db config
            dates = sorted(solutions_db['solutions'][db_config], reverse=False)
            # Set date > work observation date
            date = next((o for o in dates if o > work['obs_date']), None)

        # Check if date was found
        if date:
            # Load archive work wavelength solutions dictionary
            archive = load_archive_dictionary(date, work['solutions_wrk'], work)
            # Check archive dictionary
            if archive:

                # Loop for archive work wavelength solutions keys...
                for key in archive['solutions'].keys():

                    # Check for config match
                    if db_config == key.split('BV')[0]:
                        # Add message to log
                        msg = '   - set for existing key: {0}'.format(db_config)
                        log.message(msg, with_header=False)
                        # Set wavelength solution
                        ws = archive['solutions'][key].copy()
                        # Set 'model' wavelength range in work dictionary
                        work['w_mod']['min'] = ws['w_min']
                        work['w_mod']['max'] = ws['w_max']
                        # Add message to log
                        msg = ('solution wavelength range: {0:.3f} - {1:.3f}'
                               ).format(ws['w_min'], ws['w_max'])
                        log.message('     - {0}'.format(msg), with_header=False)
                        return ws

    return ws

# ---------------------------------------------------------------------------- #
def load_archive_dictionary(archive_date, dict_file, work):
# ---------------------------------------------------------------------------- #

    # Set source directory for reduction dictionaries
    src_dir = work['wrk_dir']
    # Set source file name
    src_name = os.path.basename(dict_file)
    # Split archive date
    ccyy, mmdd = archive_date[0:4], archive_date[4:8]
    # Format SALT data archive directory for archive date
    data_dir = work['saltdata_dir'].format(ccyy, mmdd)
    # Set archive work file name (with full path)
    archive_file = os.path.join(data_dir, src_dir, src_name)
    # Load archive work file
    archive = load_json_file(archive_file)

    return archive

# ---------------------------------------------------------------------------- #
def initialise_wavelength_fit(hdu, traces, ws, work, log):
# ---------------------------------------------------------------------------- #

    # Check if existing solution was found for exposure config id
    if ws['reference'] and ws['lamp'] == work['arc']['lamp']:
        # Set wavelength fit
        wf, w = set_wavelength_fit(ws, work, log)

    else:
        # Set articulation (camera) angle adjustment arrays
        ar_angs = np.array(work['ar_ang_adjust']['ar_ang'])
        adjusts = np.array(work['ar_ang_adjust']['adjust'])
        # Set articulation angle
        ar_ang = float(hdu[PRIMARY].header['AR-ANGLE'])
        # Set articulation angle adjustment
        adjust = np.interp(ar_ang, ar_angs, adjusts)
        # Adjust articulation angle for better model wavelength solution
        hdu[PRIMARY].header['AR-ANGLE'] *= 1. + adjust

        # Load spectrograph config (JSON input file): For each fits
        config_s = load_json_file(work['spectrograph'])
        # Add message to log
        msg = ' - set spectrograph: {0}'.format(config_s['name'])
        log.message(msg, with_header=False)
        # Set spectrograph for getting model wavelength array
        spectrograph = set_spectrograph(hdu, config_s)
        # Set m: nr of columns divide by 2
        m = int(work['cols'] / 2.)
        # Set j: fibre centre (row pixel) at column m
        j = get_fibre_centre(traces[work['centre_id']], m, work)
        # Add message to log
        msg = ' - get model wavelength array with grating equation'
        log.message(msg, with_header=False)
        # Get model wavelength array for j (centre row)
        w_mod = 1e7 * spectrograph.get_wavelength(work['p'], j=j)

        ##### DEBUGGING ########
        # notice that model wavelength increases (from blue to red), unlike for raw fibers due to detector geometry....
        # this is why the raw fiber flux is flipped throughout the reduction steps
        print()
        print(f'grating model: w_mod[0]={w_mod[0]:.3f}, w_mod[-1]={w_mod[-1]:.3f}')
        print()
        ########################

        # Check wavelength key (vac, air)
        if work['wavelength_key'] == 'vac':
            # Add message to log
            msg = ' - convert model wavelength array to vacuum'
            log.message(msg, with_header=False)
            # Convert model wavelength array to vacuum wavelengths
            w_mod = air_to_vac(w_mod)

        # Round wavelength array
        w = np.around(w_mod, decimals=DEC)
        # Set model wavelength range in work dictionary
        work['w_mod']['min'], work['w_mod']['max'] = w.min(), w.max()
        # Add message to log
        msg = ' - model wavelength range: {0:.3f} - {1:.3f}'
        log.message(msg.format(w.min(), w.max()), with_header=False)

        # Add message to log
        msg = ' - set wavelength fit from grating equation solution'
        log.message(msg, with_header=False)
        # Initialise wavelength fit
        wf = WavelengthFit(work['p'], w, **work['wavelength']['fit'])

    return wf, w

# ---------------------------------------------------------------------------- #
def set_wavelength_fit(ws, work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - set wavelength fit from wavelength solution'
    log.message(msg, with_header=False)

    # Initialise wavelength fit (with wavelength solution arrays)
    wf = WavelengthFit(np.array(ws['pm']), np.array(ws['wm']), **ws['fit'])
    # Set wavelength array for fit
    w = np.around(wf.value(work['p']), decimals=DEC)

    return wf, w

# ---------------------------------------------------------------------------- #
def determine_new_wavelength_fit(ws, wf, work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - determine new wavelength fit'
    log.message(msg, with_header=False)

    # Set wavelength fit keywords dictionary
    kw = work['wavelength']['fit_keywords'].copy()
    # Update match line list parameters for lamp id
    kw['match_line_list'] = work['match_line_list'][work['arc']['lamp'].lower()]

    # Calculate wavelength fit for row
    wf = calculate_wavelength_fit(
        work['p'], work['f'], work['line_list'], wf, log, **kw)
    # Check wavelength fit
    if wf is not None:
        # Set wavelength solution identifiers in solution dictionary:
        # - reference spectrum name
        ws['reference'] = work['file']
        # - reference spectrum lamp
        ws['lamp'] = work['arc']['lamp']
        # Set wavelength fit values in solution dictionary:
        # - wavelength fit dictionary
        ws['fit'] = work['wavelength']['fit']
        # - matched pixel array
        ws['pm'] = wf.p.tolist()
        # - matched wavelength array
        ws['wm'] = wf.w.tolist()
        # - wavelength fit coefficients
        ws['w_coef'] = wf.coef.tolist()
        # - wavelength fit rms
        ws['w_rms'] = wf.rms(wf.p, wf.w)
        # Set wavelength fit residuals in work dictionary
        work['w_res'] = wf.res(wf.p, wf.w)
        # Set wavelength array for fit
        w = np.around(wf.value(work['p']), decimals=DEC)
        # Set wavelength array values in solution dictionary:
        # - nr of columns
        ws['n'] = w.size
        # - minimum wavelength
        ws['w_min'] = w.min()
        # - maximum wavelength
        ws['w_max'] = w.max()

        # Add message to log
        msg = '   - solution wavelength range: {0:>.3f} - {1:>.3f}'
        log.message(msg.format(w.min(), w.max()), with_header=False)
        # Add message to log
        msg = '   - wavelength fit rms: {0:.4f}'
        log.message(msg.format(ws['w_rms']), with_header=False)

        return wf, w

    else:
        return None, None

# ---------------------------------------------------------------------------- #
def fit_wavelength_coordinates(traces, fibres, ws, wf, work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - fit wavelength coordinates (zero points)'
    log.message(msg, with_header=False)

    # Set wavelength fit keywords dictionary
    kw = work['wavelength']['fit_keywords']
    # Set line list arrays
    sw, sf = work['line_list']['swarr'], work['line_list']['sfarr']
    # Set wavelength range minimum and maximum
    w_min, w_max = ws['w_min'] - kw['pad'], ws['w_max'] + kw['pad']
    # Set wavelength range filter for line list arrays
    w_filter = (sw > w_min) * (sw < w_max)
    # Set wavelength range filtered line list arrays
    sw, sf = sw[w_filter], sf[w_filter]

    # Initialsie fibre ranges list
    fibre_ranges = []
    # Set 'centre' fibre id (str -> int)
    centre = int(work['centre_id'])
    # Set fibre range from 'centre' down (left)
    r1i2, r1i1 = centre - 1, -1
    # Add to fibre ranges list with step -1
    fibre_ranges.append((r1i2, r1i1, -1))
    # Set fibre range from 'centre' + 1 up (right)
    r2i1, r2i2 = centre, len(fibres)
    # Add to fibre ranges list with step 1
    fibre_ranges.append((r2i1, r2i2, 1))
    # Set m: nr of columns divide by 2
    m = int(work['cols'] / 2.)
    # Set zero point difference tolerance
    z_tol = work['zero_points']['tolerance']

    # Loop for fibre ranges...
    for fibre_range in fibre_ranges:

        # Copy 'centre' wavelength fit class object
        twf = copy.deepcopy(wf)

        # Loop for range in fibre range...
        for i in range(fibre_range[0], fibre_range[1], fibre_range[2]):

            # Format fibre id (int -> str)
            fibre_id = '{0:03d}'.format(i + 1)
            # Set 1D fibre flux array
            f = fibres[fibre_id].copy()

            ####### DEBUGGING #########
            # flip flux array to correct for detector geometry
            f = orient_fibre_flux(f)
            ###########################

            # Smooth flux array... if needed
            f = smooth_flux_array(f, **work['smooth']['arc'])

            # Fit wavelength coordinates zero point for row j
            nwf = fit_zero_point(
                work['p'], f, sw, sf, twf, **kw['fit_zero_point'])

            # Check zero point difference
            if abs(nwf.coef[0] - twf.coef[0]) < z_tol:
                # Set zero point in zero points array
                work['zps'][i] = nwf.coef[0]
                # Update twf
                twf = nwf

            # Set r[i]: fibre centre (row pixel) at column m
            work['r'][i] = get_fibre_centre(traces[fibre_id], m, work)

    # Set mask for non-zero zero points
    nz = work['zps'] != 0.
    # Check zero points
    if not work['zps'][nz].size > 0:
        return None

    # Fit wavelength coordinates zero points
    zf = Fit1D(work['r'][nz], work['zps'][nz], **work['zero_points']['fit'])
    # Get zero points using fit coefficients
    zero_points = zf(work['r'])
    # Calculate residuals
    residuals = work['zps'] - zero_points
    # Sigma clip residuals
    res = sigma_clip(residuals, **work['zero_points']['sigma_clip_residuals'])
    # Set mask for clipped residuals
    clipped = residuals != res
    # 'Remove' zero points with clipped residuals
    work['zps'][clipped] = 0.
    # # Set mask for non-zero zero points... again
    nz = work['zps'] != 0.
    # Check zero points
    if not work['zps'][nz].size > 0:
        return None

    # Fit wavelength coordinates zero points
    zf = Fit1D(work['r'][nz], work['zps'][nz], **work['zero_points']['fit'])
    # Check wavelength fit
    if zf is not None:
        # Set zero points fit coefficients in solution dictionary
        ws['z_coef'] = zf.coef.tolist()
        # Set zero points fit rms in solution dictionary
        ws['z_rms'] = zf.sigma(work['r'][nz], work['zps'][nz])

        # Add message to log
        msg = '   - zero points fit rms: {0:.4f}'
        log.message(msg.format(ws['z_rms']), with_header=False)

    return zf

# ---------------------------------------------------------------------------- #
def add_wavelength_solution(solution, solutions, work, log):
# ---------------------------------------------------------------------------- #

    # Set datetime added in wavelength solution dictionary
    solution['added'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')

    # Set existing work wavelength solutions
    solutions_wrk = solutions['wrk']['solutions']
    # Check if work config id is in existing work wavelength solutions
    if work['wrk_config'] in solutions_wrk.keys():
        # Check if existing solution must be updated
        if solutions_wrk[work['wrk_config']]['w_rms'] > solution['w_rms']:
            # Add message to log
            msg = (' - update wavelength solution in work solutions (key: {0})'
                   ).format(work['wrk_config'])
            log.message(msg, with_header=False)
            # Update existing solution
            solutions_wrk[work['wrk_config']] = solution

    else:
        # Add message to log
        msg = (' - add wavelength solution to work solutions (key: {0})'
               ).format(work['wrk_config'])
        log.message(msg, with_header=False)
        # Set current solution in work wavelength solutions
        solutions_wrk[work['wrk_config']] = solution

    return

# ---------------------------------------------------------------------------- #
def rectify_fibres(traces, fibres, ws, wf, work, log, sky_offsets=None):
# ---------------------------------------------------------------------------- #
    '''
    Rectify fibres onto the wavelength array, with arc fibre offsets, plus skyline fibre offsets (offset, slope)
    for sky and science (measured on this exposure unless given). Returns the skyline offsets (None for arcs).
    '''
    # Add message to log
    msg = ' - rectify extracted fibres'
    log.message(msg, with_header=False)

    # Check if exposure type is arc, i.e., reference spectrum
    if work['exp_type'] == 'arc' and not ws['fibre_offsets']:
        # Make a temporary work copy of extracted fibres
        tmp = fibres.copy()
        # Rectify fibres (without fibre offsets)
        rectify(traces, tmp, ws, wf, work)

        # Add message to log
        msg = '   - set fibre offsets'
        log.message(msg, with_header=False)
        # Set fibre offsets: median offset of the arc lines
        offsets = set_fibre_offsets(tmp, ws['wm'], np.full(len(ws['wm']), 30.), work)
        ws['fibre_offsets'] = {fibre_id: np.nanmedian(o) for fibre_id, o in offsets.items()}

    # Check if exposure type is sky or science
    elif work['exp_type'] != 'arc':
        if sky_offsets is None:
            # Make a temporary work copy of extracted fibres
            tmp = fibres.copy()
            # Rectify fibres (with arc fibre offsets)
            rectify(traces, tmp, ws, wf, work)
            # Measure skyline fibre offsets on this exposure
            sky_offsets = set_skyline_fibre_offsets(traces, tmp, work, log)

    # Native unusable pixels: skipped by the extraction (zero flux) or without good pixels
    unusable = {fibre_id: orient_fibre_flux((f == 0) | (work['good_pixels'][fibre_id] == 0)) for fibre_id, f in fibres.items()}
    # Rectify fibres (with fibre offsets)
    positions, flats = rectify(traces, fibres, ws, wf, work, sky_offsets=sky_offsets)

    # Resample good pixels and variance with the same wavelengths as the flux
    for fibre_id, pos in positions.items():
        gp = orient_fibre_flux(work['good_pixels'][fibre_id])
        var = orient_fibre_flux(work['variances'][fibre_id])
        # Neighbouring native pixels and interpolation weight
        i0 = np.clip(np.floor(pos).astype(int), 0, gp.size - 1)
        i1 = np.clip(i0 + 1, 0, gp.size - 1)
        t = pos - i0
        # Unusable if either native pixel is unusable, or outside the fibre's wavelengths
        bad = unusable[fibre_id][i0] | (unusable[fibre_id][i1] & (t > 0)) | (pos < 0)
        # Linear interpolation, variance with the squared weights
        gp = (1 - t) * gp[i0] + t * gp[i1]
        with np.errstate(invalid='ignore'):
            var = (1 - t) ** 2 * var[i0] + t ** 2 * var[i1]
        # Flat-field the variance; unusable where the fibre flat is flagged or invalid
        if flats:
            ff = flats[fibre_id]
            bad |= ~np.isfinite(ff) | ~(ff > 0)
            with np.errstate(invalid='ignore'):
                var = var / ff ** 2
        work['good_pixels'][fibre_id] = np.where(bad, 0., gp)
        work['variances'][fibre_id] = np.where(bad | ~np.isfinite(var), np.inf, var)

    if flats:
        # Fibre throughput relative to the superflat
        throughput = np.array([np.nanmedian(ff) for ff in flats.values()])
        n_unusable = sum(int(np.sum(~np.isfinite(ff) & np.isfinite(work['superflat']))) for ff in flats.values())
        # Add message to log
        msg = '   - superflat: fibre throughput 16-84%: {0:.3f}-{1:.3f}, {2} fibre flat pixels unusable'
        log.message(msg.format(*np.nanpercentile(throughput, [16, 84]), n_unusable), with_header=False)
        superflat_plot(work, work['superflat'], work['superflat_smooth'], throughput,np.array([traces[fid]['type'] == 'sky' for fid in flats.keys()]))

        # Flat-fielding diagnostics for the brightest object-bundle fibres
        if work['output'].get('plot_flat_response'):
            n_diagnostic_fibers = 10
            obj_ids = [fid for fid in fibres.keys() if traces[fid].get('type', 'object') != 'sky']
            brightness = {fid: np.nanmedian(np.where(fibres[fid] > 0, fibres[fid], np.nan)) for fid in obj_ids}
            diagnostic_ids = sorted(brightness, key=lambda fid: brightness[fid] if np.isfinite(brightness[fid]) else -np.inf)[-n_diagnostic_fibers:]
            log.message('   - diagnostic plots for flat-fielding', with_header=False)
            for fid in diagnostic_ids:
                ff = flats[fid]
                flux_before = np.where(np.isfinite(ff) & (ff > 0), fibres[fid] * ff, fibres[fid])
                plot_flat_fielding(work, fid, traces[fid].get('type', 'object'), work['we'], ff, flux_before, fibres[fid],
                                   work['variances'][fid], work['good_pixels'][fid])

    return sky_offsets

# ---------------------------------------------------------------------------- #
def fibre_flats(positions, traces, work):
# ---------------------------------------------------------------------------- #
    '''
    Fibre flats on the wavelength array: each fibre's extracted flat relative to the smoothed superflat (median
    object-bundle fibre flat; the lamp illuminates the sky bundle differently). The smoothing leaves the fine structure
    of the common response to the flat and only its smooth part to flux calibration. The superflat is built from the
    bad-pixel-filled flats, so it carries no bad-pixel losses; the fibre flats keep them, as the science does.
    Returns the fibre flats dictionary, the superflat and the smoothed superflat.
    '''
    def rectify_flats(spectra):
        # Rectify each fibre's extracted flat with the native pixel positions of its flux
        out = {}
        for fibre_id, pos in positions.items():
            flat = orient_fibre_flux(spectra[fibre_id]).astype(float)
            flat[flat <= 0] = np.nan
            # Neighbouring native pixels and interpolation weight
            i0 = np.clip(np.floor(pos).astype(int), 0, flat.size - 1)
            i1 = np.clip(i0 + 1, 0, flat.size - 1)
            t = pos - i0
            flat = np.where(t > 0, (1 - t) * flat[i0] + t * flat[i1], flat[i0])
            out[fibre_id] = np.where(pos < 0, np.nan, flat)
        return out

    flats = rectify_flats(work['flat_spectra'])
    flats_filled = rectify_flats(work['flat_spectra_filled'])

    # Superflat: median object-bundle fibre flat at each wavelength
    superflat = np.nanmedian(np.array([flat for fibre_id, flat in flats_filled.items() if traces[fibre_id]['type'] != 'sky']), axis=0)

    # Smoothed superflat, where the superflat is defined
    covered = np.isfinite(superflat)
    superflat_smooth = np.full_like(superflat, np.nan)
    superflat_smooth[covered] = make_smoothing_spline(work['we'][covered], superflat[covered], lam=SUPERFLAT_LAM)(work['we'][covered])

    # Fibre flats: each fibre's flat relative to the smoothed superflat
    flats_rel = {fibre_id: flat / superflat_smooth for fibre_id, flat in flats.items()}

    return flats_rel, superflat, superflat_smooth

# ---------------------------------------------------------------------------- #
def superflat_plot(work, superflat, superflat_smooth, throughput, sky_mask):
# ---------------------------------------------------------------------------- #
    '''
    Top: superflat, the median object-bundle fibre flat at each wavelength, and its smoothing spline.
    Middle: residual of the median from the smoothing spline [%].
    Bottom: fibre throughput, the median of each fibre flat relative to the smoothed superflat.
    '''
    fig = plt.figure(figsize=(10, 9.5))
    outer = grid.GridSpec(2, 1, figure=fig, height_ratios=[4, 3], hspace=0.45)
    inner = grid.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[3, 1], hspace=0)
    ax1 = fig.add_subplot(inner[0])
    axr = fig.add_subplot(inner[1], sharex=ax1)
    ax2 = fig.add_subplot(outer[1])

    ax1.plot(work['we'], superflat, color='grey', lw=0.6, label=r'$\mathrm{median}_{fib}\,(F_{fib}(\lambda))$')
    ax1.plot(work['we'], superflat_smooth, color='black', lw=1.5, label=r'smoothed: $S(\lambda)$')
    covered = np.flatnonzero(np.isfinite(superflat))
    ax1.set_xlim(work['we'][covered[0]], work['we'][covered[-1]])
    ax1.set_ylabel('counts / s', fontsize=15, labelpad=15)
    ax1.set_title(r'superflat: $S(\lambda)$ = smoothed $\mathrm{median}_{fib}\,(F_{fib}(\lambda))$', fontsize=15, pad=15)
    ax1.legend(fontsize=11, loc='lower right')
    plt.setp(ax1.get_xticklabels(), visible=False)

    # Residual from the smoothing spline: the fine structure the fibre flats correct
    ratio = superflat / superflat_smooth
    axr.plot(work['we'], ratio, color='black', lw=0.6)
    axr.axhline(1, color='grey', lw=0.8, ls='dashed')
    lim = np.nanpercentile(np.abs(ratio - 1), 99)
    axr.set_ylim(1 - 1.2 * lim, 1 + 1.2 * lim)
    axr.set_ylabel('ratio', fontsize=12, labelpad=15)
    axr.set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)

    fib = np.arange(1, throughput.size + 1)
    ax2.scatter(fib[~sky_mask], throughput[~sky_mask], s=10, color='#5f506b', label='object bundle')
    ax2.scatter(fib[sky_mask], throughput[sky_mask], s=10, color='#b8c0ff', label='sky bundle')
    ax2.axhline(1, color='grey', lw=0.8, ls='dashed')
    ax2.set_xlabel('fiber #', fontsize=15, labelpad=15)
    ax2.set_ylabel('relative throughput', fontsize=15, labelpad=15)
    ax2.set_title(r'median fiber throughput: $\mathrm{median}_{\lambda}\,(F_{fib}(\lambda) / S(\lambda))$', fontsize=15, pad=15)
    ax2.legend(fontsize=11, loc='upper right')

    plot_dir = get_plot_dir(work, 'superflat')
    png_file = '{0}_superflat.png'.format(work['file'])
    fig.savefig(os.path.join(plot_dir, png_file), dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

    return

# ---------------------------------------------------------------------------- #
def rectify(traces, fibres, ws, wf, work, sky_offsets=None):
# ---------------------------------------------------------------------------- #
    '''
    Interpolate each fibre onto the wavelength array: arc wavelength solution with the fibre's zero point and arc
    fibre offset, plus its skyline offset linear in wavelength about the band centre, when given. Each fibre is then
    divided by its fibre flat, when extracted flats are set.
    Returns each fibre's native pixel position of every wavelength array pixel, and the fibre flats (empty if none).
    '''

    # Set zero points fit
    zf = Fit1D([], [], coef=ws['z_coef'], **work['zero_points']['fit'])
    # Set m: nr of columns divide by 2
    m = int(work['cols'] / 2.)
    # Set 'centre': fibre centre (row pixel) at column m
    centre = get_fibre_centre(traces[work['centre_id']], m, work)
    # Set zero point shift in wavelength solution
    zps_shift = wf.coef[0] - zf(centre)
    # Initialise fibre offset
    fibre_offset = 0.
    # Band centre: reference wavelength of the skyline offset slope
    w_centre = 0.5 * (work['we'][0] + work['we'][-1])
    # Initialise native pixel positions dictionary
    positions = {}

    # Loop for extracted fibres...
    for fibre_id, f in fibres.items():

        # Copy 'centre' wavelength fit class object
        twf = copy.deepcopy(wf)
        # Set j: fibre centre (row pixel) at column m
        j = get_fibre_centre(traces[fibre_id], m, work)
        # Check if fibre offsets are set
        if ws['fibre_offsets']:
            # Set offset for fibre
            fibre_offset = ws['fibre_offsets'][fibre_id]

        # Set zero point in wavelength coordinates (zero points) fit
        twf.coef[0] = zf(j) + zps_shift + fibre_offset
        # Update wavelength fit coefficients
        twf.set_coef(twf.coef)
        # Set wavelength array for fit
        w = twf.value(work['p'])
        # Add skyline fibre offset, linear in wavelength
        if sky_offsets is not None:
            offset, slope = sky_offsets[fibre_id]
            w = w + offset + slope * (w - w_centre)
        w = np.around(w, decimals=DEC)
        # Interpolate 1D fibre flux array for evenly spaced wavelength array

        ######## DEBUGGING ###########
        # flip flux array to correct for detector geometry
        f = orient_fibre_flux(f) 
        ##############################

        f = np.interp(work['we'], w, f) # , left=0., right=0.)
        # Update 1D fibre flux array in extracted fibres dictionary
        fibres[fibre_id] = f
        # Native pixel position of each wavelength array pixel (-1 outside the fibre's wavelengths)
        positions[fibre_id] = np.interp(work['we'], w, np.arange(w.size, dtype=float), left=-1., right=-1.)

    # Flat-field each fibre with its fibre flat (relative to the superflat)
    flats = {}
    if work.get('flat_spectra'):
        flats, work['superflat'], work['superflat_smooth'] = fibre_flats(positions, traces, work)
        for fibre_id, ff in flats.items():
            ok = np.isfinite(ff) & (ff > 0)
            fibres[fibre_id] = np.where(ok, fibres[fibre_id] / np.where(ok, ff, 1.), fibres[fibre_id])

    return positions, flats

# ---------------------------------------------------------------------------- #
def set_fibre_offsets(fibres, w_refs, half_widths, work):
# ---------------------------------------------------------------------------- #
    '''
    Offset (reference - centroid) of each reference line in each rectified fibre, NaN where not found.
    '''
    # Initialise fibre offsets dictionary: one offset per reference line
    fibre_offsets = {fibre_id: np.full(len(w_refs), np.nan) for fibre_id in fibres.keys()}

    # Make copy of find peaks dictionary
    find_peaks_dict = work['zero_points']['find_peaks'].copy()
    # Set nr of pixels around guess to use for convolution
    diff = int(0.5 * len(KERN) + 1)

    # Loop for reference wavelengths...
    for k, (w_ref, half_width) in enumerate(zip(w_refs, half_widths)):

        # Set reference wavelength range filter
        w_filter = (work['we'] > w_ref - half_width) * (work['we'] < w_ref + half_width)
        # Set filtered wavelength array
        w = work['we'][w_filter]

        # Loop for extracted fibres...
        for fibre_id, fe in fibres.items():

            # Smooth flux
            f = smooth_flux_array(fe[w_filter], **work['smooth']['arc'])
            # Set height for finding peak(s): 80% flux in range
            find_peaks_dict['height'] = 0.8 * f.max()
            # Find all peaks / features: scipy.signal.find_peaks
            pks, _ = find_peaks(f, **find_peaks_dict)
            # Check nr of peaks found
            if len(pks) == 1:
                # Get peak centroid - wavelength
                peak = centroid(w, f, kern=KERN, guess=w[pks[0]], diff=diff)
                # Check offset
                if abs(w_ref - peak) < work['zero_points']['offset_tolerance']:
                    # Set fibre offset
                    fibre_offsets[fibre_id][k] = w_ref - peak

    return fibre_offsets

# ---------------------------------------------------------------------------- #
def set_skyline_fibre_offsets(traces, fibres, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Wavelength offset of each rectified fibre relative to all fibres, from strong, isolated skylines.
    Per line: catalog - centroid, minus its median over fibres (the part common to all fibres stays with the arc
    solution). Per fibre: linear fit in wavelength about the band centre, returned as (offset, slope);
    (0, 0) with fewer than 10 measured lines.
    '''
    sky_offsets = {fibre_id: (0., 0.) for fibre_id in fibres.keys()}
    # Minimum nr of measured lines for an offset
    min_lines = 10

    # Isolated single catalog skylines
    w_refs, fwhm, windows = select_isolated_sky_lines(work, log, single=True)
    if w_refs.size:
        # Strong lines: sky-fibre median peak above 10x the interline scatter
        med = np.nanmedian([f for fibre_id, f in fibres.items() if traces[fibre_id]['type'] == 'sky'], axis=0)
        interline = ~work['skyline_mask'] & (med != 0)
        base, noise = np.nanmedian(med[interline]), mad_std(med[interline], ignore_nan=True)
        strong = np.array([med[cols].max() - base > 10 * noise for cols in windows])
        w_refs, fwhm = w_refs[strong], fwhm[strong]
    if w_refs.size < min_lines:
        # Add message to log
        msg = '   - skyline fibre offsets: {0} strong isolated skyline(s), arc fibre offsets only'.format(w_refs.size)
        log.message(msg, with_header=False)
        return sky_offsets

    # Offsets per line: window of +/- 2.5 FWHM (isolation distance)
    offsets = set_fibre_offsets(fibres, w_refs, 2.5 * fwhm, work)
    # Relative to all fibres, per line
    line_median = np.nanmedian(np.array(list(offsets.values())), axis=0)
    # Linear fit per fibre about the band centre, one 3-sigma clip of outlying lines
    x = w_refs - 0.5 * (work['we'][0] + work['we'][-1])
    for fibre_id, o in offsets.items():
        rel = o - line_median
        use = np.isfinite(rel)
        if use.sum() < min_lines:
            continue
        slope, offset = np.polyfit(x[use], rel[use], 1)
        resid = rel - (offset + slope * x)
        use &= np.abs(resid) <= 3 * mad_std(resid[use])
        if use.sum() >= min_lines:
            slope, offset = np.polyfit(x[use], rel[use], 1)
        sky_offsets[fibre_id] = (offset, slope)

    # Add message to log
    n_arc = sum(np.isfinite(o).sum() < min_lines for o in offsets.values())
    offset, slope = np.array(list(sky_offsets.values())).T
    msg = ('   - skyline fibre offsets: {0} lines, fibre scatter {1:.4f} A at band centre, {2:.4f} A across the lines, '
           '{3} fibre(s) with arc offsets only').format(w_refs.size, mad_std(offset), mad_std(slope) * np.ptp(w_refs), n_arc)
    log.message(msg, with_header=False)

    skyline_fibre_offsets_plot(work, traces, offsets, w_refs, sky_offsets)

    return sky_offsets

# ---------------------------------------------------------------------------- #
def fit_and_subtract_continuum_for_fibre(key, id, work, log):
# ---------------------------------------------------------------------------- #

    # Set flux array (copy from work dictionary)
    farr = work['f'].copy()
    
    # Check if continuum fit and subtraction are needed
    if work['continuum'][key]:

        # Add message to log
        msg = ' - fit and subtract continuum for fibre {0}'.format(id)
        log.message(msg, with_header=False)

        # Set columns range
        cols = work['continuum'][key]['cols']
        # Set mask for fibre
        fm = (work['p'] > cols[0]) * (work['p'] < cols[1])
        # Fit continuum
        cf = fit_continuum(key, 'fibre', id, work['p'], farr, fm, work, log)
        # Set fibre flux minus continuum fit
        farr -= cf(work['p'])

    return farr

# ---------------------------------------------------------------------------- #
def fit_and_subtract_continuum_for_image(hdu, key, image, work, log, sky_bundle_mask, gpcnt_image):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - fit and subtract continuum'
    log.message(msg, with_header=False)

    # Set nr of image rows and columns
    rows, cols = image.shape
    # Initialise continuum fit image array
    cf_image = np.zeros((rows, cols), dtype=np.float32)
    # Initialise continuum subtracted image array
    cs_image = np.zeros((rows, cols), dtype=np.float32)
    # Initialise mask array
    mask = np.ones((rows, cols), dtype=bool)
    # Set 'x' (wavelength) array
    xarr = work['we']
    # broadcast skyline mask (True = on a skyline) to the full image shape
    skyline_image_mask = np.broadcast_to(work['skyline_mask'], (rows, cols))

    # Fibres whose continuum fit gets its own diagnostic plot -- the object-bundle fibres with the most good pixels
    n_diagnostic_fibers = 10
    n_good = np.where(~sky_bundle_mask, np.sum(gpcnt_image, axis=1), -np.inf)
    diagnostic_rows = set(np.argsort(n_good)[-n_diagnostic_fibers:])
    if work['output']['plot_continuum_fit']:
        log.message('   - diagnostic plots for continuum fit', with_header=False)

    # Counts for a single post-loop summary line
    min_pts = work['continuum'][key].get('min_points', 12)
    skipped_too_few = 0
    skipped_fit_failed = 0

    # Loop for image rows...
    for i in range(rows):

        # Set 'y' (row flux) array
        yarr = image[i, :].copy()
        # Set mask to exclude 'empty' curved edges of image
        edges_image_mask = set_curve_mask_for_row(mask, i, yarr, work)

        edges_row_mask = edges_image_mask[i,:]       # mask to be applied during and after continuum fitting
        skyline_row_mask = skyline_image_mask[i, :]  # mask to be applied during continuum fitting

        # set masks for continuum fitting (1D version for fitting and 2D version for plotting)
        image_fit_mask = edges_image_mask & ~skyline_image_mask
        # Unusable pixels (no valid extraction) are left out of the fit
        usable_row_mask = gpcnt_image[i, :] != 0
        row_fit_mask = edges_row_mask & ~skyline_row_mask & usable_row_mask

        plot = i in diagnostic_rows

        # Fit continuum
        cf = fit_continuum(key, 'fiber', i, xarr, yarr, row_fit_mask, work, log, plot=plot, quiet=True, gpcnt=gpcnt_image[i])

        # if unable to dertermine continuum with skylines masked, try again with just edge mask
        if cf is None:
            cf = fit_continuum(key, 'fiber', i, xarr, yarr, edges_row_mask & usable_row_mask, work, log, plot=plot, quiet=True, gpcnt=gpcnt_image[i])
        # if it still fails ...
        if cf is None:
            if int(np.count_nonzero(edges_row_mask)) < min_pts:
                skipped_too_few += 1
            else:
                skipped_fit_failed += 1
            continue

        # Evaluate continuum fit
        cf_vals = cf(xarr)
        # If fit failed on a fibre (with few good pixels), replace NaN or Inf values with zeros
        if not np.all(np.isfinite(cf_vals[edges_row_mask])):
            cf_vals = np.zeros_like(cf_vals)
        # Set continuum fit in continuum fit image array
        cf_image[i][edges_row_mask] = cf_vals[edges_row_mask]
         # Set row flux minus continuum fit in continuum subtracted image array
        cs_image[i][edges_row_mask] = yarr[edges_row_mask] - cf_vals[edges_row_mask]

    if skipped_too_few or skipped_fit_failed:
        log.message('   - continuum fit: skipped {0}/{1} row(s) (too few unmasked points: {2}, fit failed: {3})'.format(
            skipped_too_few + skipped_fit_failed, rows, skipped_too_few, skipped_fit_failed), with_header=False)

    # Set mask in work dictionary (ignore edges throughout the rest of the reduction, but keep skyline regions)
    work['image_mask'] = edges_image_mask

    # visualize this mask
    continuum_fit_mask_diagnostic_plot(work, xarr, image_fit_mask)

    return cf_image, cs_image
    
# ---------------------------------------------------------------------------- #
def fit_continuum(key, tag, id, xarr, yarr, mask, work, log, yerr=None, plot=False, quiet=False, gpcnt=None):
# ---------------------------------------------------------------------------- #

    # Check if flux must be sigma clipped
    if work['continuum'][key]['sigma_clip']:
        # Clip 'y' (flux) array
        ysig = sigma_clip(yarr, **work['continuum'][key]['sigma_clip'])

    else:
        ysig = yarr

    # check if there are enough points to constrain the fit
    npts = int(np.count_nonzero(mask))
    min_pts = work['continuum'][key].get('min_points', 12)   # >= (fit order + 1), with margin
    if npts < min_pts:
        if not quiet:
            log.message('   - {0} {1}: only {2} unmasked points; skipping'.format(tag, id, npts),
                        with_header=False)
        return None

    fit_cfg = work['continuum'][key]['fit']
    band_polyorder = work['continuum'][key].get('band_polyorder')
    if band_polyorder:
        fit_cfg = dict(fit_cfg, order=band_polyorder[work['band']])

    try:
        # Fit continuum -- yerr (if given) weights the fit and lets cf.err_at() propagate its uncertainty
        cf = Fit1D(xarr[mask], ysig[mask], yerr=yerr[mask] if yerr is not None else None, **fit_cfg)
    except SALTError:
        if not quiet:
            log.message('   - {0} {1}: continuum fit failed (SVD); skipping'.format(tag, id),
                        with_header=False)
        return None

    # Plot continuum fit
    if plot:
        plot_continuum_fit(key, tag, id, xarr, yarr, ysig, cf, mask, work, log, gpcnt=gpcnt)
    return cf

# ---------------------------------------------------------------------------- #
def continuum_fit_mask_diagnostic_plot(work, xarr, mask):
# ---------------------------------------------------------------------------- #
    '''
    plotting the mask used during continuum fitting.
    Masks out zero flux pixels on the edges of the rectified image and strong skyline regions.
    '''
    plt.figure(1, figsize=(16, 9), tight_layout=True)
    ext = (xarr.min(), xarr.max(), 0, mask.shape[0])
    plt.imshow(mask, extent=ext, origin='lower', aspect='auto', cmap='gray', vmin=0, vmax=1)

    plt.xlabel('wavelength [A]', fontsize=12, labelpad=15)
    plt.ylabel('fiber #', fontsize=12, labelpad=15)
    
    # Set png file
    plot_dir = get_plot_dir(work, 'continuum_fitting')
    png_file = '{0}_continuum_fit_mask.png'.format(work['file'])
    # Add output directory path to png file
    filepath = os.path.join(plot_dir, png_file)
    # Save plot as png
    plt.savefig(filepath, dpi=180, format='png', bbox_inches="tight")
    plt.close()

    return


# ---------------------------------------------------------------------------- #
def product_object(hdulist):
# ---------------------------------------------------------------------------- #
    """
    OBJECT from OBSINFO of reduced product, (if not available, use PRIMARY).
    """
    names = [e.name for e in hdulist]
    hdr = hdulist['OBSINFO'].header if 'OBSINFO' in names else hdulist[PRIMARY].header
    return hdr['OBJECT']

# ---------------------------------------------------------------------------- #
def product_flux_data(hdulist):
# ---------------------------------------------------------------------------- #
    """
    FLUX-extension data of reduced product (if not available, use SCI).
    """
    names = [e.name for e in hdulist]
    return (hdulist['FLUX'] if 'FLUX' in names else hdulist[SCI]).data


# ---------------------------------------------------------------------------- #
def sky_scale_projection(sci_image, sky_image, line_mask, axis, n_sigma, n_iter, sci_var=None, sky_var=None):
# ---------------------------------------------------------------------------- #
    '''
    Multiplicative scale that matches the sky-frame sky lines to the science-frame sky lines before subtraction.

    Inverse-variance weighted least-squares projection over skyline pixels:
            scale = sum(w * sky * sci) / sum(w * sky * sky)
    where w = 1 / (sci_var + scale^2 * sky_var) is the inverse variance of the residual, 
    re-evaluated every iteration from the current scale estimate (starting from scale=1)
    '''

    # Work on a copy of the fit mask so outliers can be rejected iteratively
    use = line_mask.copy()
    # Initialise the scale factors to unity (no scaling)
    scale = np.ones(sci_image.shape[1 - axis], dtype=np.float32)
    scale_var = np.zeros_like(scale)
    weighted = sci_var is not None and sky_var is not None

    # Iterate: fit the projection, reject residual outliers, refit
    for _ in range(n_iter):

        # Inverse-variance weight of the residual (sci - scale*sky) at the current scale
        # estimate; unweighted (w=1) if no variance arrays were supplied
        if weighted:
            scale_2d = scale[None, :] if axis == 0 else scale[:, None]
            resid_var = sci_var + scale_2d ** 2 * sky_var
            w = np.where(np.isfinite(resid_var) & (resid_var > 0), 1.0 / resid_var, 0.0)
        else:
            w = 1.0

        # Weighted least-squares projection sum(w*sky*sci) / sum(w*sky*sky) over the fit pixels
        num = np.sum(np.where(use, w * sky_image * sci_image, 0.0), axis=axis)
        den = np.sum(np.where(use, w * sky_image * sky_image, 0.0), axis=axis)

        # Reset to unity, then set the scale only where there is sky signal to fit
        scale = np.ones_like(den, dtype=np.float32)
        good = den > 0.
        scale[good] = num[good] / den[good]

        # Sky-subtraction residual with the current scale
        scale_2d = scale[None, :] if axis == 0 else scale[:, None]
        resid = sci_image - scale_2d * sky_image
        # Scale variance; from the residual scatter when unweighted
        if weighted:
            scale_var = np.where(good, 1. / np.where(good, den, 1.), 0.).astype(np.float32)
        else:
            n_use = np.sum(use, axis=axis)
            chi2 = np.sum(np.where(use, resid ** 2, 0.0), axis=axis) / np.maximum(n_use - 1, 1)
            scale_var = np.where(good, chi2 / np.where(good, den, 1.), 0.).astype(np.float32)
        # Robust scatter of the residual over the fit pixels (per collapsed line)
        scatter = mad_std(np.where(use, resid, np.nan), axis=axis, ignore_nan=True)
        scatter = scatter[None, :] if axis == 0 else scatter[:, None]
        # Reject pixels beyond n_sigma * scatter before the next iteration
        use = use & (np.abs(resid) <= n_sigma * np.where(scatter > 0, scatter, np.inf))

    return scale, scale_var

# ---------------------------------------------------------------------------- #
def continuum_fit_variance(cs_image, cf_image, work):
# ---------------------------------------------------------------------------- #
    '''
    Variance of each fibre's continuum fit from its interline scatter.
    '''
    fit_cfg = work['continuum']['sci']
    order = fit_cfg['band_polyorder'][work['band']] if fit_cfg.get('band_polyorder') else fit_cfg['fit']['order']
    x = work['we']
    V = np.polynomial.legendre.legvander(2 * (x - x.min()) / (x.max() - x.min()) - 1, order)
    var = np.zeros_like(cf_image, dtype=np.float32)
    for i in range(cf_image.shape[0]):
        fit = (cf_image[i] != 0) & ~work['skyline_mask'] & np.isfinite(cs_image[i])
        if fit.sum() <= order + 1:
            continue
        cov = mad_std(cs_image[i, fit]) ** 2 * np.linalg.pinv(np.dot(V[fit].T, V[fit]))
        var[i] = np.sum(np.dot(V, cov) * V, axis=1)
    return np.where(cf_image != 0, var, 0.)

# ---------------------------------------------------------------------------- #
def skyline_relchi2(resid, var, n_fit):
# ---------------------------------------------------------------------------- #
    '''
    Relative chi-square of sky-subtracted residuals per column, at least 1
    (same method is used in SDSS skysubtract)
    '''
    ok = np.isfinite(resid) & np.isfinite(var) & (var > 0)
    chi2 = np.where(ok, resid ** 2 / np.where(ok, var, 1.), np.nan)
    n = ok.sum(axis=0)
    good = n > n_fit + 1
    relchi2 = np.ones(resid.shape[1])
    # 67th percentile of each column, corrected for the fitted parameters
    rel = np.nanquantile(chi2[:, good], 2. / 3., axis=0, method='inverted_cdf') * n[good] / (n[good] - n_fit)
    relchi2[good] = np.clip(rel, 1, None)
    return relchi2

# ---------------------------------------------------------------------------- #
def variance_of_median(var_bundle, valid_edge):
# ---------------------------------------------------------------------------- #
    '''
    Variance of the per-column nanmedian across valid rows.
    '''
    usable = valid_edge & np.isfinite(var_bundle) & (var_bundle > 0)
    n_valid = usable.sum(axis=0)
    mean_var = np.full(var_bundle.shape[1], np.inf, dtype=np.float32)
    good = n_valid > 0
    mean_var[good] = np.nanmean(np.where(usable[:, good], var_bundle[:, good], np.nan), axis=0)
    return np.where(good, (np.pi / 2) * mean_var / np.maximum(n_valid, 1), np.inf).astype(np.float32)

# ---------------------------------------------------------------------------- #
def fit_sky_bundle_continuum(sky_bundle_mask, sci_cs_image, sci_cf_image, sky_cs_image, sky_cf_image,
                              sci_variance_image, sky_a_ivar, continuum_interline_col, xarr, cfg, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Sky-bundle median spectrum (science, sky) and their continuum fits.
    '''
    if sky_bundle_mask.sum() < 3:
        return None, None, None, None, None, None, None

    raw_sci = (sci_cs_image + sci_cf_image)[sky_bundle_mask]
    raw_sky = (sky_cs_image + sky_cf_image)[sky_bundle_mask]

    valid_edge = (raw_sci != 0) & (raw_sky != 0) & np.isfinite(raw_sci) & np.isfinite(raw_sky)
    has_cols = valid_edge.any(axis=0)
    med_sci = np.zeros(sci_cf_image.shape[1], dtype=np.float32)
    med_sky = np.zeros(sci_cf_image.shape[1], dtype=np.float32)
    med_sci[has_cols] = np.nanmedian(np.where(valid_edge[:, has_cols], raw_sci[:, has_cols], np.nan), axis=0)
    med_sky[has_cols] = np.nanmedian(np.where(valid_edge[:, has_cols], raw_sky[:, has_cols], np.nan), axis=0)

    # Variance of each median -- weights the fits below
    fit_mask = has_cols & continuum_interline_col
    sci_var_rows = sci_variance_image[sky_bundle_mask]
    med_sci_var = variance_of_median(sci_var_rows, valid_edge)
    sci_yerr = np.sqrt(med_sci_var) if np.any(np.isfinite(med_sci_var[fit_mask])) else None
    sky_yerr = None
    if sky_a_ivar is not None:
        sky_var_rows = np.where(sky_a_ivar > 0, 1.0 / sky_a_ivar, np.inf).astype(np.float32)[sky_bundle_mask]
        med_sky_var = variance_of_median(sky_var_rows, valid_edge)
        sky_yerr = np.sqrt(med_sky_var) if np.any(np.isfinite(med_sky_var[fit_mask])) else None

    obj_cf = fit_continuum('sky_bundle', 'median', 'science', xarr, med_sci, fit_mask, work, log, yerr=sci_yerr)
    sky_cf = fit_continuum('sky_bundle', 'median', 'sky', xarr, med_sky, fit_mask, work, log, yerr=sky_yerr)
    if obj_cf is None or sky_cf is None:
        return med_sci, med_sky, None, None, None, None, None
    obj_fit_curve = obj_cf(xarr)
    sky_fit_curve = sky_cf(xarr)
    obj_fit_err = obj_cf.err_at(xarr)
    sky_fit_err = sky_cf.err_at(xarr)

    # Columns too low in counts/s can't constrain anything derived from the fits
    floor = cfg['continuum_floor']
    valid = fit_mask & (obj_fit_curve > floor) & (sky_fit_curve > floor)

    return med_sci, med_sky, obj_fit_curve, sky_fit_curve, obj_fit_err, sky_fit_err, valid

# ---------------------------------------------------------------------------- #
def find_sky_product(key, trg_name, work, ext=None):
# ---------------------------------------------------------------------------- #
    for entry in work['exposures']['sky'][work['wrk_config']].get(key, []):
        with fits.open(entry['file'], mode='readonly') as skyhdu:
            if product_object(skyhdu) != trg_name:
                continue
            if ext is None:
                return product_flux_data(skyhdu).copy()
            if ext in [e.name for e in skyhdu]:
                return skyhdu[ext].data.copy()
    return None

# ---------------------------------------------------------------------------- #
def load_sky_frame(trg_name, work, log):
# ---------------------------------------------------------------------------- #
    # Check sky exposures
    if 'sky' not in work['exposures'].keys():
        # Add message to log
        msg = '   - no sky images!'
        log.message(msg, with_header=False)
        # Get outa here!
        return None
    if work['wrk_config'] not in work['exposures']['sky'].keys():
        # Add message to log
        msg = '   - {0}: sky image not found!'.format(work['wrk_config'])
        log.message(msg, with_header=False)
        # Get outa here!
        return None

    # Sky frame products for the target
    sky_cf_image = find_sky_product('cf', trg_name, work)
    sky_cs_image = find_sky_product('cs', trg_name, work)
    for image, name in ((sky_cf_image, 'continuum fit'), (sky_cs_image, 'continuum subtracted')):
        if image is None:
            # Add message to log
            msg = '   - {0}: sky {1} image not found!'.format(work['wrk_config'], name)
            log.message(msg, with_header=False)
            # Get outa here!
            return None
    # Sky exposure's per-fibre extraction variance
    sky_a_ivar = find_sky_product('a', trg_name, work, ext='IVAR')

    return sky_cf_image, sky_cs_image, sky_a_ivar

# ---------------------------------------------------------------------------- #
def load_sky_fibre_offsets(trg_name, traces, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Skyline fibre offsets (offset, slope) of the target's sky frame (FIBERMAP SKY_OFFSET, SKY_SLOPE of its 'a'
    product), by fibre id. None without a sky frame.
    '''
    if work['wrk_config'] not in work['exposures'].get('sky', {}):
        return None
    fibermap = find_sky_product('a', trg_name, work, ext='FIBERMAP')
    if fibermap is None or not {'SKY_OFFSET', 'SKY_SLOPE'} <= set(fibermap.columns.names):
        return None
    # IFU_ID repeats between the object and sky bundles: match on (TYPE, IFU_ID)
    offsets = dict(zip(zip(fibermap['TYPE'], fibermap['IFU_ID']), zip(fibermap['SKY_OFFSET'], fibermap['SKY_SLOPE'])))

    # Add message to log
    msg = '   - skyline fibre offsets: from sky frame'
    log.message(msg, with_header=False)

    return {fibre_id: offsets.get((trace['type'], trace['ifu_id']), (0., 0.)) for fibre_id, trace in traces.items()}

# ---------------------------------------------------------------------------- #
def select_isolated_sky_lines(work, log, single=False):
# ---------------------------------------------------------------------------- #
    '''
    Centre, FWHM and column window of isolated, catalog skylines.
    '''
    we = work['we']
    centres, fwhms, windows = [], [], []

    # Catalog lines within the wavelength range, and their FWHM
    sky_waves = load_sky_lines(work, log)
    sky_waves = sky_waves[(sky_waves > we[0]) & (sky_waves < we[-1])]
    if sky_waves.size == 0:
        return np.array(centres), np.array(fwhms), windows
    fwhm = sky_waves / evaluate_resolution(work['specres_fit'], sky_waves)
    wmin, wmax = load_blended_sky_lines(work, log)

    # Group lines too close to resolve
    groups = [[0]]
    for i in range(1, sky_waves.size):
        if sky_waves[i] - sky_waves[groups[-1][-1]] < 0.6 * fwhm[i]:
            groups[-1].append(i)
        else:
            groups.append([i])

    for k, group in enumerate(groups):
        if single and len(group) > 1:
            continue
        lo, hi = sky_waves[group[0]], sky_waves[group[-1]]
        f = fwhm[group].mean()
        prev_hi = sky_waves[groups[k - 1][-1]] if k > 0 else -np.inf
        next_lo = sky_waves[groups[k + 1][0]] if k < len(groups) - 1 else np.inf
        # No other catalog line within 2.5 FWHM
        isolated = (lo - prev_hi >= 2.5 * f) and (next_lo - hi >= 2.5 * f)
        blended = np.any((hi >= wmin - f) & (lo <= wmax + f))
        if isolated and not blended:
            # Window of +/- 1.5 FWHM
            cols = np.flatnonzero((we >= lo - 1.5 * f) & (we <= hi + 1.5 * f))
            if cols.size:
                centres.append(sky_waves[group].mean())
                fwhms.append(f)
                windows.append(cols)

    return np.array(centres), np.array(fwhms), windows

# ---------------------------------------------------------------------------- #
def integrated_line_fluxes(image, var, windows):
# ---------------------------------------------------------------------------- #
    '''
    Summed flux and variance of each fibre in each column window.
    '''
    flux = np.full((image.shape[0], len(windows)), np.nan)
    flux_var = np.full_like(flux, np.nan)
    for j, cols in enumerate(windows):
        sub, sub_var = image[:, cols], var[:, cols]
        ok = np.all(np.isfinite(sub) & (sub != 0) & np.isfinite(sub_var), axis=1)
        flux[ok, j] = sub[ok].sum(axis=1)
        flux_var[ok, j] = sub_var[ok].sum(axis=1)
    return flux, flux_var

# ---------------------------------------------------------------------------- #
def sky_bundle_template(image, var, sky_bundle_mask, work):
# ---------------------------------------------------------------------------- #
    '''
    Spectral channel fit of sky-bundle fibres to generate a slit profile.
    Variance comes from the sky fibres' scatter about the model.
    '''
    rows, cols = image.shape
    sky = np.flatnonzero(sky_bundle_mask)
    # Sky-fibre pixels with data and, when given, a valid variance
    good = np.isfinite(image[sky]) & (image[sky] != 0)
    if var is not None:
        good &= np.isfinite(var[sky]) & (var[sky] > 0)
    data = np.where(good, image[sky], np.nan)
    model = np.full((rows, cols), np.nan)
    model_var = np.full((rows, cols), np.nan)

    cfg = work['sky_scaling']
    order = cfg['slit_profile_order']
    s = (work['slit_pos'] - work['slit_pos'].mean()) / work['slit_pos'].std()
    A = np.vstack([s ** k for k in range(order + 1)]).T
    # One weight per sky fibre
    if var is None:
        w = np.ones(sky.size)
    else:
        w = 1. / np.nanmedian(np.where(good, var[sky], np.nan), axis=1)
        w = np.where(np.isfinite(w), w, 0.)
    for c in range(cols):
        use = good[:, c] & (w > 0)
        if use.sum() <= order + 1:
            continue
        # Iterative sigma-clipping of sky fibres about the fit
        for _ in range(cfg['n_iter']):
            Au = A[sky[use]]
            Aw = Au * w[use, None]
            coef = np.linalg.solve(np.dot(Au.T, Aw), np.dot(Aw.T, data[use, c]))
            resid = data[:, c] - np.dot(A[sky], coef)
            keep = good[:, c] & (w > 0) & (np.abs(resid) <= cfg['n_sigma'] * mad_std(resid[use]))
            if keep.sum() <= order + 1 or np.array_equal(keep, use):
                break
            use = keep
        Au = A[sky[use]]
        Aw = Au * w[use, None]
        P = np.linalg.solve(np.dot(Au.T, Aw), Aw.T)   # coefficients = np.dot(P, y)
        L = np.dot(A, P)                              # each fibre's model as a weighted sum of sky fibres
        y = data[use, c]
        model[:, c] = np.dot(L, y)
        if var is None:
            s2 = np.sum((y - np.dot(Au, np.dot(P, y))) ** 2) / (use.sum() - order - 1)
            model_var[:, c] = np.sum(L ** 2, axis=1) * s2
        else:
            model_var[:, c] = np.dot(L ** 2, var[sky[use], c])

    return model, model_var

# ---------------------------------------------------------------------------- #
def model_sky_bundle(sci_cs_image, sci_cf_image, sci_var_image, sky_bundle_mask, scale_continuum, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Sky model in every fibre from the science frame's own sky-bundle fibres.
    Sky fibres are flattened by their strong isolated skyline fluxes and modelled per wavelength across the slit.
    '''
    # Integrated flux of the isolated skylines in every fibre
    _, _, windows = select_isolated_sky_lines(work, log)
    flux, flux_var = integrated_line_fluxes(sci_cs_image, sci_var_image, windows)
    # Strong lines: measured in every sky fibre, median sky-fibre S/N above 20
    sky_flux = flux[sky_bundle_mask]
    snr = np.nanmedian(sky_flux / np.sqrt(flux_var[sky_bundle_mask]), axis=0)
    strong = np.flatnonzero(np.all(np.isfinite(sky_flux), axis=0) & (snr > 20))
    if strong.size == 0:
        raise SALTError('sky bundle: no strong isolated skylines to flatten the sky fibres')
    strong_windows = [windows[j] for j in strong]

    # Skyflat: each fibre's median strong-line flux relative to the sky-bundle median
    ref = np.nanmedian(sky_flux[:, strong], axis=0)
    skyflat = np.nanmedian(flux[:, strong] / ref[None, :], axis=1)
    flat = np.where(skyflat > 0, skyflat, np.nan)[:, None]

    # Sky model across the slit at every wavelength: skylines flattened; continuum flattened only when it is later scaled
    cs_flat = sci_cs_image / flat
    sky_cs_model, sky_cs_var = sky_bundle_template(cs_flat, sci_var_image / flat ** 2, sky_bundle_mask, work)
    cf = sci_cf_image / flat if scale_continuum else sci_cf_image
    sky_cf_model, sky_cf_var = sky_bundle_template(cf, None, sky_bundle_mask, work)

    # Inputs of the sky-model diagnostic plot
    plot_inputs = {'cs_flat': cs_flat, 'model': sky_cs_model, 'windows': strong_windows}

    # No model where there is no model or the fibre itself has no data
    valid = work['image_mask']
    return (np.where(valid, np.nan_to_num(sky_cs_model), 0.), np.where(valid, np.nan_to_num(sky_cs_var), 0.),
            np.where(valid, np.nan_to_num(sky_cf_model), 0.), np.where(valid, np.nan_to_num(sky_cf_var), 0.),
            plot_inputs)

# ---------------------------------------------------------------------------- #
def subtract_sky(hdu, sci_cf_image, sci_cs_image, sky_bundle_mask, sci_variance_image, gpcnt_image, fiber_ids, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Subtract skylines and the sky continuum from the object-bundle fibres.
    '''
    # Add message to log
    msg = ' - subtract sky'
    log.message(msg, with_header=False)

    # Set target name (OBJECT)
    trg_name = hdu[PRIMARY].header['OBJECT']
    # Set sky source: separate sky frame or the science frame's own sky bundle
    sky = work['sky_scaling']['sky']
    # Calibration standards: no residual-skyline flagging, no continuum scaling
    is_standard = any(trg_name.strip().upper().startswith(p.upper()) for p in work['sky_scaling']['skip_for_objects'])
    # Sky-continuum scaling
    scale_continuum = work['sky_scaling']['continuum']['enable'] and not is_standard

    obj_bundle_mask = ~sky_bundle_mask   # exclude sky-bundle fibres

    # Science exposure's IVAR
    sci_var_image = sci_variance_image

    # Load sky frame images; without a sky frame, fall back to the sky bundle
    sky_frame = load_sky_frame(trg_name, work, log) if sky == 'sky_frame' else None
    if sky == 'sky_frame' and sky_frame is None:
        # Add message to log
        msg = '   - no sky frame for {0}: sky-bundle subtraction'.format(trg_name)
        log.message(msg, with_header=False)
        sky = 'sky_bundle'

    if sky == 'sky_frame':
        sky_cf_image, sky_cs_image, sky_a_ivar = sky_frame
        # Sky exposure's IVAR
        sky_var_image = np.where(sky_a_ivar > 0, 1.0 / sky_a_ivar, np.inf).astype(np.float32) if sky_a_ivar is not None else None
        sky_cf_var_image = None
        sky_model = None

    else:
        # Model the sky in every fibre from the science frame's own sky bundle
        sky_cs_image, sky_var_image, sky_cf_image, sky_cf_var_image, sky_model = model_sky_bundle(
            sci_cs_image, sci_cf_image, sci_var_image, sky_bundle_mask, scale_continuum, work, log)
        sky_a_ivar = None

    # Scale and subtract the sky lines
    lines = subtract_skylines(sci_cs_image, sky_cs_image, sci_var_image, sky_var_image, sky_bundle_mask, is_standard, sky, work, log)
    # Scale and subtract the sky continuum
    cont = subtract_skycontinuum(sci_cs_image, sci_cf_image, sky_cs_image, sky_cf_image, sky_cf_var_image,
                                 lines['scale_fiber'], lines['scale_fiber_var'], sci_variance_image, sky_a_ivar,
                                 sky_bundle_mask, is_standard, sky, work, log)

    # Sky-subtracted science, without and with its continuum
    sci_image = lines['subtracted']
    sci_image_with_cont = sci_image + cont['subtracted']

    # Add sky subtracted header key, noting whether continuum scaling was included
    value = time.asctime(time.localtime())
    if cont['applied'] or sky == 'sky_bundle':
        comment = 'Image has been sky (line + continuum) subtracted'
    elif is_standard:
        comment = 'Image has been sky (line + continuum) subtracted; continuum scaling skipped for bright calibration standard'
    elif work['sky_scaling']['continuum']['enable']:
        comment = 'Image has been sky (line + continuum) subtracted; continuum scaling failed, used unscaled sky continuum'
    else:
        comment = 'Image has been sky (line + continuum) subtracted; continuum scaling disabled, used unscaled sky continuum'
    hdu['Primary'].header['SKYSUB'] = (value, comment)
    # Add sky source header key
    hdu['Primary'].header['SKYSRC'] = (sky, 'sky source for sky subtraction')

    # Combine with the science exposure's own extraction variance -- final output is object-bundle only
    variance_image_sky_sub = (sci_variance_image
                               + cont['variance']
                               + lines['variance'])
    fiber_ids_obj = np.array(fiber_ids)[obj_bundle_mask]

    # Diagnostic plots
    sky_subtraction_plots(work, sky, lines, cont, sci_cs_image, sci_cf_image, sky_cs_image, sky_cf_image, sci_image_with_cont,
                          sci_variance_image, variance_image_sky_sub, gpcnt_image, fiber_ids_obj, sky_bundle_mask, sky_model)

    return (sci_image[obj_bundle_mask], sci_image_with_cont[obj_bundle_mask], lines['sky_scaled'][obj_bundle_mask],
            cont['scaled'][obj_bundle_mask], variance_image_sky_sub[obj_bundle_mask], fiber_ids_obj)

# ---------------------------------------------------------------------------- #
def subtract_skylines(sci_cs_image, sky_cs_image, sci_var_image, sky_var_image, sky_bundle_mask, is_standard, sky, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Scale the skylines to the science frame and subtract them.
    '''
    obj_bundle_mask = ~sky_bundle_mask

    interline_mask = ~work['skyline_mask']
    if is_standard or not interline_mask.any():
        resid_skyline_mask = np.zeros_like(interline_mask)
    else:
        # flag columns with excess signal which are not already in the catalog mask
        if sky == 'sky_frame':
            sky_resid = np.nanmedian(sky_cs_image[obj_bundle_mask], axis=0)
        else:
            sky_resid = np.nanmedian(sci_cs_image[sky_bundle_mask], axis=0)
        resid_med = np.nanmedian(sky_resid[interline_mask])
        resid_sigma = mad_std(sky_resid[interline_mask], ignore_nan=True)
        resid_skyline_mask = (sky_resid - resid_med > work['sky_scaling']['residual_sigma'] * resid_sigma) & interline_mask
    scale_mask = work['skyline_mask'] | resid_skyline_mask

    msg = '   - skyline mask: {0} extra column(s) flagged from sky-bundle residual'.format(resid_skyline_mask.sum())
    log.message(msg, with_header=False)

    # Broadcast the skyline mask (True = on a skyline) to the full image shape
    rows, cols = sci_cs_image.shape
    line_mask = np.broadcast_to(scale_mask, (rows, cols))     # True on sky lines (the fit region)
    interline_image_mask = line_mask.astype(np.float32)       # 1.0 on sky lines, 0.0 on interline
    fit_line_mask = line_mask & obj_bundle_mask[:, None]       # True on sky lines used to fit the scale, object-bundle fibres only

    # Residual sigma-clipping parameters for the sky-scale fit
    n_sigma = work['sky_scaling']['n_sigma']
    n_iter = work['sky_scaling']['n_iter']

    if sky == 'sky_frame':
        # Wavelength-dependent scale (per column), fit across fibres
        scale_wave, scale_wave_var = sky_scale_projection(sci_cs_image, sky_cs_image, fit_line_mask, axis=0, n_sigma=n_sigma, n_iter=n_iter, sci_var=sci_var_image, sky_var=sky_var_image)
        # Residual fibre-dependent scale (per row), fit across wavelengths on the wavelength-scaled sky
        scale_fiber, scale_fiber_var = sky_scale_projection(sci_cs_image, sky_cs_image * scale_wave[None, :], fit_line_mask, axis=1, n_sigma=n_sigma, n_iter=n_iter, sci_var=sci_var_image, sky_var=None if sky_var_image is None else sky_var_image * scale_wave[None, :] ** 2)
    else:
        # Fibre-dependent scale (per row), fit across wavelengths on the sky model, for every fibre
        scale_fiber, scale_fiber_var = sky_scale_projection(sci_cs_image, sky_cs_image, line_mask, axis=1, n_sigma=n_sigma, n_iter=n_iter, sci_var=sci_var_image, sky_var=sky_var_image)
        # No wavelength-dependent scale
        scale_wave = np.ones(cols, dtype=np.float32)
        scale_wave_var = np.zeros(cols, dtype=np.float32)
    # Combined separable scaling image (fibre x wavelength)
    scaling_image = scale_fiber[:, None] * scale_wave[None, :]

    # Apply the scaling on the sky lines only
    scaling_image_masked = scaling_image * interline_image_mask
    # interline regions and any near-zero / negative scale factors are left unscaled
    scaling_image_masked[scaling_image_masked < 1e-2] = 1.

    # Scale the sky continuum-subtracted image and subtract it from the science image
    sky_cs_scaled = sky_cs_image * scaling_image_masked
    sci_image = sci_cs_image - sky_cs_scaled  # skylines subtracted !

    # Sky exposure's shot/read noise, scaled by the applied sky-line scale factor
    if sky_var_image is not None:
        sky_noise_variance = (scaling_image_masked ** 2) * sky_var_image
    else:
        sky_noise_variance = np.zeros_like(sci_cs_image, dtype=np.float32)
    # Scale-fit uncertainty on the scaled sky lines
    scaled = (interline_image_mask > 0) & (scaling_image >= 1e-2)
    scaling_var = scale_fiber[:, None] ** 2 * scale_wave_var[None, :] + scale_wave[None, :] ** 2 * scale_fiber_var[:, None]
    scale_fit_variance = np.where(scaled, sky_cs_image ** 2 * scaling_var, 0.).astype(np.float32)

    terms = {'sky noise': sky_noise_variance, 'line scales': scale_fit_variance}
    # Residuals measured on the sky fibres, or on the object fibres' skyline columns for a sky frame
    total_var = sci_var_image + sum(terms.values())
    valid = (sci_cs_image != 0) & np.isfinite(sci_image) & np.isfinite(total_var) & (total_var > 0)
    if sky == 'sky_frame':
        rows, n_fit = obj_bundle_mask, 1
        valid &= line_mask
    else:
        rows, n_fit = sky_bundle_mask, work['sky_scaling']['slit_profile_order'] + 1
    relchi2 = skyline_relchi2(np.where(valid, sci_image, np.nan)[rows], total_var[rows], n_fit)
    sky_noise = np.nan_to_num(np.nanmedian(np.where(valid, total_var, np.nan)[rows], axis=0))
    # Variance raised so these residuals have a chi-square of 1
    terms['skyline residual'] = (np.zeros_like(sci_cs_image) + ((relchi2 - 1) * sky_noise)[None, :]).astype(np.float32)

    return {'subtracted': sci_image, 'sky_scaled': sky_cs_scaled, 'variance': sum(terms.values()),
            'noise_variance': terms['sky noise'] + terms['line scales'],   # without the empirical residual term
            'scale_wave': scale_wave, 'scale_fiber': scale_fiber, 'scale_fiber_var': scale_fiber_var, 'scaling': scaling_image_masked,
            'line_mask': line_mask, 'interline_image_mask': interline_image_mask}

# ---------------------------------------------------------------------------- #
def subtract_skycontinuum(sci_cs_image, sci_cf_image, sky_cs_image, sky_cf_image, sky_cf_var_image, scale_fiber, scale_fiber_var,
                          sci_variance_image, sky_a_ivar, sky_bundle_mask, is_standard, sky, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Scale the sky continuum to the science frame and subtract it.
    '''
    cfg = work['sky_scaling']['continuum']
    obj_bundle_mask = ~sky_bundle_mask
    # Per-column (non-skyline) mask. This is same one used for object-bundle fiber continuum fits
    continuum_interline_col = ~work['skyline_mask']
    xarr = work['we']

    sky_cf_image_scaled = sky_cf_image.copy()
    # Variance terms of the sky continuum
    terms = {}

    # Each fibre's skyline scale; near-zero / negative / failed scales are left unscaled
    usable = np.isfinite(scale_fiber) & (scale_fiber >= 1e-2)
    cont_scale = np.where(usable, scale_fiber, 1.)
    cont_scale_var = np.where(usable, scale_fiber_var, 0.)

    ratio = None
    fit_curves = None
    scale_sky_cont = False
    if cfg['enable'] and not is_standard and sky == 'sky_bundle':
        # Sky-bundle continuum model scaled by each fibre's skyline scale
        sky_cf_image_scaled = sky_cf_image * cont_scale[:, None]
        terms['continuum model'] = np.nan_to_num(cont_scale[:, None] ** 2 * sky_cf_var_image).astype(np.float32)
        terms['continuum scale'] = (sky_cf_image ** 2 * cont_scale_var[:, None]).astype(np.float32)
        scale_sky_cont = True

    elif sky == 'sky_bundle':
        # Sky-bundle continuum model, unscaled
        terms['continuum model'] = np.nan_to_num(sky_cf_var_image).astype(np.float32)

    else:
        # Each fibre's sky-frame continuum-fit uncertainty, times the applied scale
        cf_fit_var = continuum_fit_variance(sky_cs_image, sky_cf_image, work)
        cont_factor = np.ones_like(sci_cf_image, dtype=np.float32)

        if cfg['enable'] and not is_standard:
            med_sci, med_sky, obj_fit_curve, sky_fit_curve, obj_fit_err, sky_fit_err, valid = fit_sky_bundle_continuum(
                sky_bundle_mask, sci_cs_image, sci_cf_image, sky_cs_image, sky_cf_image,
                sci_variance_image, sky_a_ivar, continuum_interline_col, xarr, cfg, work, log)

            if obj_fit_curve is not None and valid.any():
                fit_curves = ((sci_cs_image + sci_cf_image)[sky_bundle_mask], (sky_cs_image + sky_cf_image)[sky_bundle_mask],
                              med_sci, med_sky, obj_fit_curve, sky_fit_curve)

                # One temporal scale: the faint sky-bundle continuum can't constrain a wavelength dependence
                fit_ratio = obj_fit_curve / sky_fit_curve
                ratio = np.full(xarr.size, np.nanmedian(fit_ratio[valid]), dtype=np.float32)

                # Temporal scale times each fibre's skyline scale
                cont_factor[obj_bundle_mask] = ratio[None, :] * cont_scale[obj_bundle_mask, None]
                sky_cf_image_scaled[obj_bundle_mask] = sky_cf_image[obj_bundle_mask] * cont_factor[obj_bundle_mask]

                # fit uncertainty on the ratio
                if obj_fit_err is not None and sky_fit_err is not None:
                    fit_ratio_err = fit_ratio * np.sqrt((obj_fit_err / obj_fit_curve)**2 + (sky_fit_err / sky_fit_curve)**2)
                    ratio_err = np.full(xarr.size, np.nanmedian(fit_ratio_err[valid]), dtype=np.float32)
                    terms['continuum ratio'] = np.zeros_like(sci_cf_image, dtype=np.float32)
                    terms['continuum ratio'][obj_bundle_mask] = (sky_cf_image[obj_bundle_mask] * ratio_err[None, :] * cont_scale[obj_bundle_mask, None])**2

                # Skyline scale uncertainty
                terms['continuum scale'] = np.zeros_like(sci_cf_image, dtype=np.float32)
                terms['continuum scale'][obj_bundle_mask] = (sky_cf_image[obj_bundle_mask] * ratio[None, :]) ** 2 * cont_scale_var[obj_bundle_mask, None]

        terms['continuum fit'] = (cont_factor ** 2 * cf_fit_var).astype(np.float32)

    scale_sky_cont = scale_sky_cont or ratio is not None

    # Add message to log
    if ratio is not None:
        msg = '   - sky continuum: scaled by sky-bundle ratio ({0:.3f}) and skyline scale per fibre'.format(ratio[0])
    elif scale_sky_cont:
        msg = '   - sky continuum: sky-bundle model scaled by skyline scale per fibre'
    elif sky == 'sky_bundle':
        msg = '   - sky continuum: sky-bundle model. No scaling applied'
    elif is_standard:
        msg = '   - sky continuum: scaling skipped for bright calibration standard. No scaling applied'
    elif cfg['enable']:
        msg = '   - sky continuum: too few valid sky-bundle fibers. No scaling applied'
    else:
        msg = '   - sky continuum: scaling disabled (enable=0). No scaling applied'
    log.message(msg, with_header=False)

    # Subtracted sky continuum is non-negative
    sky_cf_image_scaled = np.clip(sky_cf_image_scaled, 0, None)

    variance = sum(terms.values()) if terms else np.zeros_like(sci_cf_image, dtype=np.float32)
    return {'subtracted': sci_cf_image - sky_cf_image_scaled, 'scaled': sky_cf_image_scaled, 'variance': variance,
            'applied': scale_sky_cont, 'ratio': ratio, 'cont_scale': cont_scale, 'fit_curves': fit_curves}

# ---------------------------------------------------------------------------- #
def sky_subtraction_plots(work, sky, lines, cont, sci_cs_image, sci_cf_image, sky_cs_image, sky_cf_image, sci_image_with_cont,
                          sci_variance_image, variance_image_sky_sub, gpcnt_image, fiber_ids_obj, sky_bundle_mask, sky_model=None):
# ---------------------------------------------------------------------------- #
    '''
    Diagnostic plots of the skyline and sky-continuum subtraction.
    '''
    obj_bundle_mask = ~sky_bundle_mask
    rows, cols = sci_cs_image.shape
    sci_image = lines['subtracted']
    sky_cf_image_scaled = cont['scaled']
    ratio, scale_sky_cont = cont['ratio'], cont['applied']
    sci_cf_obj_mean = sci_cf_image[obj_bundle_mask].mean(axis=0)

    # Skyline slit correction
    if sky_model is not None:
        skyline_slit_correction_plot(work, sci_cs_image, sky_model['cs_flat'], sky_model['model'], lines['scale_fiber'],
                                     sky_model['windows'], sky_bundle_mask)

    # Skyline correction terms and residuals
    skyline_scaling_plots(work, lines['scaling'], lines['line_mask'],
                          sci_cs_image, sky_cs_image, lines['sky_scaled'], obj_bundle_mask,
                          sci_variance_image + lines['noise_variance'])
    skyline_wavelength_scaling_plot(work, sci_cs_image, sky_cs_image, lines['sky_scaled'], lines['scale_wave'],
                                    lines['line_mask'], obj_bundle_mask, sci_image, lines['interline_image_mask'],
                                    sci_variance_image + lines['noise_variance'])
    # Per-fibre sky scale on the IFU
    per_fiber_scaling_plot(work, lines['scale_fiber'], obj_bundle_mask)

    # Sky-continuum correction
    if ratio is not None:
        raw_sci_sky_bundle, raw_sky_sky_bundle, med_sci, med_sky, obj_fit_curve, sky_fit_curve = cont['fit_curves']
        sky_continuum_scaling_plot(work, raw_sci_sky_bundle, raw_sky_sky_bundle, med_sci, med_sky,
                                    obj_fit_curve, sky_fit_curve, ratio, sky_cf_image[obj_bundle_mask].mean(axis=0),
                                    sky_cf_image_scaled[obj_bundle_mask].mean(axis=0), sci_cf_obj_mean)
    elif sky == 'sky_frame':
        sci_frame_fibers = (sci_cs_image + sci_cf_image)[obj_bundle_mask]
        sky_frame_fibers = (sky_cs_image + sky_cf_image)[obj_bundle_mask]
        valid = (sci_frame_fibers != 0) & (sky_frame_fibers != 0) & np.isfinite(sci_frame_fibers) & np.isfinite(sky_frame_fibers)
        has_cols = valid.any(axis=0)
        mean_sci = np.zeros(sci_cf_image.shape[1], dtype=np.float32)
        mean_sky = np.zeros(sci_cf_image.shape[1], dtype=np.float32)
        # Mean, to match the mean continua plotted with it
        mean_sci[has_cols] = np.nanmean(np.where(valid[:, has_cols], sci_frame_fibers[:, has_cols], np.nan), axis=0)
        mean_sky[has_cols] = np.nanmean(np.where(valid[:, has_cols], sky_frame_fibers[:, has_cols], np.nan), axis=0)
        sky_cf_obj_mean = sky_cf_image_scaled[obj_bundle_mask].mean(axis=0)
        sky_continuum_unscaled_plot(work, mean_sci, mean_sky, sci_cf_obj_mean, sky_cf_obj_mean)

    # 2D view of the sky-continuum steps: (title, [(image, rows, label, colour scale)])
    # Sky-frame mode: the sky-bundle continua only set the single scale factor, so they are not shown
    steps = []
    if sky != 'sky_frame':
        all_rows = np.ones(rows, dtype=bool)
        polyorder = 'polyorder: {0}'.format(work['sky_scaling']['slit_profile_order'])
        steps = [('sky-bundle: continuum', [(sci_cf_image, sky_bundle_mask, 'science frame', 'flux'),
                                            (sky_cf_image, all_rows, 'sky model: spec-channel fit ({0})'.format(polyorder), 'flux')])]
    if ratio is not None:
        cont_scale_image = ratio[None, :] * cont['cont_scale'][:, None]
        steps.append(('object-bundle: temporal & fiber illumination scaling', [(cont_scale_image, obj_bundle_mask, None, 'scale')]))
    elif sky == 'sky_bundle' and scale_sky_cont:
        steps.append(('object-bundle: fiber illumination scaling', [(cont['cont_scale'][:, None] * np.ones((1, cols)), obj_bundle_mask,
                                                                    'per-fiber skyline scale', 'scale')]))
    if sky == 'sky_frame':
        steps.append(('object-bundle: scaled sky continuum', [(sky_cf_image, obj_bundle_mask, 'unscaled', 'flux')]
                      + ([(sky_cf_image_scaled, obj_bundle_mask, 'scaled', 'flux')] if scale_sky_cont else [])))
    elif scale_sky_cont:
        steps.append(('object-bundle: scaled sky continuum', [(sky_cf_image, obj_bundle_mask, 'sky model', 'flux'),
                                                              (sky_cf_image_scaled, obj_bundle_mask, 'sky model x skyline scale', 'flux')]))
    steps.append(('object-bundle: continuum subtraction', [(sci_cf_image, obj_bundle_mask, 'before subtraction', 'flux'),
                                                           (sci_cf_image - sky_cf_image_scaled, obj_bundle_mask, 'after subtraction', 'resid')]))
    sky_continuum_2d_plot(work, steps)

    # 1D diagnostic plots: 10 brightest object-bundle fibers, through each sky-subtraction stage
    raw_flux = (sci_cs_image + sci_cf_image)[obj_bundle_mask]
    sky_continuum = sky_cf_image_scaled[obj_bundle_mask]
    science_continuum = sci_cf_image[obj_bundle_mask]
    skyline_flux = (sci_image + sci_cf_image)[obj_bundle_mask]
    final_flux = sci_image_with_cont[obj_bundle_mask]
    raw_variance = sci_variance_image[obj_bundle_mask]
    skyline_variance = raw_variance + lines['variance'][obj_bundle_mask]
    final_variance = variance_image_sky_sub[obj_bundle_mask]
    gpcnt = gpcnt_image[obj_bundle_mask]

    brightness = np.nanmedian(np.where(raw_flux > 0, raw_flux, np.nan), axis=1)
    order = np.argsort(np.where(np.isfinite(brightness), brightness, -np.inf))
    bright_idx = order[-10:][::-1]
    for rank, i in enumerate(bright_idx, start=1):
        sky_subtraction_1d_diagnostic_plot(
            work, fiber_ids_obj[i], 'brightest {0}'.format(rank), work['we'],
            raw_flux[i], raw_variance[i],
            sky_continuum[i], science_continuum[i],
            skyline_flux[i], skyline_variance[i],
            final_flux[i], final_variance[i],
            gpcnt[i], 'sky-continuum scaled' if scale_sky_cont else 'sky continuum')


# ---------------------------------------------------------------------------- #
def sky_continuum_scaling_plot(work, raw_sci_sky_bundle, raw_sky_sky_bundle, med_sci, med_sky,
                                obj_fit_curve, sky_fit_curve, ratio, sky_cf_obj_mean, sky_cf_obj_mean_scaled,
                                sci_cf_obj_mean):
# ---------------------------------------------------------------------------- #
    # Panels in the order the steps are applied
    fig = plt.figure(figsize=(8, 8.5))
    gs = fig.add_gridspec(3, 1, hspace=0.3)
    ax1 = fig.add_subplot(gs[0])
    ax2, ax4 = (fig.add_subplot(gs[i], sharex=ax1) for i in (1, 2))
    for ax in (ax1, ax2):
        plt.setp(ax.get_xticklabels(), visible=False)

    wave = work['we']

    # skyline + blended region mask excluded from the sky-bundle continuum fit
    skyline_mask = work['skyline_mask']
    change = np.diff(np.concatenate([[0], skyline_mask.astype(int), [0]]))
    starts = wave[np.where(change == 1)[0]]
    ends = wave[np.where(change == -1)[0] - 1]
    for i, (s, e) in enumerate(zip(starts, ends)):
        ax1.axvspan(s, e, color='grey', alpha=0.1, zorder=0, label='masked skyline regions' if i == 0 else None)
        ax2.axvspan(s, e, color='grey', alpha=0.1, zorder=0)

    ax1.step(wave, med_sci, where='mid', color='#b890df', lw=1.3, label='science')
    ax1.step(wave, med_sky, where='mid', color='#58c09f', lw=1.3, label='sky')
    ax1.set_ylabel('counts / s', fontsize=14, labelpad=15)
    ax1.set_ylim(-1, np.nanpercentile(max(med_sci.max(), med_sky.max()), 99.9))
    ax1.legend(fontsize=10, loc='upper left', ncol=3)
    ax1.set_title('sky-bundle median spectra', fontsize=15, pad=13)

    ax2.step(wave, med_sci, where='mid', color='#b890df', lw=0.6, alpha=0.4)
    ax2.step(wave, med_sky, where='mid', color='#58c09f', lw=0.6, alpha=0.4)
    ax2.plot(wave, obj_fit_curve, color='#b890df', lw=1.3)
    ax2.plot(wave, sky_fit_curve, color='#58c09f', lw=1.3)
    ax2.axhline(0, color='grey', ls='dashed', lw=0.8)
    ax2.set_ylabel('counts / s', fontsize=14, labelpad=15)
    ax2.set_ylim(min(obj_fit_curve.min(), sky_fit_curve.min())-0.01, max(obj_fit_curve.max(), sky_fit_curve.max())+0.3)
    ax2.set_title('sky-bundle continuum fits', fontsize=15, pad=13)
    ax2.text(0.02, 0.95, 'scale factor= {0:.2f}'.format(ratio[0]), transform=ax2.transAxes, ha='left', va='top',
             color='black', fontsize=14)

    subtracted_sci_cf = sci_cf_obj_mean - sky_cf_obj_mean_scaled
    ax4.axhline(0, color='grey', ls='dashed', lw=0.8)
    ax4.step(wave, sky_cf_obj_mean, where='mid', color='grey', lw=1.0, ls='dashed', label='unscaled sky')
    ax4.step(wave, sky_cf_obj_mean_scaled, where='mid', color='grey', lw=1.0, label='scaled sky')
    ax4.step(wave, sci_cf_obj_mean, where='mid', color='black', lw=2, ls='dashed', label='raw science')
    ax4.step(wave, subtracted_sci_cf, where='mid', color='black', lw=2, label='subtracted science')
    ax4.set_ylabel('counts / s', fontsize=14, labelpad=15)
    ymin, ymax = ax4.get_ylim()
    ax4.set_ylim(ymin, ymax + 0.4 * (ymax - ymin))
    ax4.legend(fontsize=10, loc='upper left', ncol=2)
    ax4.set_title('object-bundle sky-continuum subtraction (fiber mean)', fontsize=15, pad=13)
    ax4.set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)
    ax4.set_xlim(wave[0], wave[-1])

    plot_dir = get_plot_dir(work, 'sky_subtraction')
    png_file = '{0}_temporal_sky_continuum_scaling.png'.format(work['file'])
    filepath = os.path.join(plot_dir, png_file)
    plt.savefig(filepath, dpi=180, format='png', bbox_inches='tight')
    plt.close()

    return

# ---------------------------------------------------------------------------- #
def sky_continuum_2d_plot(work, steps):
# ---------------------------------------------------------------------------- #
    cmap = LinearSegmentedColormap.from_list('custom_pastel', ['#a1434d', '#ffffba'])
    cmap.set_bad('white')
    wave = work['we']
    valid = work['image_mask']
    units = {'flux': 'counts / s', 'resid': 'counts / s', 'scale': 'scale factor'}

    n_fibre = valid.shape[0]
    x_edges = np.concatenate([[1.5 * wave[0] - 0.5 * wave[1]], 0.5 * (wave[1:] + wave[:-1]), [1.5 * wave[-1] - 0.5 * wave[-2]]])
    y_edges = np.arange(n_fibre + 1) - 0.5   # one row per fibre #

    # Colour limits shared by all images of the same scale
    values = {}
    for _, panels in steps:
        for image, rows, _, scale in panels:
            shown = np.where(valid & rows[:, None], image, np.nan)
            values.setdefault(scale, []).append(shown[np.isfinite(shown)])
    limits = {}
    for scale, v in values.items():
        v = np.concatenate(v)
        if v.size == 0:
            limits[scale] = (0., 1.)
        elif scale == 'resid':
            a = np.percentile(np.abs(v), 99)
            limits[scale] = (-a, a)
        else:
            limits[scale] = tuple(np.percentile(v, [1, 99]))

    fig = plt.figure(figsize=(10, 2.6 * len(steps)))
    gs = fig.add_gridspec(len(steps), 1, hspace=0.45)
    axes = []
    for k, (title, panels) in enumerate(steps):
        sub = gs[k].subgridspec(len(panels), 1, hspace=0.06)
        for j, (image, rows, label, scale) in enumerate(panels):
            ax = fig.add_subplot(sub[j], sharex=axes[0] if axes else None)
            shown = np.where(valid & rows[:, None], image, np.nan)
            mesh = ax.pcolormesh(x_edges, y_edges, shown, cmap=cmap,
                                 vmin=limits[scale][0], vmax=limits[scale][1], rasterized=True)
            if label:
                ax.text(0.01, 0.9, label, transform=ax.transAxes, fontsize=10, va='top',
                        bbox=dict(facecolor='white', alpha=0.8, lw=0))
            cax = make_axes_locatable(ax).append_axes('right', size='2.5%', pad=0.1)
            cb = plt.colorbar(mesh, cax=cax)
            cb.set_label(units[scale], fontsize=9)
            cb.ax.tick_params(labelsize=8)
            if j == 0:
                ax.set_title(title, fontsize=15, pad=10)
            axes.append(ax)
    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    axes[-1].set_xlim(wave[0], wave[-1])
    axes[-1].set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)
    fig.supylabel('fiber #', fontsize=15)

    stub = os.path.join(get_plot_dir(work, 'sky_subtraction'), work['file'])
    fig.savefig(stub + '_sky_continuum_subtraction.png', dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------------------- #
def per_fiber_scaling_plot(work, scale_fiber, obj_bundle_mask):
# ---------------------------------------------------------------------------- #
    '''
    Object-bundle IFU layout, each fibre coloured by its per-fibre sky scale (skylines and sky continuum).
    '''
    cmap = LinearSegmentedColormap.from_list('custom_pastel', ['#a1434d', '#ffffba'])
    fiber_diam = 1.33   # on-sky fibre diameter [arcsec]

    # On-sky fibre positions (IFU id, x, y); rows without a V-groove block have no fibre
    layout = np.genfromtxt(os.path.join(work['config_dir'], 'nirwals', 'obj_bundle_layout.csv'), delimiter=',', skip_header=1, usecols=(1, 2, 6, 7))
    layout = layout[np.isfinite(layout[:, 0])]
    position = {int(ifu): (x, y) for _, ifu, x, y in layout}

    # Object-bundle fibres with a position and a usable scale
    ifu_ids = work['ifu_id'][obj_bundle_mask]
    scale = scale_fiber[obj_bundle_mask]
    use = np.array([int(i) in position for i in ifu_ids]) & np.isfinite(scale) & (scale >= 1e-2)
    xy = np.array([position[int(i)] for i in ifu_ids[use]])
    vmin, vmax = np.percentile(scale[use], [1, 99])

    fig, ax = plt.subplots(figsize=(6, 8))
    ec = EllipseCollection(widths=fiber_diam, heights=fiber_diam, angles=0, units='xy', offsets=xy,
                           offset_transform=ax.transData, cmap=cmap, edgecolors='black', linewidths=0.5)
    ec.set_array(scale[use])
    ec.set_clim(vmin, vmax)
    ax.add_collection(ec)
    cax = make_axes_locatable(ax).append_axes('right', size='5%', pad=0.1)
    cb = plt.colorbar(ec, cax=cax)
    cb.set_label('scale factor', fontsize=14, labelpad=15)
    cb.ax.tick_params(labelsize=12)
    ax.set_aspect('equal')
    ax.set_xlim(-11, 11)
    ax.set_ylim(-16, 16)
    ax.tick_params(axis='both', labelsize=12)
    ax.set_xlabel('X [arcsec]', fontsize=15, labelpad=15)
    ax.set_ylabel('Y [arcsec]', fontsize=15, labelpad=15)
    ax.set_title('per-fiber sky scaling', fontsize=15, pad=13)

    stub = os.path.join(get_plot_dir(work, 'sky_subtraction'), work['file'])
    fig.savefig(stub + '_per_fiber_sky_scaling.png', dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------------------- #
def sky_continuum_unscaled_plot(work, mean_sci, mean_sky, sci_cf_mean, sky_cf_mean):
# ---------------------------------------------------------------------------- #
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={'hspace': 0.3})

    wave = work['we']
    ax1.step(wave, mean_sci, where='mid', color='darkorange', lw=0.6, alpha=0.4)
    ax1.step(wave, mean_sky, where='mid', color='tab:blue', lw=0.6, alpha=0.4)
    ax1.step(wave, sci_cf_mean, where='mid', color='darkorange', lw=1.3, label='science')
    ax1.step(wave, sky_cf_mean, where='mid', color='tab:blue', lw=1.3, label='sky')
    ax1.axhline(0, color='grey', ls='dashed', lw=0.8)
    ax1.set_ylabel('counts / s', fontsize=14, labelpad=15)
    ax1.set_ylim(min(sci_cf_mean.min(), sky_cf_mean.min())-0.2, max(sci_cf_mean.max(), sky_cf_mean.max())+0.2)
    ax1.legend(fontsize=10, loc='upper right')
    ax1.set_title('object-bundle continuum fits', fontsize=15, pad=13)

    subtracted = sci_cf_mean - sky_cf_mean
    ax2.axhline(0.0, color='grey', lw=0.8, ls='--')
    ax2.step(wave, subtracted, where='mid', color='black', lw=2)
    ax2.set_ylabel('counts / s', fontsize=14, labelpad=15)
    ymin, ymax = ax2.get_ylim()
    ax2.set_ylim(ymin, ymax + 0.4 * (ymax - ymin))
    ax2.set_title('sky-continuum subtracted science continuum fit', fontsize=15, pad=13)
    ax2.set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)
    ax2.set_xlim(wave[0], wave[-1])

    plot_dir = get_plot_dir(work, 'sky_subtraction')
    png_file = '{0}_temporal_sky_continuum_scaling.png'.format(work['file'])
    filepath = os.path.join(plot_dir, png_file)
    plt.savefig(filepath, dpi=180, format='png', bbox_inches='tight')
    plt.close()

    return

# ---------------------------------------------------------------------------- #
def skyline_fibre_offsets_plot(work, traces, offsets, w_refs, sky_offsets):
# ---------------------------------------------------------------------------- #
    '''
    Top, middle: applied skyline offsets per fibre, relative to all fibres: offset at the band centre and its change
    across the measured lines (slope).
    Bottom: sanity check of the arc wavelength solution, catalog - measured centroid for each skyline.
    '''
    fibre_ids = list(offsets.keys())
    fibre_num = np.arange(len(fibre_ids))
    is_sky = np.array([traces[fid]['type'] == 'sky' for fid in fibre_ids])
    blocks = np.array([traces[fid]['block'] for fid in fibre_ids])
    fibre_offset, fibre_slope = np.array([sky_offsets[fid] for fid in fibre_ids]).T
    line_offsets = np.array([offsets[fid] for fid in fibre_ids])
    sky_color, obj_color = '#6399bb', '#ffa55a'

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 13), gridspec_kw={'hspace': 0.8})

    # Per fibre: offset at the band centre, and its change across the measured lines
    for ax, values, ylabel, title in ((ax1, fibre_offset, r'offset [$\AA$]', 'skyline fiber offsets at band centre, relative to all fibers'),
                                      (ax2, fibre_slope * np.ptp(w_refs), r'change [$\AA$]',
                                       r'change in skyline fiber offset across {0:.0f}-{1:.0f} $\AA$'.format(w_refs.min(), w_refs.max()))):
        for edge in np.flatnonzero(np.diff(blocks) != 0) + 0.5:
            ax.axvline(edge, color='grey', ls='dotted', lw=0.6, alpha=0.5)
        ax.axhline(0, color='grey', ls='dashed', lw=1)
        ax.scatter(fibre_num[~is_sky], values[~is_sky], s=14, color=obj_color, label='object-bundle')
        ax.scatter(fibre_num[is_sky], values[is_sky], s=14, color=sky_color, label='sky-bundle')
        ax.set_xlabel('fiber #', fontsize=15, labelpad=15)
        ax.set_ylabel(ylabel, fontsize=15, labelpad=15)
        ax.set_title(title, fontsize=18, pad=15)
    ax1.legend(fontsize=11, loc='upper right')

    # Per line, across fibres
    measured = np.isfinite(line_offsets).any(axis=0)
    lo, med, hi = np.nanpercentile(line_offsets[:, measured], [16, 50, 84], axis=0)
    ax3.axhline(0, color='grey', ls='dashed', lw=1)
    ax3.errorbar(w_refs[measured], med, yerr=[med - lo, hi - med], fmt='o', ms=4, color='black', capsize=3, lw=0.8)
    ax3.set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)
    ax3.set_ylabel(r'offset [$\AA$]', fontsize=15, labelpad=15)
    ax3.set_title('arc wavelength solution check: catalog - measured skylines\n(median and 16-84% across fibers)', fontsize=18, pad=15)

    stub = os.path.join(get_plot_dir(work, 'wavelength_calibration'), work['file'])
    fig.savefig(stub + '_skyline_fibre_offsets.png', dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------------------- #
def skyline_slit_correction_plot(work, sci_cs_image, cs_flat, sky_model, scale_fiber, windows, sky_bundle_mask):
# ---------------------------------------------------------------------------- #
    slit = work['slit_pos']
    obj = ~sky_bundle_mask
    sky_color, obj_color = '#6399bb', '#ffa55a'

    # Strong-skyline flux per fibre, over channels valid in every fibre
    chans = np.concatenate(windows)
    chans = chans[np.all(np.isfinite(sci_cs_image[:, chans]) & np.isfinite(sky_model[:, chans]), axis=0)]
    raw_flux = sci_cs_image[:, chans].sum(axis=1)
    sky_flat_flux = np.nansum(cs_flat[:, chans], axis=1)
    obj_scaled_flux = raw_flux / scale_fiber
    model_flux = sky_model[:, chans].sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for x in slit[sky_bundle_mask]:
        ax.axvline(x, color='grey', ls='--', lw=0.6, alpha=0.3)
    order = np.argsort(slit)
    ax.scatter(slit[sky_bundle_mask], raw_flux[sky_bundle_mask], s=14, color=sky_color, alpha=0.3, label='sky-bundle')
    ax.scatter(slit[obj], raw_flux[obj], s=14, color=obj_color, alpha=0.3, label='object-bundle')
    ax.scatter(slit[sky_bundle_mask], sky_flat_flux[sky_bundle_mask], s=14, color=sky_color, label='sky-bundle / (sky-bundle / median)')
    ax.scatter(slit[obj], obj_scaled_flux[obj], s=14, color=obj_color, label='object-bundle / (object-bundle / sky model)')
    ax.plot(slit[order], model_flux[order], color='#2c5d7c', lw=1.5, label='sky model')
    ax.set_xlabel('slit position [pixel]', fontsize=15, labelpad=15)
    ax.set_ylabel('strong-skyline flux [counts / s]', fontsize=15, labelpad=15)
    ax.set_title('skyline slit correction', fontsize=15, pad=15)
    ax.legend(fontsize=11, ncol=3)

    stub = os.path.join(get_plot_dir(work, 'sky_subtraction'), work['file'])
    fig.savefig(stub + '_skyline_slit_correction.png', dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------------------- #
def skyline_scaling_plots(work, scaling_image_masked, line_mask, sci_cs_image, sky_cs_image, sky_cs_scaled, obj_bundle_mask,
                          resid_variance):
# ---------------------------------------------------------------------------- #
    from matplotlib.colors import LinearSegmentedColormap
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    # Image dimensions and pixel-index axes
    n_fibre, n_chan = scaling_image_masked.shape

    # Output directory / filename stub (same pattern as the other plots)
    stub = os.path.join(get_plot_dir(work, 'sky_subtraction'), work['file'])
 
    pastel_hex = ['#a1434d', '#ffffba']
    custom_pastel = LinearSegmentedColormap.from_list('custom_pastel', pastel_hex)

    cmap_nan = custom_pastel.copy()
    cmap_nan.set_bad('white')
 
    # stacked panels keep an identical width
    def right_axes(ax, mappable=None, label=None, side=False):
        divider = make_axes_locatable(ax)
        if side:
            side_ax = divider.append_axes('right', size='14%', pad=0.0, sharey=ax)
            divider.append_axes('right', size='2.5%', pad=0.1).axis('off')
            return side_ax
        cax = divider.append_axes('right', size='2.5%', pad=0.1)
        divider.append_axes('right', size='14%', pad=0.0).axis('off')
        if mappable is None:
            cax.axis('off')
        else:
            cb = plt.colorbar(mappable, cax=cax)
            if label:
                cb.set_label(label, fontsize=10)
        return None
 
    # ------------------------------------------------------------------ #
    # combined applied scale + before / after sky subtraction
    # ------------------------------------------------------------------ #
    # Shared flux limits (from the 'before' image) so before/after are comparable
    f0, f1 = np.nanpercentile(sky_cs_image, [2, 99])
 
    # applied combined scale, interline set to NaN so it renders white
    scaling_disp = scaling_image_masked.copy()
    scaling_disp[~line_mask] = np.nan
    v0, v1 = np.nanpercentile(scaling_disp, [2, 98])
 
    # sky-subtraction results, before vs after applying the scale
    sci_image_unscaled_sub = sci_cs_image - sky_cs_image
    sci_image_scaled_sub = sci_cs_image - sky_cs_scaled
    both = np.concatenate([sci_image_unscaled_sub.ravel(), sci_image_scaled_sub.ravel()])
    r0, r1 = np.nanpercentile(both, [1, 90])
 
    fig, axs = plt.subplots(4, 1, figsize=(12, 10.5), sharex=True)

    im0 = axs[0].imshow(sky_cs_image, origin='lower', aspect='auto', extent=[0, n_chan, 0, n_fibre], vmin=f0, vmax=f1, cmap=custom_pastel)
    axs[0].set_title('(A)  continuum-subtracted sky', fontsize=16, pad=5)
    right_axes(axs[0], im0, label='counts / s')

    im1 = axs[1].imshow(scaling_disp, origin='lower', aspect='auto', extent=[0, n_chan, 0, n_fibre], vmin=v0, vmax=v1, cmap=cmap_nan)
    axs[1].set_title('(B)  scale factor', fontsize=16, pad=5)
    right_axes(axs[1], im1, label='scale factor')

    im2 = axs[2].imshow(sci_image_unscaled_sub, origin='lower', aspect='auto', extent=[0, n_chan, 0, n_fibre], vmin=r0, vmax=r1, cmap=custom_pastel)
    axs[2].set_title(r'(C)  science $-$ unscaled sky', fontsize=16, pad=5)
    right_axes(axs[2], im2, label='counts / s')

    im3 = axs[3].imshow(sci_image_scaled_sub, origin='lower', aspect='auto', extent=[0, n_chan, 0, n_fibre], vmin=r0, vmax=r1, cmap=custom_pastel)
    axs[3].set_title(r'(D)  science $-$ scaled sky', fontsize=16, pad=5)
    axs[3].set_xlabel('spectral channel', fontsize=14, labelpad=12)
    # Side panel: skyline residual in noise units (chi) of each object-bundle fibre, 16-50-84th percentiles over its
    # skyline pixels
    side = right_axes(axs[3], side=True)
    rows = np.flatnonzero(obj_bundle_mask)
    with np.errstate(invalid='ignore', divide='ignore'):
        chi = np.where(np.isfinite(resid_variance) & (resid_variance > 0), sci_image_scaled_sub / np.sqrt(resid_variance), np.nan)
    p16, p50, p84 = np.array([np.nanpercentile(chi[i, line_mask[i]], [16, 50, 84]) for i in rows]).T
    side.fill_betweenx(rows + 0.5, p16, p84, color='grey', alpha=0.2, lw=0)
    side.plot(p50, rows + 0.5, color='black', lw=0.8)
    side.axvline(0, color='grey', ls='dashed', lw=0.8)
    for x in (-1, 1):
        side.axvline(x, color='grey', ls='dotted', lw=0.8)
    # same chi range as the per-wavelength skyline scaling figure
    side.set_xlim(-CHI_LIM, CHI_LIM)
    side.set_xticks([-1, 0, 1])
    side.tick_params(axis='x', labelsize=10)
    side.tick_params(axis='y', left=False, labelleft=False)
    side.set_xlabel(r'$\chi$', fontsize=14, labelpad=12)

    fig.supylabel('fiber #', fontsize=14, x=0.05, y=0.5)
 
    fig.savefig(stub + '_skyline_subtraction.png', dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)

    return

# ---------------------------------------------------------------------------- #
def skyline_wavelength_scaling_plot(work, sci_cs_image, sky_cs_image, sky_cs_scaled, scale_wave, line_mask, obj_bundle_mask,
                                    sci_cs_image_skysub, skyline_mask, resid_variance):
# ---------------------------------------------------------------------------- #
    '''
    Fibre-median skylines before and after the skyline scale, over the fibre-median science spectrum (zoomed on
    strong skylines); the per-wavelength scale factor; and the skyline residual in noise units (chi) across fibres.
    resid_variance: expected noise variance of the skyline-subtracted spectra (no empirical residual term).
    '''
    wave = work['we']
    valid = work['image_mask'][obj_bundle_mask]
    med = lambda image: np.nanmedian(np.where(valid, image[obj_bundle_mask], np.nan), axis=0)
    med_sci, med_sky, med_scaled = med(sci_cs_image), med(sky_cs_image), med(sky_cs_scaled)
    on_line = np.asarray(line_mask).any(axis=0)

    # Skyline residual in noise units (chi) per fibre at skyline pixels; 16-50-84th percentiles across fibres
    var = resid_variance[obj_bundle_mask]
    on_skyline = valid & (skyline_mask[obj_bundle_mask] > 0) & np.isfinite(var) & (var > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        chi = np.where(on_skyline, sci_cs_image_skysub[obj_bundle_mask] / np.sqrt(var), np.nan)
    chi16, chi50, chi84 = np.nanpercentile(chi, [16, 50, 84], axis=0)

    # Zoom windows: strongest skyline in each quarter of the band
    n_zoom, half_width = 4, 12.
    data = np.flatnonzero(np.isfinite(med_sky) & (med_sky != 0))
    centres = [wave[seg[np.nanargmax(med_sky[seg])]] for seg in np.array_split(data, n_zoom)]

    fig = plt.figure(figsize=(12, 8))
    outer = fig.add_gridspec(2, 1, height_ratios=[2, 2], hspace=0.2, top=0.86)
    zoom = outer[0].subgridspec(1, n_zoom, wspace=0.25)
    lower = outer[1].subgridspec(2, 1, hspace=0)
    ax2 = fig.add_subplot(lower[0])
    ax3 = fig.add_subplot(lower[1], sharex=ax2)
    fig.suptitle('per-wavelength skyline scaling', fontsize=18, y=0.96)

    for k, centre in enumerate(centres):
        ax = fig.add_subplot(zoom[k])
        win = np.abs(wave - centre) <= half_width
        ax.axvspan(centre - half_width, centre + half_width, color='#fcfab7', alpha=0.4, lw=0, zorder=0)
        ax.step(wave[win], med_sci[win], where='mid', color='#b890df', lw=3.0, alpha=0.85, zorder=1, label='science')
        ax.step(wave[win], med_sky[win], where='mid', color='#58c09f', lw=1.0, ls='dashed', zorder=2, label='sky (unscaled)')
        ax.step(wave[win], med_scaled[win], where='mid', color='#58c09f', lw=1.0, zorder=2, label='sky (scaled)')
        ax.set_xlim(centre - half_width, centre + half_width)#faf5b4
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis='x', labelsize=9)
        if k == 0:
            ax.set_ylabel('counts / s', fontsize=14, labelpad=15)
            # Legend in one row under the title, clear of the data
            fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.925), ncol=3,
                       fontsize=11, frameon=False)
        for a in (ax2, ax3):
            a.axvspan(centre - half_width, centre + half_width, color='#fcfab7', alpha=0.4, lw=0, zorder=0)

    ax2.scatter(wave[on_line], scale_wave[on_line], s=5, color='black')
    ax2.axhline(1.0, color='grey', ls='dashed', lw=0.8)
    ax2.set_ylabel('scale factor', fontsize=12, labelpad=15)
    plt.setp(ax2.get_xticklabels(), visible=False)

    ax3.fill_between(wave, chi16, chi84, step='mid', color='grey', alpha=0.2, lw=0)
    ax3.step(wave, chi50, where='mid', color='black', lw=0.8)
    ax3.axhline(0, color='grey', ls='dashed', lw=0.8)
    for y in (-1, 1):
        ax3.axhline(y, color='grey', ls='dotted', lw=0.8)
    # same chi range as the skyline subtraction side panel
    ax3.set_ylim(-CHI_LIM, CHI_LIM)
    ax3.set_yticks([-1, 0, 1])
    ax3.set_ylabel(r'$\chi$', fontsize=14, labelpad=15)
    ax3.set_xlabel(r'Wavelength [$\AA$]', fontsize=14, labelpad=10)
    ax3.set_xlim(wave[0], wave[-1])

    stub = os.path.join(get_plot_dir(work, 'sky_subtraction'), work['file'])
    fig.savefig(stub + '_per_wav_skyline_scaling.png', dpi=180, format='png', bbox_inches='tight')
    plt.close(fig)



# ---------------------------------------------------------------------------- #
def sky_subtraction_1d_diagnostic_plot(work, fiber_id, rank_label, wave, raw_flux, raw_var,
                                        sky_continuum_fit, science_continuum_fit,
                                        skyline_flux, skyline_var, final_flux, final_var, gpm_per_col, sky_continuum_label):
# ---------------------------------------------------------------------------- #
    '''
    Sky subtraction products for 10 brightest 1D-fiber spectra.
    '''
    masked = ~(gpm_per_col > 0)
    raw_flux, skyline_flux, final_flux = (np.where(masked, np.nan, f) for f in (raw_flux, skyline_flux, final_flux))

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 11), sharex=True,
                                              gridspec_kw={'height_ratios': [3, 3, 3, 1], 'hspace': 0.3})

    pad_frac = 0.02

    sigma1 = np.sqrt(np.where(np.isfinite(raw_var) & (raw_var > 0), raw_var, np.nan))
    ax1.fill_between(wave, raw_flux - sigma1, raw_flux + sigma1, step='mid', color='grey', alpha=0.3, linewidth=0.6, zorder=0)
    ax1.step(wave, raw_flux, where='mid', color='black', lw=0.8, zorder=1)
    finite1 = raw_flux[np.isfinite(raw_flux)]
    ymin1, ymax1 = np.nanpercentile(finite1, [0.5, 99.5]) if finite1.size else (0.0, 1.0)
    pad1 = pad_frac * (ymax1 - ymin1)
    ylim1 = (ymin1 - pad1, ymax1 + pad1)
    ax1.set_ylim(*ylim1)
    step1 = 5
    for y in np.arange(np.floor(ylim1[0] / step1) * step1, ylim1[1] + step1, step1):
        ax1.axhline(y, color='grey', ls='dashed', lw=0.5, alpha=0.4, zorder=0)
    ax1.set_ylabel('counts / s', fontsize=15, labelpad=15)
    ax1.set_title('Extracted', fontsize=18, pad=15)
    plt.setp(ax1.get_xticklabels(), visible=False)

    sigma2 = np.sqrt(np.where(np.isfinite(skyline_var) & (skyline_var > 0), skyline_var, np.nan))
    sigma3 = np.sqrt(np.where(np.isfinite(final_var) & (final_var > 0), final_var, np.nan))
    finite2 = skyline_flux[np.isfinite(skyline_flux)]
    ymin2, ymax2 = np.nanpercentile(finite2, [0.5, 99.5]) if finite2.size else (0.0, 1.0)
    pad2 = 0.1 * (ymax2 - ymin2)
    shared_ylim = (ymin2 - pad2, ymax2 + pad2)
    step23 = 1
    hlines23 = np.arange(np.floor(shared_ylim[0] / step23) * step23, shared_ylim[1] + step23, step23)

    for ax, flux, sigma, title in ((ax2, skyline_flux, sigma2, 'Skyline subtracted'),
                                    (ax3, final_flux, sigma3, 'Skyline & sky-continuum subtracted')):
        ax.fill_between(wave, flux - sigma, flux + sigma, step='mid', color='grey', alpha=0.3, linewidth=0.6, zorder=0)
        ax.step(wave, flux, where='mid', color='black', lw=0.8, zorder=1)
        ax.set_ylim(*shared_ylim)
        for y in hlines23:
            ax.axhline(y, color='grey', ls='dashed', lw=0.5, alpha=0.4, zorder=0)
        if ax is ax2:
            ax.plot(wave, sky_continuum_fit, color='#7EC8BC', ls='dashed', alpha=0.95, lw=1.5,
                    zorder=1, label=sky_continuum_label)
            ax.plot(wave, science_continuum_fit, color='#F25F5C', ls='dashed', alpha=0.95, lw=1.5,
                    zorder=1, label='science continuum fit')
            ax.legend(fontsize=10, loc='upper right')
        ax.set_ylabel('counts / s', fontsize=15, labelpad=15)
        ax.set_title(title, fontsize=18, pad=15)
        plt.setp(ax.get_xticklabels(), visible=False)

    ax4.fill_between(wave, 0, gpm_per_col, step='mid', color='grey', alpha=0.5)
    ax4.set_ylim(0, gpm_per_col.max() + 1)
    ax4.set_ylabel('# good pixels', fontsize=12, labelpad=15)
    ax4.set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)
    ax4.set_xlim(wave[0], wave[-1])

    pos3, pos4 = ax3.get_position(), ax4.get_position()
    ax4.set_position([pos4.x0, pos3.y0 - pos4.height, pos4.width, pos4.height])

    fig.suptitle('Fiber #{0} ({1})'.format(fiber_id, rank_label), fontsize=18, y=0.965)

    plot_dir = get_plot_dir(work, 'sky_subtraction')
    png_file = '{0}_sky_subtraction_{1}_fibre{2}.png'.format(work['file'], rank_label.replace(' ', '_'), fiber_id)
    filepath = os.path.join(plot_dir, png_file)
    plt.savefig(filepath, dpi=500, format='png', bbox_inches='tight')
    plt.close()

    return


# ---------------------------------------------------------------------------- #
def build_skyline_mask(work, log):
# ---------------------------------------------------------------------------- #
    '''
    Catalog-based skyline mask.

    Narrow lines (SkyLines.txt) are masked within +/- 1 FWHM of each catalog wavelength.
    Blended ranges (SkyLine_blended.txt) are masked across their full span.
    '''
    if work.get('specres_fit') is None:
        log.message('   - skyline mask: no specres_fit available, cannot build FWHM-based mask!', with_header=False)
        return None

    we = work['we']
    mask = np.zeros(we.shape, dtype=bool)

    # narrow catalog lines
    fwhm_margin = 1
    sky_waves = load_sky_lines(work, log)
    fwhm_at_lines = sky_waves / evaluate_resolution(work['specres_fit'], sky_waves)
    for lam0, hw in zip(sky_waves, fwhm_margin * fwhm_at_lines):
        mask |= (np.abs(we - lam0) <= hw)

    # blended ranges
    wmin, wmax = load_blended_sky_lines(work, log)
    for lo, hi in zip(wmin, wmax):
        mask |= (we >= lo) & (we <= hi)

    return mask


# ---------------------------------------------------------------------------- #
def set_curve_mask_for_row(mask, i, farr, work):
# ---------------------------------------------------------------------------- #

    # Set row zero flux pixel array
    zeros = work['p'][farr == 0.].astype(dtype=int)
    # Initialise row sequences list
    sequences = []

    # Loop through zero flux pixels...
    for k, j in enumerate(zeros):

        # Add to applicable sequence in sequences list
        if not k or j - 1 != sequences[-1][-1]:
            sequences.append([j])

        else:
            sequences[-1].append(j)

    # Loop for sequences...
    for sequence in sequences:

        # Check if sequence for start or end of row
        if sequence[0] == 0 or sequence[-1] == work['cols'] - 1:
            # Set mask for sequence
            mask[i, sequence] = False

    return mask

# ---------------------------------------------------------------------------- #
def stack_fibre_image(traces, fibres, fibre_type='all', dtype=np.float32):
# ---------------------------------------------------------------------------- #

    # Initialise fibres image
    fibre_image = None

    # Loop for extracted fibres...
    for fibre_id, f in fibres.items():

        # Check fibre type
        if traces[fibre_id]['type'] != fibre_type and fibre_type !='all':
            # Ignore! Move on..
            continue

        # Check if fibre image is None
        if fibre_image is None:
            # Set fibre image as 1st 1D flux array
            fibre_image = f

        else:
            # Add current 1D flux array to fibre image
            fibre_image = np.vstack((fibre_image, f))

    # Check fibre image
    if fibre_image is not None:
        # Set image array as specified type
        fibre_image = np.array(fibre_image, dtype=dtype)

    return fibre_image

# ---------------------------------------------------------------------------- #
def write_new_fits(hdu, new_image, gp_image, prefix, tag, work, log, skycorr=None, variance_image=None, fiber_ids=None):
# ---------------------------------------------------------------------------- #

    # Check new image
    if new_image is None: return hdu

    orig = hdu[PRIMARY].header

    hdu_new = []

    # --- 0 PRIMARY: empty ---
    hdu_primary = fits.PrimaryHDU()
    hdu_primary.header['NEXTEND'] = (0, 'Number of data extensions')  # updated at write
    hdu_new.append(hdu_primary)

    # --- 1 FLUX ---
    hdu_flux = fits.ImageHDU(data=new_image, name='FLUX')
    set_header_items(hdu_flux.header, work)
    hdu_flux.header['EXTNAME'] = ('FLUX', 'extracted fiber spectra')
    hdu_flux.header['EXTVER'] = (1, 'Extension number')
    hdu_new.append(hdu_flux)

    # --- 2 IVAR / 3 MASK / 4 GPCNT (on the FLUX wavelengths) ---
    if gp_image is not None:
        gp = np.asarray(gp_image, dtype=np.float32)

        if variance_image is not None:
            # extraction variance (read noise + shot noise + dark current)
            var = np.asarray(variance_image)
            ivar = np.zeros(var.shape, dtype=np.float32)
            good = np.isfinite(var) & (var > 0)
            ivar[good] = 1.0 / var[good]
            hdu_ivar = fits.ImageHDU(data=ivar, name='IVAR')
            hdu_ivar.header['EXTNAME'] = ('IVAR', 'inverse variance of FLUX (read noise + shot noise + dark current)')
            hdu_new.append(hdu_ivar)

        # Unusable pixels: no valid extraction
        hdu_mask = fits.ImageHDU(data=(gp == 0).astype(np.int16), name='MASK')
        hdu_mask.header['EXTNAME'] = ('MASK', 'unusable-pixel mask (1 = no valid extraction)')
        hdu_new.append(hdu_mask)

        # Good detector pixels in each fibre aperture
        hdu_gpcnt = fits.ImageHDU(data=gp, name=GPCNT)
        hdu_gpcnt.header['EXTNAME'] = (GPCNT, 'good detector pixels in each fiber aperture (0 = unusable)')
        hdu_new.append(hdu_gpcnt)

    # --- 5 FIBERMAP (row identity: IFU_ID/TYPE/BLOCK, same row order as FLUX; skyline wavelength offset for sky and science) ---
    if fiber_ids is not None:
        ifu_id = np.asarray(fiber_ids['ifu_id'], dtype=np.int32)
        ftype = np.array(fiber_ids['type'])
        block = np.asarray(fiber_ids['block'], dtype=np.int32)
        cols = [
            fits.Column(name='IFU_ID', format='J', array=ifu_id),
            fits.Column(name='TYPE', format='3A', array=ftype),
            fits.Column(name='BLOCK', format='J', array=block),
        ]
        if 'sky_offset' in fiber_ids:
            # Skyline offset at the band centre and its slope with wavelength
            cols.append(fits.Column(name='SKY_OFFSET', format='D', unit='Angstrom', array=np.asarray(fiber_ids['sky_offset'], dtype=float)))
            cols.append(fits.Column(name='SKY_SLOPE', format='D', unit='Angstrom/Angstrom', array=np.asarray(fiber_ids['sky_slope'], dtype=float)))
        cols = fits.ColDefs(cols)
        hdu_fibermap = fits.BinTableHDU.from_columns(cols, name='FIBERMAP')
        hdu_fibermap.header['EXTNAME'] = ('FIBERMAP', 'row identity: IFU_ID/TYPE/BLOCK, same order as FLUX')
        hdu_new.append(hdu_fibermap)

    # --- 6 WAVE ---
    hdu_wave = fits.ImageHDU(data=np.asarray(work['we'], dtype=np.float32), name='WAVE')
    hdu_wave.header['EXTNAME'] = ('WAVE', 'wavelength vector')
    hdu_wave.header['BUNIT'] = ('Angstrom', 'Wavelength unit')
    hdu_new.append(hdu_wave)

    # --- 7 SPECRES (median R across fibers) ---
    res = work.get('specres_fit')
    if res is not None:
        R = evaluate_resolution(res, work['we'])            # median R across fibres
        hdu_res = fits.ImageHDU(data=R.astype(np.float32), name=SPECRES)
        hdu_res.header['EXTNAME'] = (SPECRES, 'median spectral resolution R = lambda/FWHM')
        hdu_res.header['BUNIT'] = ('', 'Dimensionless R = lambda / FWHM')
        for k in ('CRPIX1', 'CRVAL1', 'CDELT1', 'CTYPE1', 'CUNIT1'):
            if k in hdu_flux.header:
                hdu_res.header[k] = hdu_flux.header[k]
        write_resolution_header(hdu_res.header, res)
        hdu_new.append(hdu_res)

    # --- 8 OBSINFO (observation metadata) ---
    hdu_obs = fits.ImageHDU(name='OBSINFO')
    hdu_obs.header.extend(orig, strip=True, update=True)   # copy obs keywords, drop structural cards
    hdu_obs.header['EXTNAME'] = ('OBSINFO', 'observation metadata')
    hdu_new.append(hdu_obs)

    # --- 9 SKYCORR (sky model subtracted) ---
    if skycorr is not None:
        hdu_sky = fits.ImageHDU(data=np.asarray(skycorr, dtype=np.float32), name='SKYCORR')
        hdu_sky.header['EXTNAME'] = ('SKYCORR', 'sky (line + continuum) model subtracted')
        hdu_new.append(hdu_sky)

    hdu_new[0].header['NEXTEND'] = (len(hdu_new) - 1, 'Number of data extensions')

    # Create new fits
    hdu = fits.HDUList(hdus=hdu_new)
    # Check tag
    if tag:
        # Set new fits file name with tag
        new_name = '{0}{1}.{2}.fits'.format(prefix, work['file'], tag)

    else:
        # Set new fits file name without tag
        new_name = '{0}{1}.fits'.format(prefix, work['file'])
        # Set tag for exposure dictionary
        tag = 'a'

    # Add output directory to new fits file name
    new_file = os.path.join(work['output']['dir'], new_name)
    # Add message to log
    msg = ' - write new fits: {0}'.format(new_name)
    log.message(msg, with_header=False)
    # Write new fits file
    hdu.writeto(new_file, overwrite=True, output_verify='ignore')

    # Set exposures dictionary entry for work config id
    exposures = work['exposures'][work['exp_type']][work['wrk_config']]
    # Check if tag doesn't exist in exposures
    if tag not in exposures.keys():
        # Initialise exposures list for tag
        exposures[tag] = []

    # Set exposures list entry dictionary
    entry = {
        'file': new_file,
        'proposal': orig.get('PROPID'),
        'object': orig['OBJECT']
    }
    # Add entry dictionary to exposures list
    exposures[tag].append(entry)

    return hdu

# ---------------------------------------------------------------------------- #
def set_header_items(header, work):
# ---------------------------------------------------------------------------- #

    # Set fits header keywords
    header['DISPAXIS'] = (1, 'Dispersion axis (0=vertical, 1=horizontal)')
    # Check wavelength ref and dispersion
    if 'w1' in work and 'dw' in work:
        header['CRPIX1'] = (1, 'Reference pixel')
        header['CRVAL1'] = (work['w1'], 'Coordinate at reference pixel')
        header['CDELT1'] = (work['dw'], 'Coordinate increment per pixel')
        header['CTYPE1'] = ('WAVELENGTH', 'Coordinate type')
        header['W_RMS'] = (work['ws']['w_rms'], 'Wavelength solution rms')
        header['Z_RMS'] = (work['ws']['z_rms'], 'Zero point solution rms')

        # NOTE: The wavelength array is set as:
        # warr = CRVAL1 - (CRPIX1 - 1.) * CDELT1 + np.arange(NAXIS1) * CDELT1

    return

# ---------------------------------------------------------------------------- #
def link_exposure_files(work, log):
# ---------------------------------------------------------------------------- #

    # Set message for log
    msg = ' Link output files:\n'
    log.message(msg, with_header=False)

    # Initialise linked indicator
    linked = False

    # Loop for exposure type exposure groups...
    for tag_exposures in work['exposures'][work['exp_type']].values():

        # Loop for tagged exposures...
        for exposures in tag_exposures.values():

            # Loop for exposures...
            for exposure in exposures:

                # Set source file name
                src_name = os.path.basename(exposure['file'])
                # Set source file name with instrument product directory path
                src_file = exposure['file']
                # Set destination directory
                dst_dir = os.path.join(exposure['proposal'], 'product')

                # if no destination directory, make one
                os.makedirs(dst_dir, exist_ok=True)

                # Add message to log
                msg = ' - {0} -> {1}'.format(src_name, dst_dir)
                log.message(msg, with_header=False)
                # Link source file to destination directory
                link_file(src_name, src_file, dst_dir)
                # Set linked indicator
                linked = True

                # Check if exposure type is arc, i.e., reference spectrum
                if work['exp_type'] == 'arc':
                    # Set exposure file without ramp and file extension
                    exposure_file = exposure['file'].split('.')[0]
                    # Set wildcard for wavelength and zero points fit plot files
                    wildcard = '{0}*.png'.format(exposure_file)
                    # Get wavelength and zero points fit plot source files
                    src_files = sorted(glob.glob(wildcard))

                    # Loop for source (plot) files...
                    for src_file in src_files:

                        # Set source file name
                        src_name = os.path.basename(src_file)
                        # Add message to log
                        msg = ' - {0} -> {1}'.format(src_name, dst_dir)
                        log.message(msg, with_header=False)
                        # Link source file to destination directory
                        link_file(src_name, src_file, dst_dir)

    # Check if nothing was linked
    if not linked:
        # Set message for log
        msg = ' - Nothing linked!'
        log.message(msg, with_header=False)

    # Beautify log
    log.message('', with_header=False)

    return

# ---------------------------------------------------------------------------- #
def link_file(src_name, src_file, dst_dir):
# ---------------------------------------------------------------------------- #

    # Set link (destination) file
    dst_file = os.path.join(dst_dir, src_name)
    # Check if symbolic link exists
    if os.path.isfile(dst_file):
        # Remove symbolic link
        os.remove(dst_file)

    # Make symbolic link
    os.symlink(os.path.join('../..', src_file), dst_file)

    return

# ---------------------------------------------------------------------------- #
def dump_exposures(work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' Dump exposures dictionary'
    log.message(msg, with_header=False)
    # Dump exposures dictionary to file
    dump_json_file(work['exposures'], work['exposures_wrk'])

    return

# ---------------------------------------------------------------------------- #
def dump_wavelength_solutions(solutions, work, log):
# ---------------------------------------------------------------------------- #

    # Check work wavelength solutions
    if solutions['wrk']['solutions']:
        # Add message to log
        msg = ' Dump work wavelength solutions config'
        log.message(msg, with_header=False)
        # Dump work wavelength solutions config to file
        dump_json_file(solutions['wrk'], work['solutions_wrk'])

    # Set existing db wavelength solutions
    solutions_db = solutions['db']
    # Initialise db update indicator: False
    db_update = False

    # Loop for work wavelength solutions...
    for wrk_config in solutions['wrk']['solutions'].keys():

        # Set db config id (remove BVISITID)
        db_config = wrk_config.split('BV')[0]

        # Check if db config id is not in existing db wavelength solutions
        if db_config not in solutions_db['solutions'].keys():
            # Initialise 'new' config entry in db wavelength solutions
            solutions_db['solutions'][db_config] = []

        # Check if observation date is not in existing date list
        if work['obs_date'] not in solutions_db['solutions'][db_config]:
            # Add observation date to date list
            solutions_db['solutions'][db_config].append(work['obs_date'])
            # Sort date list (in place)
            solutions_db['solutions'][db_config].sort()
            # Set db update indicator: True
            db_update = True

    # Check if db wavelength solutions config dump is necessary
    if db_update:
        # Add message to log
        msg = ' Dump db wavelength solutions config'
        log.message(msg, with_header=False)
        # Dump db wavelength solutions config to file
        dump_json_file(solutions['db'], work['solutions_db'])

    return

# ---------------------------------------------------------------------------- #
def load_line_list(work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - load line list: {lamp} {grating}'.format(**work['arc'])
    log.message(msg, with_header=False)

    # Set lamp key
    lamp = work['arc']['lamp'].lower()

    # Set line list file name (with camera and grating angles)
    ll_name = work['line_lists'][lamp].format(**work['arc'])
    # Format line list file name (with camera and grating angles)
    ll_file = os.path.join(work['config_dir'], ll_name)
    # Check if line list file (with camera and grating angles) doesn't exist
    if not os.path.isfile(ll_file):
        # Set general line list file name (without camera and grating angles)
        ll_name = work['line_lists_base'][lamp].format(**work['arc'])
        # Format line list file name (with camera and grating angles)
        ll_file = os.path.join(work['config_dir'], ll_name)

    # Add message to log
    msg = '   - line list file: {0}'.format(ll_name)
    log.message(msg, with_header=False)

    # Load line list: wavelength and flux
    swarr, sfarr = np.loadtxt(ll_file, unpack=True, usecols=(0, 1))
    # Load line list: tag
    starr = np.loadtxt(ll_file, dtype=str, unpack=True, usecols=(2))

    return swarr, sfarr, starr

# ---------------------------------------------------------------------------- #
def load_sky_lines(work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - load line list: sky'
    log.message(msg, with_header=False)
    # Load line list
    ll_file = os.path.join(work['config_dir'], work['line_lists']['sky'])
    swarr = np.loadtxt(ll_file, unpack=True, usecols=(0))
    swarr.sort()  # increasing order, required by evaluate_resolution()'s interpolation

    return swarr

# ---------------------------------------------------------------------------- #
def load_blended_sky_lines(work, log):
# ---------------------------------------------------------------------------- #

    # Add message to log
    msg = ' - load line list: sky (blended ranges)'
    log.message(msg, with_header=False)
    # Load line list
    ll_file = os.path.join(work['config_dir'], work['line_lists']['sky_blended'])
    wmin, wmax = np.loadtxt(ll_file, unpack=True, usecols=(0, 1))

    return np.atleast_1d(wmin), np.atleast_1d(wmax)

# ---------------------------------------------------------------------------- #
def get_fibre_centre(fibre, m, work):
# ---------------------------------------------------------------------------- #

    # Set lower trace fit
    lt = Fit1D([], [], coef=fibre['lower_trace'], **work['trace']['fit'])
    # Set upper trace fit
    ut = Fit1D([], [], coef=fibre['upper_trace'], **work['trace']['fit'])

    # Set j: fibre centre (row pixel) at column m
    j = (ut(m) + lt(m)) / 2.

    return j

# ---------------------------------------------------------------------------- #
def smooth_flux_array(farr, **par):
# ---------------------------------------------------------------------------- #

    # Check if smoothing is required
    if (par and par['window_length'] > 0 and par['polyorder'] > 0):
        # Smooth 1D flux array
        farr = savgol_filter(farr, **par)

    return farr

# ---------------------------------------------------------------------------- #
def orient_fibre_flux(f):
# DEBUGGING
# Due to the detector geometry, the extracted fibre wavelength increases right-to-left (red-to-blue)
# ---------------------------------------------------------------------------- #
    return f[::-1]

# ---------------------------------------------------------------------------- #
def centroid(parr, farr, guess=None, diff=None, kern=KERN, mode='same'):
# ---------------------------------------------------------------------------- #

    '''
    Find the centroid of a line following a similar algorithm as the centroid
    algorithm in IRAF. The input arrays should be an area around the feature
    to be centroided. The default kernel is used if one is not specified.

    The algorithm solves for the solution to the equation

    ..math:: \int (I-I_0) f(x-x_0) dx = 0

    parr: <array> 1D pixel array: observed spectrum
    farr: <array> 1D flux array: observed spectrum
    guess: <int> initial guess (pixel)
    diff: <int> nr of pixels around guess to use for convolution
    kern: <list> kernel to convolve array
    mode: <str> mode of convolution
        full: default, output shape of (N+M-1,)
        same: output of length max(M, N)
        valid: output of length max(M, N) - min(M, N) + 1

    return c: <float> centroid
    '''

    if diff < len(kern):
        diff = len(kern)

    if guess is not None and diff:
        mask = (abs(parr - guess) < diff)

    else:
        mask = np.ones(len(parr), dtype=bool)

    # Convolve flux array with the kernel
    carr = np.convolve(farr[mask], kern, mode=mode)

    # cmask is used to make sure only centre pixels are selected
    cmask = (abs(parr[mask] - parr[mask].mean()) < 3)
    # Interpolate to get centroid
    c = np.interp(0, carr[cmask], parr[mask][cmask])

    return c

# ---------------------------------------------------------------------------- #
def gaussian_1d(x, amplitude, mean, sigma, continuum=0.0):
# ---------------------------------------------------------------------------- #
    '''
    1D Gaussian with optional constant continuum, for line-profile fitting.
    '''
    return amplitude * np.exp(-(x - mean)**2 / (2 * sigma**2)) + continuum

# ---------------------------------------------------------------------------- #
def narrow_line_fit(waves, flux, height_sigma=None, win=None, sigma_err_thresh=None):
# ---------------------------------------------------------------------------- #
    '''
    Fit narrow lines in a rectified fibre for spectral resolution measurement. 
    '''
    med = np.nanmedian(flux)
    mad = 1.4826 * np.nanmedian(np.abs(flux - med))
    height_thresh = med + height_sigma * mad
    peaks, _ = find_peaks(flux, height=height_thresh, distance=win) # initial peak guesses
    lam, fwhm, fwhm_err = [], [], []
    n = flux.size
    for pk in peaks:
        # define a window around peak; skip peaks too close to either edge
        lo = pk - win
        hi = pk + win + 1
        if lo < 0 or hi > n:
            continue
        # require finite data across the window before fitting
        wseg, fseg = waves[lo:hi], flux[lo:hi]
        if wseg.size == 0 or not np.any(np.isfinite(fseg)):
            continue
        # initial guesses for the fit
        p0 = [flux[pk], waves[pk], 2 * (waves[1] - waves[0]), 0.0]
        try:
            (a, x0, sigma, continuum), pcov = curve_fit(gaussian_1d, wseg, fseg, p0=p0)
        # failed to converge, skip peak
        except RuntimeError:
            continue

        # compute error on fit
        perr = np.sqrt(np.diag(pcov))
        sigma_err = perr[2]
        # if fit is unconstrained, skip peak
        if not np.all(np.isfinite(perr)): 
            continue
        # if width of peak is poorly constrained, skip peak
        if sigma_err / abs(sigma) > sigma_err_thresh: 
            continue
        # if the fitted centre drifted off the detected peak, it is likely a blend
        if abs(x0 - waves[pk]) > 0.5 * win * abs(waves[1] - waves[0]):
            continue

        # compute the FWHM of peak
        fwhm_val = 2.3548 * abs(sigma)
        fwhm_err_val = 2.3548 * sigma_err

        fwhm.append(fwhm_val)
        fwhm_err.append(fwhm_err_val)
        # central wavelength
        lam.append(x0)
    return np.array(lam), np.array(fwhm), np.array(fwhm_err)


# ---------------------------------------------------------------------------- #
def fit_fwhm_polynomial(lam, fwhm, fwhm_err, deg=2, nclip=3):
# ---------------------------------------------------------------------------- #
    '''
    Weighted, sigma-clipped polynomial fit to FWHM(lambda). Returns coeffs.
    '''
    order = np.argsort(lam)
    x, y, w = lam[order], fwhm[order], 1.0 / fwhm_err[order]
    coeff = np.polyfit(x, y, deg, w=w)
    for _ in range(nclip):
        resid = y - np.polyval(coeff, x)
        keep = np.abs(resid) < 3 * np.std(resid)
        if keep.all() or (keep.sum() <= deg):  # stop if nothing clipped or too few data points left
            break
        x, y, w = x[keep], y[keep], w[keep]
        coeff = np.polyfit(x, y, deg, w=w)
    return coeff


# ---------------------------------------------------------------------------- #
def compute_spectral_resolution(fibre_image, work, log):
# ---------------------------------------------------------------------------- #
    '''
    Compute spectral resolution.
    Fits skylines per fibre, fits a smooth FWHM(lambda) polynomial per fibre, and returns the median coefficients across fibres.

    fibre_image: <array>  2D rectified sky flux (n_fibres, n_cols)

    return: <dict> {'coeffs', 'order', 'w_min', 'w_max', 'n_fibres'} or None
    '''
    waves = work['we'] 
    height_sigma = work['specres']['height_sigma']
    win = work['specres']['window']
    sigma_err_thresh = work['specres']['sigma_err_thresh']
    order = work['specres']['order']

    n_fibres = fibre_image.shape[0]
    coeffs, lam_min, lam_max = [], [], []

    for i in range(n_fibres):
        try:
            lam, fwhm, fwhm_err = narrow_line_fit(waves, fibre_image[i], height_sigma=height_sigma, win=win, sigma_err_thresh=sigma_err_thresh)
        except (ValueError, RuntimeError):
            # if no fittable lines, shouldn't abort the frame
            continue
        if len(lam) <= order:
            continue

        try:
            coeffs.append(fit_fwhm_polynomial(lam, fwhm, fwhm_err, deg=order))
        except (TypeError, np.linalg.LinAlgError):
            continue

        lam_min.append(lam.min())
        lam_max.append(lam.max())

    if not coeffs:
        log.message('   - resolution: no fibres yielded usable skylines!', with_header=False)
        return None

    # stack coefficients
    coeff_stack = np.vstack(coeffs)  # (n_fibres, deg+1)

    # wavelength range
    w_min = float(np.median(lam_min))
    w_max = float(np.median(lam_max))

    # Per-fibre resolution curves
    # R_stack = np.vstack([waves / np.polyval(c, waves) for c in coeffs])

    R_dict = {'coeffs': coeff_stack.tolist(),
              'order': int(order),
              'w_min': w_min, 'w_max': w_max,
              'n_fibres': len(coeffs)}

    return R_dict

# ---------------------------------------------------------------------------- #
def evaluate_resolution(res, waves):
# ---------------------------------------------------------------------------- #
    '''
    Reconstruct the median resolution R(lambda) across fibres from the stored FWHM polynomial coefficients. 
    Wavelengths outside the line coverage are interpolated.
    '''
    coeffs = res['coeffs']  # FWHM poly coefficients, (n_fibres, deg+1)

    # R(lambda) = waves / FWHM(waves) for every fibre
    fwhm_stack = np.vstack([np.polyval(c, waves) for c in coeffs])  # (n_fibres, N)
    R_stack = waves[None, :] / fwhm_stack

    # mask wavelengths outside the skyline coverage / with unphysical FWHM
    bad = (waves < res['w_min']) | (waves > res['w_max'])
    R_stack[:, bad] = np.nan
    R_stack[fwhm_stack <= 0] = np.nan

    # median across fibres, interpolating over any masked wavelengths
    R = np.nanmedian(R_stack, axis=0)
    good = np.isfinite(R)
    if good.any() and not good.all():
        R[~good] = np.interp(waves[~good], waves[good], R[good])

    return R

# ---------------------------------------------------------------------------- #
def write_resolution_header(header, res):
# ---------------------------------------------------------------------------- #
    '''
    Write spectral-resolution results and parameters into a FITS header.
    '''
    if res is None:
        return header

    deg = res['order']
    header['SPRESDEG'] = (deg, 'Spectral resolution FWHM poly degree')
    header['SPRESWLO'] = (res['w_min'], 'line coverage min wavelength')
    header['SPRESWHI'] = (res['w_max'], 'line coverage max wavelength')
    header['SPRESNFB'] = (res['n_fibres'], 'fibres used for resolution')

    # median polynomial fit coefficient
    coeff = np.median(np.atleast_2d(res['coeffs']), axis=0)
    for i, c in enumerate(coeff):
        power = deg - i
        header[f'SPRESC{power}'] = (float(c), f'Median FWHM coeff for lambda**{power}')
    return header

# ---------------------------------------------------------------------------- #
def plot_wavelength_fit(ws, work, log):
# ---------------------------------------------------------------------------- #

    if not work['output']['plot_wavelength_fit']: return

    # Add message to log
    msg = ' - plot wavelength fit'
    log.message(msg, with_header=False)

    # Set plotting dictionary: arc
    plot_dict = work['plotting']['arc']

    # Set figure size and layout
    plt.figure(1, figsize=plot_dict['figsize'], tight_layout=True)
    # Set height ratios for subplots
    gs = grid.GridSpec(2, 1, height_ratios=[2, 1]) 
    # Set subplots
    ax0 = plt.subplot(gs[0]); ax1 = plt.subplot(gs[1], sharex=ax0)

    # Plot arc spectrum with line list over lay on ax0
    plot_arc_spectrum(ax0, plot_dict, ws, work, log)
    # Set legend
    set_legend(ax0, plot_dict)

    # Set plotting dictionary: residuals
    plot_dict = work['plotting']['residuals']
    # Update xy limits in plotting dictionary:
    # - xlim
    plot_dict['xlim']['min'] = work['we'].min()
    plot_dict['xlim']['max'] = work['we'].max()
    # - ylim
    plot_dict['ylim']['min'] = abs(work['w_res']).max()
    plot_dict['ylim']['max'] = abs(work['w_res']).max()
    # - set plot axis properties
    set_plot_axis_properties(ax1, **plot_dict)

    # Plot residuals as scatter plot on ax1
    ax1.scatter(ws['wm'], work['w_res'], **plot_dict['residuals'])
    # Plot horizontal zero point line
    ax1.axhline(y=0, **plot_dict['zero_line'])
    # Set legend
    set_legend(ax1, plot_dict)

    # Set title dictionary
    title_dict = {'file': work['file'],
                  **work['arc'],
                  **ws['fit'],
                  'rms': ws['w_rms'],
                  'fibre': work['centre_id']}

    # Set title
    title = plot_dict['title_frmt'].format(**title_dict)
    plt.title(title, fontsize=11, y=plot_dict['title_ypos'])
    # Hide xtick labels on ax0 
    plt.setp(ax0.get_xticklabels(), visible=False)

    # Save figure
    if plot_dict['save']:
        # Set png file
        plot_dir = get_plot_dir(work, 'wavelength_calibration')
        png_file = '{0}_wavelength_fit.png'.format(work['file'])
        # Add output directory path to png file
        filepath = os.path.join(plot_dir, png_file)
        # Save plot as png
        plt.savefig(filepath, dpi=180, format='png')

    # Show figure
    if plot_dict['show']: plt.show()
    # Clear current figure
    plt.clf()
    # Close current figure window (if any)
    plt.close()

    return

# ---------------------------------------------------------------------------- #
def plot_arc_spectrum(ax, plot_dict, ws, work, log):
# ---------------------------------------------------------------------------- #

    # Set variables for artificial spectrum
    asw = work['line_list']['aswarr']
    asf = work['line_list']['asfarr']
    # Mask artificial spectrum for observed wavelength range
    masw = asw[(asw > work['we'].min()) * (asw < work['we'].max())]
    masf = asf[(asw > work['we'].min()) * (asw < work['we'].max())]
    # Set line list wavelengths, fluxes and tags
    sw = work['line_list']['swarr']
    sf = work['line_list']['sfarr']
    st = work['line_list']['starr']
    # Mask line list wavelengths, fluxes and tags for observed wavelength range
    msw = sw[(sw > work['we'].min()) * (sw < work['we'].max())]
    msf = sf[(sw > work['we'].min()) * (sw < work['we'].max())]
    mst = st[(sw > work['we'].min()) * (sw < work['we'].max())]
    # Scale artificial spectrum flux for observed flux
    masf *= work['f'].max() / masf.max()

    # Update limits in plotting dictionary:
    # - xlim
    plot_dict['xlim']['min'] = work['we'].min()
    plot_dict['xlim']['max'] = work['we'].max()
    # - ylim
    plot_dict['ylim']['min'] = work['f'].max()
    plot_dict['ylim']['max'] = work['f'].max()
    # Set plot axis properties
    set_plot_axis_properties(ax, **plot_dict)

    # Plot arc spectrum
    ax.plot(work['we'], work['f'], **plot_dict['arc_spectrum'])
####>
    # # Plot artificial spectrum
    # ax.plot(masw, masf, **plot_dict['artificial_spectrum'])
####<
    # Loop for masked line list wavelengths...
    for w, t in zip(msw, mst):

        # Check if line list wavelength must NOT be displayed
        if '*' in t:
            # Don't display... Move on!
            continue

        # Set label for line list wavelength
        lbl = '{0:.2f} ({1})'.format(w, t)

        # Set mask for flux around matched wavelength
        mask = (work['we'] > w - 2.5) * (work['we'] < w + 2.5)

        # Check annotate position
        if plot_dict['annotate_pos'] == 'top':
            # Set xy position of label
            x, y = w, ax.get_ylim()[1]

        else:
            # Set xy position of label
            x, y = w, work['f'][mask].max() * 1.010

        # Add label for line list wavelength
        ax.annotate(lbl, (x, y), **plot_dict['annotate'])

        # Check matched line list wavelengths
        if ws and ws['wm']:
            # Check if masked line list wavelength was matched
            if w in ws['wm']:
                # Plot vertical line for matched wavelength
                ax.axvline(x=w, **plot_dict['matched_lines'])

            else:
                # Plot vertical line for masked wavelength
                ax.axvline(x=w, **plot_dict['masked_lines'])

    return

# ---------------------------------------------------------------------------- #
def plot_zero_points_fit(ws, work, log):
# ---------------------------------------------------------------------------- #

    if not work['output']['plot_zero_points_fit']: return

    # Add message to log
    msg = ' - plot zero points fit'
    log.message(msg, with_header=False)

    # Set zero points fit
    zf = Fit1D([], [], coef=ws['z_coef'], **work['zero_points']['fit'])
    # Set mask for non-zero zero points
    nz = work['zps'] != 0.

    # Set plotting dictionary: zero_points_fit
    plot_dict = work['plotting']['zero_points_fit'].copy()

    # Set figure size and layout
    plt.figure(1, figsize=plot_dict['figsize'], tight_layout=True)
    # Set subplot
    ax = plt.subplot(1, 1, 1)

    # Update xy limits in plotting dictionary:
    # - xlim
    plot_dict['xlim']['min'] = work['zps'][nz].min()
    plot_dict['xlim']['max'] = work['zps'][nz].max()
    # - ylim
    plot_dict['ylim']['min'] = work['r'].max()
    plot_dict['ylim']['max'] = work['r'].max()
    # Set plot axis properties
    set_plot_axis_properties(ax, **plot_dict)

    # Plot zero points
    ax.scatter(work['zps'][nz], work['r'][nz], **plot_dict['zero_points'])
    # Plot zero points fit
    ax.plot(zf(work['r']), work['r'], **plot_dict['fit'])
    # Set legend
    set_legend(ax, plot_dict)

    # Set title dictionary
    title_dict = {'file': work['file'],
                  **work['zero_points']['fit'],
                  'rms': ws['z_rms']}
    # Set title
    title = plot_dict['title_frmt'].format(**title_dict)
    plt.title(title, fontsize=11, y=plot_dict['title_ypos'])

    # Save figure
    if plot_dict['save']:
        # Set png file
        plot_dir = get_plot_dir(work, 'wavelength_calibration')
        png_file = '{0}_zps_fit.png'.format(work['file'])
        # Add output directory path to png file
        filepath = os.path.join(plot_dir, png_file)
        # Save plot as png
        plt.savefig(filepath, dpi=180, format='png')

    # Show figure
    if plot_dict['show']: plt.show()
    # Clear current figure
    plt.clf()
    # Close current figure window (if any)
    plt.close()

    return

# ---------------------------------------------------------------------------- #
def plot_continuum_fit(key, tag, id, xarr, yarr, ysig, cf, mask, work, log, gpcnt=None):
# ---------------------------------------------------------------------------- #

    if not work['output']['plot_continuum_fit']: return

    # Set plotting dictionary: continuum_fit
    plot_dict = work['plotting']['continuum_fit'].copy()

    fig, (ax, ax_gpm) = plt.subplots(2, 1, figsize=plot_dict['figsize'], sharex=True, gridspec_kw={'height_ratios': [4, 1], 'hspace': 0})

    # highlight columns excluded from the fit (e.g. skylines), same style as sky_continuum_scaling_plot
    change = np.diff(np.concatenate([[0], (~mask).astype(int), [0]]))
    starts = xarr[np.where(change == 1)[0]]
    ends = xarr[np.where(change == -1)[0] - 1]
    for i, (s, e) in enumerate(zip(starts, ends)):
        ax.axvspan(s, e, color='grey', alpha=0.15, zorder=0, label='Masked' if i == 0 else None)

    cf_vals = cf(xarr)
    # Masked pixels (no good pixels) are left as gaps
    if gpcnt is not None:
        masked = ~(np.asarray(gpcnt) > 0)
        ysig = np.where(masked, np.nan, ysig)
        yarr = np.where(masked, np.nan, yarr)

    # Update xy limits in plotting dictionary:
    # - xlim
    plot_dict['xlim']['min'] = xarr.min()
    plot_dict['xlim']['max'] = xarr.max()
    # - ylim: spectrum in the fitted pixels together with the fit and zero, so both the continuum level and the fit are visible
    fit_vals = np.concatenate([np.asarray(ysig)[mask], cf_vals[mask], [0.]])
    fit_vals = fit_vals[np.isfinite(fit_vals)]
    lo, hi = np.percentile(fit_vals, [1, 99]) if fit_vals.size else (np.nan, np.nan)
    pad = 0.3 * (hi - lo)
    plot_dict['ylim']['min'], plot_dict['ylim']['max'] = lo - pad, hi + pad
    # Set plot axis properties
    set_plot_axis_properties(ax, **plot_dict)
    ax.set_xlabel('')
    plt.setp(ax.get_xticklabels(), visible=False)

    # Plot spectrum - clipped
    ax.plot(xarr, ysig, **plot_dict['clip'])
    # Plot continuum fit
    ax.plot(xarr, cf_vals, **plot_dict['fit'])
    # Plot spectrum: continuum fit subtracted
    ax.plot(xarr, yarr - cf_vals, **plot_dict['subtract'])
    # Plot horizontal zero point line
    ax.axhline(y=0, **plot_dict['zero_line'])
    # Set legend
    set_legend(ax, plot_dict)

    # Good detector pixels per column (the fit mask is shown as grey bands above)
    if gpcnt is not None:
        ax_gpm.fill_between(xarr, 0, gpcnt, step='mid', color='grey', alpha=0.5)
        ax_gpm.set_ylim(0, np.nanmax(gpcnt) + 1)
        ax_gpm.set_ylabel('# good pixels', fontsize=12, labelpad=plot_dict['labelpad'])
    else:
        ax_gpm.step(xarr, mask, where='mid', color='grey', alpha=0.8, linewidth=0.6)
        ax_gpm.fill_between(xarr, 0, mask, step='mid', color='black', alpha=0.15)
        ax_gpm.set_ylabel('fit pixels', fontsize=12, labelpad=plot_dict['labelpad'])
    ax_gpm.set_xlabel(plot_dict['xlabel'], fontsize=plot_dict['label_fontsize'], labelpad=plot_dict['labelpad'])
    ax_gpm.set_xlim(xarr.min(), xarr.max())

    # Set title dictionary
    title_dict = {'file': work['file'],
                  **work['continuum'][key]['fit'],
                  'order': cf.order,
                  'tag': tag.capitalize(),
                  'id': id}
    # Set title
    title = plot_dict['title_frmt'].format(**title_dict)
    ax.set_title(title, fontsize=18, pad=15)

    # Save figure
    if plot_dict['save']:
        plot_dir = get_plot_dir(work, 'continuum_fitting')
        png_file = '{0}_continuum_fit_{1}_{2}.png'.format(work['file'], tag, id)
        filepath = os.path.join(plot_dir, png_file)
        plt.savefig(filepath, dpi=180, format='png', bbox_inches='tight')
    # Show figure
    if plot_dict['show']:
        plt.show()
    plt.close(fig)

    return

# ---------------------------------------------------------------------------- #
def set_plot_axis_properties(ax, **plot_dict):
# ---------------------------------------------------------------------------- #

    # Set x label
    if plot_dict['xlabel']: ax.set_xlabel(plot_dict['xlabel'], fontsize=plot_dict.get('label_fontsize'), labelpad=plot_dict.get('labelpad'))
    # Set y label
    if plot_dict['ylabel']: ax.set_ylabel(plot_dict['ylabel'], fontsize=plot_dict.get('label_fontsize'), labelpad=plot_dict.get('labelpad'))
    # Set x limits (skip if NaN/Inf, e.g. from an all-bad row -- keep matplotlib's autoscale)
    xmin = plot_dict['xlim']['min'] * plot_dict['xlim']['min_factor']
    xmax = plot_dict['xlim']['max'] * plot_dict['xlim']['max_factor']
    if np.isfinite(xmin) and np.isfinite(xmax):
        ax.set_xlim([xmin, xmax])
    # Set y limits
    ymin = plot_dict['ylim']['min'] * plot_dict['ylim']['min_factor']
    ymax = plot_dict['ylim']['max'] * plot_dict['ylim']['max_factor']
    if np.isfinite(ymin) and np.isfinite(ymax):
        ax.set_ylim([ymin, ymax])
    # Set minor ticks on
    ax.minorticks_on()
    # Set ticks position
    ax.xaxis.set_ticks_position('both')
    ax.yaxis.set_ticks_position('both')

    return

# ---------------------------------------------------------------------------- #
def set_legend(ax, plot_dict):
# ---------------------------------------------------------------------------- #

    # Get legend handles and labels
    handles, labels = ax.get_legend_handles_labels()

    # Check if legend order is a list
    if isinstance(plot_dict['legend_order'], list):
        # Set legend order list
        legend_order = plot_dict['legend_order']

    # ... Else if alphabetic
    elif plot_dict['legend_order'] == 'alphabetic':
        # Set alphabetic legend order list
        legend_order = [labels.index(l) for l in sorted(set(labels))]

    # Re-order display sequence
    handles, labels = ([handles[i] for i in legend_order],
                       [labels[i] for i in legend_order])

    # nothing labeled
    if not handles: return

    # Set legend
    ax.legend(handles, labels, **plot_dict['legend'])

    return

# ---------------------------------------------------------------------------- #

# ---------------------------------------------------------------------------- #
class SALTError(Exception):
# ---------------------------------------------------------------------------- #

    '''Basic exception'''
    pass

# ---------------------------------------------------------------------------- #