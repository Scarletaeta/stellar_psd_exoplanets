import numpy as np
from scipy.spatial.distance import cdist
from statsmodels.distributions.empirical_distribution import ECDF
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import Divider, Size
import seaborn as sns
import pickle

import pandas as pd
# pandas settings to print all columns
pd.set_option('display.max_columns', None)
pd.options.mode.use_inf_as_na = True
from os import path
import sys
sys.path.append('..')

from plotting.cuts import separate_psds_v2

plt.rcParams.update({
    #'text.usetex': True, # Messes up because I do not have TeX installed
    # Use A&A font
    #'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14, 'xtick.labelsize': 14, 'ytick.labelsize': 14,
                     'legend.fontsize': 10, 'figure.titlesize': 14, 
                     'axes.facecolor': 'lightgrey',
                     'axes.grid': True, 'axes.axisbelow': True, # Put grid behind data
                     'lines.linewidth': 1.2, 
                     'lines.markersize': 8, # Sets marker size for scatter plots but also possibly line plots
                    'lines.markeredgecolor': 'none',
                    'image.cmap': 'inferno_r', # default colormap
                    'xtick.direction': 'in', 'ytick.direction': 'in',
                    'xtick.major.size': 7, 'ytick.major.size':7, #default 3.5
                    'xtick.minor.size': 3, 'ytick.minor.size':3, #default 2
                    #'patch.edgecolor': 'none', 'patch.force_edgecolor': False, 
                    'scatter.edgecolors': 'none', #edgecolors
                    #'scatter.s': 8, # default size
                     #'lines.linestyle': 'dashed', # does not work with rcParams (copilot comment: use plt.plot() instead)
                     #'lines.color': 'r',
                     })


def energy_distance(x, y):
    """Compute energy distance between two 1D samples."""
    x = np.array(x).reshape(-1, 1)  # Ensure 2D for cdist
    y = np.array(y).reshape(-1, 1)
    xx = np.mean(cdist(x, x, 'cityblock'))  # Mean absolute differences within X, (1/n**2)|X_i - X_j|
    # cdist: Compute distance between each pair of the two collections of inputs.
    yy = np.mean(cdist(y, y, 'cityblock'))  # Within Y, (1/m**2)|Y_i - Y_j|
    xy = np.mean(cdist(x, y, 'cityblock'))  # Between X and Y, (1/(nm))|X_i - Y_j|
    return 2 * xy - xx - yy  # Energy distance formula


def pooled_sd(x, y, exact=True):  
    x_n, y_n = len(x), len(y)  
    x_var = np.var(x, ddof=1)  # Unbiased variance  
    y_var = np.var(y, ddof=1)  
    
    if exact:  
        # Standard formula for t-tests (small samples)  
        return np.sqrt(((x_n - 1) * x_var + (y_n - 1) * y_var) / (x_n + y_n - 2))  
    else:  
        # Simplified formula (large samples)  
        return np.sqrt((x_n * x_var + y_n * y_var) / (x_n + y_n))  

# Usage  
#pooled_std_exact = pooled_std(X, Y, exact=True)  
#print(f"Pooled SD (exact): {pooled_std_exact:.3f}")  



#def ed_stats(x, y, e_observed, e_null, verbose=False):
def ed_stats(x, y, e_pert, e_null, verbose=False): # [26/06/2025]

    """
    Calculate energy distance statistics.
    :param x: First sample
    :param y: Second sample
    :param e_pert: Perturbed energy distances
    :param e_null: Null energy distances
    :param verbose: If True, print the results
    :return: Dictionary with energy distance statistics
    """

    # Energy distance between the two samples
    #e_original = energy_distance(x, y) # This is for unlogged data
    e_obs = energy_distance(x, y) # This is for unlogged data

    # Mean observed energy distance
    #e_observed_mean = np.mean(e_observed)
    e_pert_mean = np.mean(e_pert) #[26/06/2025]

    # Standard deviation of the pooled (original) samples
    pooled_sdev = pooled_sd(x, y)

    # Standardised energy distance:
    #e_standardised = e_observed_mean / pooled_sdev
    # Yes, DS now says it should be the original ED. [25/06/2025]
    # #It says that e_observed_mean / pooled_sdev could be used to check for error amplification
    e_obs_standard = e_obs / pooled_sdev # [25/06/2025]
    e_pert_standard = e_pert_mean / pooled_sdev # [26/06/2025]

    stats = {
        'e_obs': e_obs, # [26/06/2025]
        'e_obs_stand': e_obs_standard, # [26/06/2025]
        'p_obs': np.mean(e_null >= e_obs), # [26/06/2025]

        'e_pert_mean': e_pert_mean, # [26/06/2025]
        'e_pert_stand': e_pert_standard, # [26/06/2025]
        'p_pert': np.mean(e_null >= e_pert_mean), # [26/06/2025]
        # According to DS, the e_observed here should be the original e_observed?!
        #'p_val': np.mean(e_null >= e_original), # [25/06/2025]
        
        'e_null_mean': np.mean(e_null), # This is of little use. It is the ED of the null (perturbed pooled) samples.

        'p_obs_pert': np.mean(e_pert >= e_obs), # [26/06/2025] The proportion of perturbed EDs that are greater than or equal to the observed ED. Hopefully this is ~50% (I think I hope that?)
        'error_amp': e_pert_mean / e_obs, # Ratio of the mean perturbed ED to the observed ED. Tells us how much the errors change the ED.

        'x_sdev': np.std(x),
        'y_sdev': np.std(y),
        'pooled_sdev': pooled_sdev,

        #'e_obs_over_e_obs_stand': e_obs / e_obs_standard, # If the pooled standard deviation is (much) larger than this ratio, the observed energy distance is smaller than expected.
        # I don't think that this is useful [26/06/2025]
        }
    
    if verbose:
        # Make into a df:
        stats_df = pd.DataFrame(stats, index=[0])
        print(stats_df)
        #print(f"Observed energy distance: {e_obs:.3f}")
        #print(f"Standardised observed energy distance: {e_obs_standard:.3f}")
        #print(f"i.e. the original distribution differ by {e_obs_standard:.2%} pooled standard deviations.")
        #print(f"Observed p-value: {stats['p_val']:.3f}")
        #print(f"Energy distance of the original samples: {e_original:.3f}")
        #print(f"Null energy disatnce: {np.mean(e_null):.3f}")
        #print(f"Effect of errors: {stats['error_amp']:.3f}")
        #print(f"Pooled standard deviation: {pooled_sdev:.3f}")
        #print(f"Ratio of the observed energy distance to the standardised energy distance: {stats['e_original_over_standard']:.3f}")
        #print(f"If pooled standard deviation ({pooled_sdev:.3f}) is >>, {stats['e_original_over_standard']:.3f}, then the effect size is small.")

    return stats



def perturb_data(values, errs1, errs2, minimum=None, maximum=None, log10=False):
    """
    Perturb the data (once) by adding Gaussian noise.
    :param data: Data to be perturbed
    :param errs1: Positive errors
    :param errs2: Negative errors (absolute values)
    :param minimum: Minimum value for the perturbed data. If using log10, this should be set to a positive lower physical limit or any small positive number.
    :param maximum: Maximum value for the perturbed data.
    :param log10: If True, convert perturbed data to log10 space
    :return: Perturbed data
    """

    # Ensure data is a numpy array
    if not isinstance(values, np.ndarray):
        values = np.array(values)
    # Ensure errs1 and errs2 are numpy arrays
    if not isinstance(errs1, np.ndarray):
        errs1 = np.array(errs1)
    if not isinstance(errs2, np.ndarray):
        errs2 = np.array(errs2)
    # Check if data and errors have the same shape
    if values.shape != errs1.shape or values.shape != errs2.shape:
        raise ValueError("Data and error arrays must have the same shape.")
    
    # Check if any errors are negative
    if np.any(errs1 < 0):
        raise ValueError("Positive errors (errs1) cannot be negative.")
    if np.any(errs2 < 0):
        print("Warning: Some errs2 are negative. Converting to absolute values.")
        # TODO: if you plot true obliquities, you may need to change this. But actually, it is probably fine!
        errs2 = np.abs(errs2)
    # Check if any values are negative
    if np.any(values < 0):
        print("Warning: Some values are negative. Proceeding assuming that this is correct (only true if obliquities).")
    
    # Calculate the lower and upper bounds
    lower = values - errs2  # Lower bound
    upper = values + errs1  # Upper bound

    if log10 and minimum is None:
        minimum = 1e-30  # Set a default minimum value for log10 conversion
    # TODO: eccentricity has a lot of lower bounds below or extremely close to zero. This is not a problem, but it may be worth checking. [29/04/2025]
    # If using log10, you will have to drop any values whose errors take them <= 0. [29/04/2025]
    # TODO: in the notebook, make a dictionary to set which values will use log10 [29/04/2025]
    # For those that use log10, drop any values <= 0
    
    # Raise waring if any bounds are below the minimum value (if set)
    if minimum is not None:
        if np.any(lower < minimum):
            print(f"Warning: Some lower bounds are below the minimum value set, {minimum}. Setting them to {minimum}.")
            lower = np.maximum(lower, minimum)
        if np.any(upper < minimum):
            print(f"Warning: Some upper bounds are below the minimum value set, {minimum}. Setting them to {minimum}.")
            upper = np.maximum(upper, minimum)
    
    # Raise a warning if any bounds are above the maximum value (if set)
    # You may wish to switch to an error here, but this is a warning for now [22/04/2025].
    if maximum is not None:
        if np.any(lower > maximum):
            print(f"Warning: Some lower bounds are above the maximum value set, {maximum}. Setting them to {maximum}.")
            lower = np.minimum(lower, maximum)
            #raise ValueError(f"Lower bounds cannot be above the maximum value set, {maximum}.")
        if np.any(upper > maximum):
            print(f"Warning: Some upper bounds are above the maximum value set, {maximum}. Setting them to {maximum}.")
            upper = np.minimum(upper, maximum)
            #raise ValueError(f"Upper bounds cannot be above the maximum value set, {maximum}.")

    # Ensure lower and upper bounds are not equal
    if np.any(lower == upper):
        raise ValueError("Lower and upper bounds cannot be equal.") 
        # Note: in this case, one of the errors is zero.

    # Ensure that upper bounds are greater than lower bounds
    if np.any(upper <= lower):
        raise ValueError("Upper bounds must be greater than lower bounds.")

    #print(f"Lower bounds: {lower}")
    #print(f"Upper bounds: {upper}")

    # Calculate the perturbation
    perturbed = np.random.uniform(lower, upper)

    # If log10 is True, convert perturbed values to log10 space
    if log10:
        # Check if any perturbed values are less than or equal to 0. Log10 of x <= 0 is undefined.
        if np.any(perturbed <= 0):
            raise ValueError("Perturbed values must be positive for log10 conversion. If negative perturbations are possible, set minimum to the lowest physical possibility or a small positive number.")
        # Convert to log10 space
        perturbed = np.random.uniform(np.log10(lower), np.log10(upper))
    
    return perturbed



def pool_data(x, y, seed=42):
    """
    Pool the data from two samples.
    :param x: First sample
    :param y: Second sample
    :return: Pooled data
    """
    # Ensure x and y are numpy arrays
    if not isinstance(x, np.ndarray):
        x = np.array(x)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
    
    # Check if x and y have the same shape
    #if x.shape != y.shape:
    #    raise ValueError("Data arrays must have the same shape.")
    
    # Pool the data
    pooled = np.concatenate((x, y))

    # Shuffle the pooled data
    indices = np.arange(len(pooled))
    np.random.seed(seed) # Set the random seed for reproducibility
    np.random.shuffle(indices) 

    # Split the pooled data into two samples of the same size as the original samples
    x_null = pooled[indices[:len(x)]]
    y_null = pooled[indices[len(x):]]
    
    return x_null, y_null



def get_subsamples(df, col, class_col="class"):
    """
    Get the low and high subsamples from the dataframe.
    :param df: Dataframe
    :param col: Column name
    :param class_col: Class column name
    :return: Low (x) and high (y) subsamples: x, y, x_errs1, x_errs2, y_errs1, y_errs2
    """

    # Get the indices of the low and high PSDs
    psd_loc, _ = separate_psds_v2(df, verbose=False, class_col=class_col)

    # Set up the data arrays
    x = np.array(df.loc[psd_loc['low_psd_loc'], col])                           # Subsample 1 periods
    y = np.array(df.loc[psd_loc['high_psd_loc'], col])                          # Subsample 2 periods
    x_errs1 = np.array(df.loc[psd_loc['low_psd_loc'], f"{col}err1"])            # Positive errors for X 
    x_errs2 = np.abs( np.array(df.loc[psd_loc['low_psd_loc'], f"{col}err2"]) )  # Negative errors for X
    y_errs1 = np.array(df.loc[psd_loc['high_psd_loc'], f"{col}err1"])           # Positive errors for Y
    y_errs2 = np.abs( np.array(df.loc[psd_loc['high_psd_loc'], f"{col}err2"]) ) # Negative errors for Y

    # Check if x and y have the same shape
    #if x.shape != y.shape:
    #    raise ValueError("Data arrays must have the same shape.")
    # Check if x_errs1, x_errs2, y_errs1, and y_errs2 have the same shape as x and y
    if x_errs1.shape != x.shape or x_errs2.shape != x.shape or y_errs1.shape != y.shape or y_errs2.shape != y.shape:
        raise ValueError("Error arrays must have the same shape as data arrays.")
    # Check if any errors are negative
    if np.any(x_errs1 < 0) or np.any(x_errs2 < 0) or np.any(y_errs1 < 0) or np.any(y_errs2 < 0):
        print("Warning: Error arrays contain negative values.")
    # Check if any values are negative
    if np.any(x < 0) or np.any(y < 0):
        print("Warning: Some values are negative. Proceeding assuming that this is correct (only true if obliquities).")
    # Check if any values are NaN
    if np.any(np.isnan(x)) or np.any(np.isnan(y)):
        print("Warning: Data arrays contain NaN values.")
    # Check if any errors are NaN
    if np.any(np.isnan(x_errs1)) or np.any(np.isnan(x_errs2)) or np.any(np.isnan(y_errs1)) or np.any(np.isnan(y_errs2)):
        print("Warning: Error arrays contain NaN values.")


    return x, y, x_errs1, x_errs2, y_errs1, y_errs2




def mc_simulation(df, col, class_col="class", n=1000, log10=False, verbose=False):
    """
    Perform Monte Carlo simulation to calculate energy distance statistics.
    :param x: First sample
    :param y: Second sample
    :param n: Number of simulations
    :param alpha: Significance level
    :param verbose: If True, print the results
    :return: Dictionary with energy distance statistics
    """
    
    # Get the indices of the low and high PSDs
    #psd_loc, _ = separate_psds_v2(df, verbose=False, class_col=class_col)

    # Set up the data arrays
    #x = np.array(df.loc[psd_loc['low_psd_loc'], col])                           # Subsample 1 periods
    #y = np.array(df.loc[psd_loc['high_psd_loc'], col])                          # Subsample 2 periods
    #x_errs1 = np.array(df.loc[psd_loc['low_psd_loc'], f"{col}err1"])            # Positive errors for X 
    #x_errs2 = np.abs( np.array(df.loc[psd_loc['low_psd_loc'], f"{col}err2"]) )  # Negative errors for X
    #y_errs1 = np.array(df.loc[psd_loc['high_psd_loc'], f"{col}err1"])           # Positive errors for Y
    #y_errs2 = np.abs( np.array(df.loc[psd_loc['high_psd_loc'], f"{col}err2"]) ) # Negative errors for Y
    x, y, x_errs1, x_errs2, y_errs1, y_errs2 = get_subsamples(df, col, class_col=class_col)

    # Check if x and y have the same shape
    # Now done in get_subsamples [23/04/2025]
    #if x.shape != y.shape:
    #    raise ValueError("Data arrays must have the same shape.")
    
    # Empty arrays to store the observed and null energy distances
    e_observed = np.zeros(n)
    e_null = np.zeros(n)

    # Empty lists for storing perturbed data:
    x_perturbed_store = []
    y_perturbed_store = []

    # Empty lists for storing observed (perturbeed) histograms:
    #x_perturbed_hist = []
    #y_perturbed_hist = []

    # Empty lists for storing observed (perturbed) ECDFs:
    x_perturbed_cdfs = []
    y_perturbed_cdfs = []

    # Calculate the observed (perturbed) and null (pooled) energy distances
    for i in range(n):

        # Set the seed for this iteration. Creates reproducible results.
        np.random.seed(42 + i)

        #### Generate the observed distribution (from perturbed data)
        # Create the observed data set: perturb the data within errors
        x_perturbed = perturb_data(x, x_errs1, x_errs2, log10=log10) # This will be in log10 if log10 is True
        y_perturbed = perturb_data(y, y_errs1, y_errs2, log10=log10)
        x_perturbed_store.append(x_perturbed)
        y_perturbed_store.append(y_perturbed)

        # Compute histograms
        #x_perturbed_hist.append(np.histogram(x_perturbed, bins=30, density=True)) 
        #y_perturbed_hist.append(np.histogram(y_perturbed, bins=30, density=True))

        # Compute the CDFs
        x_perturbed_ecdf = ECDF(x_perturbed) # This will be in log10 if log10 is True
        y_perturbed_ecdf = ECDF(y_perturbed)
        x_perturbed_cdfs.append(x_perturbed_ecdf) # Thus, this will be in log10 if log10 is True
        y_perturbed_cdfs.append(y_perturbed_ecdf)
        # x_perturbed_cdfs and y_perturbed_cdfs are not outputting as arrays [29/04/2025]

        # Calculate the energy distance for the perturbed data
        e_observed[i] = energy_distance(x_perturbed, y_perturbed) # This will be in log10 if log10 is True
        # e_observed is now e_pert # [26/06/2025]

        #### Generate the null distribution (from pooled perturbed data)
        # Pool the perturbed data
        x_null, y_null = pool_data(x_perturbed, y_perturbed, seed=i) # This will be in log10 if log10 is True

        # Compute the energy distance for the null distributions
        e_null[i] = energy_distance(x_null, y_null) # This will be in log10 if log10 is True


    return x_perturbed_cdfs, y_perturbed_cdfs, e_observed, e_null, x_perturbed_store, y_perturbed_store



def common_grid(x, y, x_errs1, x_errs2, y_errs1, y_errs2, log10=False, N=500):
    """
    Generate a grid of x-axis values for plotting.
    :param x: First sample
    :param y: Second sample
    :param x_errs1: Positive errors for x
    :param x_errs2: Negative errors for x
    :param y_errs1: Positive errors for y
    :param y_errs2: Negative errors for y
    :param log10: If True, convert x-axis values to log10 space
    :param N: Number of points in the grid
    :return: Grid of x-axis values
    """

    # The input values should not be logs

    # Upper and lower x-axis values
    lower = min(np.min(x - x_errs2), np.min(y - y_errs2))
    upper = max(np.max(x + x_errs1), np.max(y + y_errs1))

    if log10:
        # Check if any values are less than or equal to 0. Log10 of x <= 0 is undefined.
        if np.any(lower <= 0) or np.any(upper <= 0):
            raise ValueError("Values +/- errors must be positive for log10 conversion.")
        # Convert to log10 space
        lower = np.log10(lower)
        upper = np.log10(upper)

    # Create a grid of x-axis values
    grid = np.linspace(lower, upper, N)

    return grid



def common_grid_from_df(df, col, class_col="class", log10=False, N=500):
    # NOT USED
    """
    Generate a common grid of x-axis values for plotting two subsamples.
    :param x: First sample
    :param y: Second sample
    :param x_errs1: Positive errors for x
    :param x_errs2: Negative errors for x
    :param y_errs1: Positive errors for y
    :param y_errs2: Negative errors for y
    :param log10: If True, convert x-axis values to log10 space
    :param N: Number of points in the grid
    :return: Grid of x-axis values
    """

    # The input values should not be logs

    # Get the indices of the low and high PSDs
    psd_loc, _ = separate_psds_v2(df, verbose=False, class_col=class_col)

    # Set up the data arrays
    #x = np.array(df.loc[psd_loc['low_psd_loc'], col])                           # Subsample 1 periods
    #y = np.array(df.loc[psd_loc['high_psd_loc'], col])                          # Subsample 2 periods
    #x_errs1 = np.array(df.loc[psd_loc['low_psd_loc'], f"{col}err1"])            # Positive errors for X 
    #x_errs2 = np.abs( np.array(df.loc[psd_loc['low_psd_loc'], f"{col}err2"]) )  # Negative errors for X
    #y_errs1 = np.array(df.loc[psd_loc['high_psd_loc'], f"{col}err1"])           # Positive errors for Y
    #y_errs2 = np.abs( np.array(df.loc[psd_loc['high_psd_loc'], f"{col}err2"]) ) # Negative errors for Y
    #x, y, x_errs1, x_errs2, y_errs1, y_errs2 = get_subsamples(df, col, class_col=class_col)

    # Check if x and y have the same shape
    #if x.shape != y.shape:
    #    raise ValueError("Data arrays must have the same shape.")

    # Create a grid of x-axis values
    #grid = common_grid(x, y, x_errs1, x_errs2, y_errs1, y_errs2, log10=log10, N=N)
    grid = common_grid(get_subsamples(df, col, class_col=class_col), log10=log10, N=N)

    return grid



def cdf_confidence_bands(cdfs, grid, alpha=0.05):
    """
    Calculate the alpha-level confidence bands for the empirical historams or CDFs.
    :param cdfs: List of empirical CDF or 1D histogram functions
    :param grid: Grid of x-axis values
    :param alpha: Significance level
    :param ecdf: If True, use the empirical CDFs. If False, calculate histograms.
    :return: Lower and upper bounds of the confidence bands
    """
    # Ensure cdfs is a numpy array
    #if not isinstance(cdfs, np.ndarray):
    #    cdfs = np.array(cdfs)
    #    raise ValueError("cdfs must be a numpy array.") # Not sure whether this does have to be or should be a numpy array [29/04/2025]
    
    # Ensure grid is a numpy array
    if not isinstance(grid, np.ndarray):
    #    grid = np.array(grid)
        raise ValueError("Grid must be a numpy array.")
    
    # Evaluate the histogram/CDF at all points in the grid (-> an array of cumulative probabilities)
    values = np.array([cdf(grid) for cdf in cdfs])

    # Note: these are not used again

    # Calculate the lower and upper bounds of the alpha-level confidence bands
    lower = np.percentile(values, 100 * alpha / 2, axis=0)
    upper = np.percentile(values, 100 * (1 - alpha / 2), axis=0)
    
    return lower, upper



def hist_confidence_bands(data, grid, alpha=0.05, return_hist=1000):
    """
    Calculate the alpha-level confidence bands for the empirical histograms.
    :param data: The data (perturbed data) to calculate the histograms from
    :param data: List of empirical histogram functions -XX
    :param grid: Grid of x-axis values
    :param alpha: Significance level
    :return: Lower and upper bounds of the confidence bands
    """
    # Ensure data is a numpy array
    if not isinstance(data, np.ndarray):
        data = np.array(data)
        print("Warning: data is not a numpy array. Converting to numpy array (mc_simulation_finctions.hist_confidence_bands().")
        #print(data)
    #    raise ValueError("data must be a numpy array.")
    
    
    # Ensure grid is a numpy array
    if not isinstance(grid, np.ndarray):
    #    grid = np.array(grid)
        raise ValueError("Grid must be a numpy array.")
    
    # Create the histograms
    #hist_counts, _ = np.array([np.histogram(d, bins=grid, density=True)[0] for d in data])
    # density=True: the integral over the range is 1
    # If bins is a sequence, it defines a monotonically increasing array of bin edges, including the rightmost edge, allowing for non-uniform bin widths.
    hist_counts = np.array([np.histogram(d, bins=grid, density=True)[0] for d in data]) # [26/06/2025]
    # Each row of hist_counts contains the histogram bin counts (densities) for one perturbed sample, and each column corresponds to a particular bin.
    # It does NOT contain the bin edges.
    # It only contains the histogram values (the first element of the tuple returned by np.histogram). 

    # Calculate the lower and upper bounds of the alpha-level confidence bands
    lower = np.percentile(hist_counts, 100 * alpha / 2, axis=0)
    upper = np.percentile(hist_counts, 100 * (1 - alpha / 2), axis=0)

    # Every <return_hist>th (default 1000) histogram
    hist_counts = hist_counts[::1000] 
    
    return lower, upper, hist_counts



#figsize_x = 5 # [05/09/2025] again on [02/01/2026]
#figsize_y = 5

figsize_x = 4 # [15/09/2025]
figsize_y = 4


xlabels_non_log = {
    'NEA_pl_masse': r'$m_p \, [M_\oplus]$',
    'NEA_pl_rade': r'$r_p \, [R_\oplus]$',
    "NEA_pl_sma": r"$a_p \, {\rm [AU]}$",
    'NEA_pl_period': r'$P \, [{\rm days}]$',
    "NEA_pl_e": r"$e$",
    "NEA_pl_i": "Inclination [deg]",
    "NEA_pl_ratror": "Planet radius / Stellar radius",
    "NEA_pl_trueobliq": "Obliquity [deg]",
    'NEA_pl_insol': r'${\rm Insolation} [S_\oplus$]',
    "NEA_pl_teq": "Equilibrium temperature [K]",
    "NEA_pl_dens": r"Density [g cm$^{3}$]",
    "NEA_st_age": "Stellar age [Gyr]",
}

xlabels_log10 = {
    'NEA_pl_masse': r'$\log m_p \, [M_\oplus]$',
    'NEA_pl_rade': r'$\log r_p \, [R_\oplus]$',
    "NEA_pl_sma": r"$\log a_p \, [{\rm AU}]$",
    'NEA_pl_period': r'$\log P \, [{\rm days}]$',
    "NEA_pl_e": r"$e$",
    "NEA_pl_i": "Inclination [deg]",
    "NEA_pl_ratror": "Planet radius / Stellar radius",
    "NEA_pl_trueobliq": "Obliquity [deg]",
    'NEA_pl_insol': r'Insolation [S$_\oplus$]',
    "NEA_pl_teq": "Equilibrium temperature [K]",
    "NEA_pl_dens": r"Density [g/cm$^{3}$]",
    "NEA_st_age": r"Stellar age [Gyr]",
}

titles = {
    'NEA_pl_masse': 'a',
    'NEA_pl_rade': 'b',
    #"NEA_pl_sma": 'c',
    #'NEA_pl_period': 'd',
    "NEA_pl_sma": 'd', # [11/03/2026]
    'NEA_pl_period': 'c', # [11/03/2026]
    "NEA_pl_e": "e",
    "NEA_pl_i": "f",
}

# Calculate optimal number of bins using Freedman-Diaconis rule
def freedman_diaconis_bins(data):
    q25, q75 = np.percentile(data, [25, 75])
    iqr = q75 - q25
    n = len(data)
    h = 2 * iqr / (n ** (1/3))
    bins = int((np.max(data) - np.min(data)) / h)
    return max(min(bins, 50), 5)  # Limit between 5 and 50 bins
        
# Calculate optimal number of bins using Scott's rule
def scott_bins(data):
    std_dev = np.std(data)
    n = len(data)
    h = 3.5 * std_dev / (n ** (1/3))
    bins = int((np.max(data) - np.min(data)) / h)
    return max(min(bins, 50), 5)


def run_mc_simulations(df, col, class_col="class", inc_amb=True, n_mc=1000, alpha=0.05, log10=False, verbose=False, show=True, save_dir=None, data_date='2025_01_23_v2', sf=3):
    """
    Run Monte Carlo simulations to calculate energy distance statistics and plot the results.
    :param df: Dataframe
    :param col: Column name
    :param class_col: Class column name
    :param n_mc: Number of simulations
    :param alpha: Significance level
    :param log10: If True, convert x-axis values to log10 space
    :param verbose: If True, print the results
    :param plot: If True, plot the results
    :param show: If True, show the plot
    :param save_dir: Directory to save the plot (None for no save)
    :param data_date: Date string for the data version
    :return: Dictionary with energy distance statistics
    Do you also want to return the figure and axes?
    """

    if log10:
        drop_idx = df[ df[col] - df[f"{col}err2"] <= 0 ].index
        if len(drop_idx) > 0:
            print(f"Warning: {len(drop_idx)} values +/- errors are <= 0. Dropping these values.")
            df = df.drop(drop_idx)
            df.reset_index(drop=True, inplace=True)
    
    # Create the subsamples
    x, y, x_errs1, x_errs2, y_errs1, y_errs2 = get_subsamples(df, col, class_col=class_col)

    # Run the Monte Carlo simulations
    x_perturbed_cdfs, y_perturbed_cdfs, e_observed, e_null, x_perturbed, y_perturbed = mc_simulation(df, col, class_col=class_col, n=n_mc, log10=log10, verbose=verbose)
    # e_observed is now e_pert # [26/06/2025]

    # Energy distance results
    if log10:
        stats = ed_stats(np.log10(x), np.log10(y), e_observed, e_null, verbose=verbose)
        # e_observed is now e_pert # [26/06/2025]
    else:
        stats = ed_stats(x, y, e_observed, e_null, verbose=verbose)

    if show or save_dir is not None:
        e_obs_str = r'$\varepsilon_{\rm obs}$'
        e_pert_str = r'$\varepsilon_{\rm pert}$'
        e_null_str = r'$\varepsilon_{\rm null}$'
        p_obs_str = r'$p_{\rm obs}$'
        p_pert_str = r'$p_{\rm pert}$'
        stand_e_str = r'$\varepsilon_{\rm sdev}$'

        print('p-obs:', stats['p_obs'])
        print('p-pert:', stats['p_pert'])
        print('Standardised energy distance:', stats['e_obs_stand'])

        h = [Size.Fixed(1.0), Size.Fixed(3.)]
        v = [Size.Fixed(0.7), Size.Fixed(3.)]

        # Histogram of the observed (perturbed) energy distance, lines for the mean and the observed energy distance
        fig1 = plt.figure(figsize = (figsize_x, figsize_y), dpi=300)#, tight_layout=True) # tight_layout does not work on Dell laptop (slightly different env?) [08/04/2026]
        divider1 = Divider(fig1, (0, 0, 1, 1), h, v, aspect=False)
        ax1 = fig1.add_axes(divider1.get_position(),
                  axes_locator=divider1.new_locator(nx=1, ny=1))
        plt.hist(x=e_observed, bins=30, color='b', label=e_pert_str, alpha=0.6)
        plt.axvline(stats['e_obs'], color='k', label=e_obs_str)
        plt.legend(); plt.xlabel(r"Energy distance, $\varepsilon$"); plt.ylabel("Frequency")
        # Annotate with error amplification
        plt.annotate(f"Error \namplification: \n{stats['error_amp']:.2%}", xy=(0.05, 0.98), xycoords='axes fraction', ha='left', va='top', fontsize=10)
        plt.gca().ticklabel_format(axis='y', style='sci', scilimits=(0,4), useMathText=True)
        if save_dir is not None:
            plt.savefig(path.join(save_dir, f"energy_distance_observed_{col}_inc_amb_{inc_amb}_{data_date}.png"), dpi=300, bbox_inches='tight')
            pickle.dump(fig1, open(path.join(save_dir, f"energy_distance_observed_{col}_inc_amb_{inc_amb}_{data_date}.pickle"), 'wb'))
        if show:
            plt.show()
        plt.close(fig1)

        # Histogram of the null (perturbed pooled) energy distance, lines for the mean null and the observed (perturbed) energy distances
        fig2 = plt.figure(figsize = (figsize_x, figsize_y), dpi=300)#, tight_layout=True)
        divider2 = Divider(fig2, (0, 0, 1, 1), h, v, aspect=False)
        ax2 = fig2.add_axes(divider2.get_position(),
                  axes_locator=divider2.new_locator(nx=1, ny=1))        
        plt.hist(e_null, bins=30, color='g', label=e_null_str, alpha=0.7, density=True)
        #plt.axvline(stats['e_null_mean'], color='g', label=f"Mean Null", linestyle='--')
        #plt.axvline(stats['e_original'], color='r', label=f"Original", linestyle='dotted')
        plt.axvline(stats['e_obs'], color='b', label=e_obs_str)
        plt.legend(); plt.xlabel(r"Energy distance, $\varepsilon$"); plt.ylabel("Probability density")
        #plt.gca().ticklabel_format(axis='y', style='sci', scilimits=(0,4), useMathText=False)
        if save_dir is not None:
            plt.savefig(path.join(save_dir, f"energy_distance_null_{col}_inc_amb_{inc_amb}_{data_date}.png"), dpi=300, bbox_inches='tight')
            pickle.dump(fig2, open(path.join(save_dir, f"energy_distance_null_{col}_inc_amb_{inc_amb}_{data_date}.pickle"), 'wb'))
            print(f"Pickled null distribution figure saved to {path.join(save_dir, f'energy_distance_null_{col}_inc_amb_{inc_amb}_{data_date}.pickle')}")
        if show:
            plt.show()
        plt.close(fig2)

        ### Plot the CDFs with confidence bands
        # Create a common grid for the CDFs
        grid = common_grid(x, y, x_errs1, x_errs2, y_errs1, y_errs2, log10=log10, N=500)
        #grid = common_grid_from_df(df, col, class_col=class_col, log10=log10, N=500) # This function does not work [29/04/2025]
        
        # Calculate the confidence bands for the CDFs
        x_lower, x_upper = cdf_confidence_bands(x_perturbed_cdfs, grid, alpha=alpha)
        y_lower, y_upper = cdf_confidence_bands(y_perturbed_cdfs, grid, alpha=alpha)
        
        # TODO: consider saving the confidence bands

        # Initialise the figure
        fig3 = plt.figure(figsize=(figsize_x, figsize_y), dpi=300)#, tight_layout=True)
        divider3 = Divider(fig3, (0, 0, 1, 1), h, v, aspect=False)
        ax3 = fig3.add_axes(divider3.get_position(),
                  axes_locator=divider3.new_locator(nx=1, ny=1))

        # Plot confidence bands
        plt.fill_between(grid, x_lower, x_upper, color='#4589ff', label=f'Low {1-alpha:.0%} MC Band', alpha=0.5) # Blue 50
        plt.fill_between(grid, y_lower, y_upper, color='#ff8389', label=f'High {1-alpha:.0%} MC Band', alpha=0.5) # Red 40
        # Confidence bands show whether observed CDF differences exceed error-induced variability.

        # Plot only every 1500th perturbed CDF for clarity:
        for ecdf in x_perturbed_cdfs[::1500]:
            plt.step(ecdf.x, ecdf.y, color='#00539a', linewidth=0.1) # Cyan 70
        for ecdf in y_perturbed_cdfs[::1500]:
            plt.step(ecdf.x, ecdf.y, color='#d02670', linewidth=0.1) # Magenta 60

        # Compute original ECDFs
        if log10:
            x_ecdf = ECDF(np.log10(x)) # This will be in log10 if log10 is True
            y_ecdf = ECDF(np.log10(y))
        else:
            x_ecdf = ECDF(x)
            y_ecdf = ECDF(y)

        # Plot original CDFs  
        plt.step(x_ecdf.x, x_ecdf.y, label='Low PSD', color='#061727', linewidth=1.9, linestyle='-') # Cyan 100
        plt.step(y_ecdf.x, y_ecdf.y, label='High PSD', color='#740937', linewidth=1.9, linestyle='-')  # Magenta 80

        xlabels = xlabels_log10 if log10 else xlabels_non_log

        # Format axes labels
        plt.xlabel(xlabels[col])
        #if col == "NEA_pl_masse" or col == "NEA_pl_sma" or col == "NEA_st_age":
        #    plt.ylabel("Cumulative probability")
        if col == "NEA_pl_masse" or col == "NEA_pl_period" or col == "NEA_st_age":
            plt.ylabel("Cumulative probability")
        else:
            plt.ylabel("")

        #Axes limits
        #plt.xlim(axes_lims[col][0], axes_lims[col][1])
        plt.ylim(0, 1.02)
        plt.xlim(np.min(grid), np.max(grid)) # Set x-limits to the grid limits


        # Add legend
        #if col == "NEA_pl_masse":
        #    plt.legend(loc='upper left') # changed from lower right [10/07/2025]
        
        # Annotate with the number of planets in each subsample, bottom right [05/09/2025]
        if col == "NEA_pl_masse":
            plt.text(0.98, 0.10, r"$N_{\rm low} = $" + f"{len(x)}", transform=plt.gca().transAxes, ha='right', va='bottom', color='#061727', fontsize=14)
            plt.text(0.98, 0.02, r"$N_{\rm high} = $" + f"{len(y)}", transform=plt.gca().transAxes, ha='right', va='bottom', color='#740937', fontsize=14)
        else:
            plt.text(0.98, 0.10, f"{len(x)}", transform=plt.gca().transAxes, ha='right', va='bottom', color='#061727', fontsize=14)
            plt.text(0.98, 0.02, f"{len(y)}", transform=plt.gca().transAxes, ha='right', va='bottom', color='#740937', fontsize=14)

        # If the p-values are very very small, report them as p < 0.001
        p_obs_str = f"{p_obs_str} < 0.001" if stats['p_obs'] < 0.001 else f"{p_obs_str} = {stats['p_obs']:.{sf}f}"
        p_pert_str = f"{p_pert_str} < 0.001" if stats['p_pert'] < 0.001 else f"{p_pert_str} = {stats['p_pert']:.{sf}f}"

        # Annotate with p_obs, p_pert, E_obs_stand (E_sdev), top left [05/09/2025]
        plt.text(
            0.02, 0.98,
            f"{p_obs_str}\n"
            f"{p_pert_str}\n"
            #f"{p_obs_str} = {stats['p_obs']:.{sf}f}\n" # .5f for high r, otherwise, .3f [09/07/2025]
            #f"{p_pert_str} = {stats['p_pert']:.{sf}f}\n" # .5f for high r, otherwise, .3f [09/07/2025]
            f"{stand_e_str} = {stats['e_obs_stand']:.3f}\n",
            transform=plt.gca().transAxes,
            ha='left', va='top',
        )
        # Using .format could help make the numbers align [05/09/2025]
        #plt.text(
        #    0.02, 0.98,
        #    "{} = {:.3f}\n{} = {:.3f}\n{} = {:.3f}\n".format(
        #        p_obs_str, stats['p_obs'],
        #        p_pert_str, stats['p_pert'],
        #        stand_ed_str, stats['e_obs_stand']
        #    ),
        if save_dir is not None:
            plt.savefig(path.join(save_dir, f"{col}_cdf_mc_inc_amb_{inc_amb}_{data_date}.png"), dpi=300, bbox_inches='tight')
            pickle.dump(fig3, open(path.join(save_dir, f"{col}_cdf_mc_inc_amb_{inc_amb}_{data_date}.pickle"), 'wb'))

        if show:
            plt.show()
        plt.close(fig3)



        ##################
        #### 1D histogram DS suggestion
        ### Plot a 1D histogram with confidence bands


        # Calculate number of bins based on combined data
        combined_data = np.concatenate((x, y))
        if log10:
            combined_data = np.log10(combined_data)
        #hist_N = freedman_diaconis_bins(combined_data)
        hist_N = scott_bins(combined_data)

        # Create bins and centers
        bin_edges = np.linspace(np.min(combined_data), np.max(combined_data), hist_N + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        # Get confidence bands and sample histograms
        x_lower_hist, x_upper_hist, x_hists_sample = hist_confidence_bands(
            x_perturbed, bin_edges, alpha=alpha, return_hist=1500
        )
        y_lower_hist, y_upper_hist, y_hists_sample = hist_confidence_bands(
            y_perturbed, bin_edges, alpha=alpha, return_hist=1500
        )

        # Create step versions of the confidence bands
        def make_step(bin_edges, values):
            """Create step-compatible arrays for confidence bands"""
            step_bin_edges = np.repeat(bin_edges, 2)[1:-1]  # Repeat each edge (except first and last)
            step_values = np.repeat(values, 2)  # Repeat each value
            return step_bin_edges, step_values

        # Create step versions for plotting
        x_step_edges, x_step_lower = make_step(bin_edges, x_lower_hist)
        x_step_edges, x_step_upper = make_step(bin_edges, x_upper_hist)
        y_step_edges, y_step_lower = make_step(bin_edges, y_lower_hist)
        y_step_edges, y_step_upper = make_step(bin_edges, y_upper_hist)

        # Initialize figure
        fig4 = plt.figure(figsize=(figsize_x, figsize_y), dpi=300)#, tight_layout=True)
        divider4 = Divider(fig4, (0, 0, 1, 1), h, v, aspect=False)
        ax4 = fig4.add_axes(divider4.get_position(),
                  axes_locator=divider4.new_locator(nx=1, ny=1))

        # Plot confidence bands as step functions
        plt.fill_between(
            x_step_edges, x_step_lower, x_step_upper,
            color='#4589ff', label=f'Low {1-alpha:.0%} MC Band', 
            alpha=0.3, step='pre'
        )
        plt.fill_between(
            y_step_edges, y_step_lower, y_step_upper,
            color='#ff8389', label=f'High {1-alpha:.0%} MC Band',
            alpha=0.3, step='pre'
        )

        # Plot sample perturbed histograms (as before)
        # Original, but I have changed where='mid' to where='pre' [05/09/2025]
        #for hist in x_hists_sample:
        #    plt.step(
        #        bin_centers, hist, 
        #        color='#00539a', linewidth=0.2, alpha=0.5, where='mid'
        #    )
        #for hist in y_hists_sample:
        #    plt.step(
        #        bin_centers, hist, 
        #        color='#d02670', linewidth=0.2, alpha=0.5, where='mid'
        #    )

        # Perturbed distributions new version [16/09/2025]
        for hist in x_hists_sample:
            plt.step(
                bin_edges[:-1], hist, 
                color='#00539a', linewidth=0.2, alpha=0.5, where='post'
            )
        for hist in y_hists_sample:
            plt.step(
                bin_edges[:-1], hist, 
                color='#d02670', linewidth=0.2, alpha=0.5, where='post'
            )

        # Compute and plot original histograms (as before)
        if log10:
            x_hist, _ = np.histogram(np.log10(x), bins=bin_edges, density=True)
            y_hist, _ = np.histogram(np.log10(y), bins=bin_edges, density=True)
        else:
            x_hist, _ = np.histogram(x, bins=bin_edges, density=True)
            y_hist, _ = np.histogram(y, bins=bin_edges, density=True)

        # If switching from 'mid' to 'pre' does not work, you can try the following [05/09/2025]
        x_step_edges, x_hist_step = make_step(bin_edges, x_hist) # [05/09/2025]
        y_step_edges, y_hist_step = make_step(bin_edges, y_hist) # [05/09/2025]

        plt.step( # [05/09/2025]
            x_step_edges, x_hist_step, 
            label='Low PSD', color='#061727', linewidth=1.9, where='pre'
        )
        plt.step(
            y_step_edges, y_hist_step, 
            label='High PSD', color='#740937', linewidth=1.9, where='pre'
        )

        # Original, but I have changed where='mid' to where='pre' [05/09/2025]
        # TODO: Shouldn't I switch from bin_centers to bin_edges here as well? [05/09/2025] Try it if it still looks crap
        #plt.step(
        #    bin_centers, x_hist, 
        #    label='Low PSD', color='#061727', linewidth=1.9, where='pre'
        #)
        #plt.step(
        #    bin_centers, y_hist, 
        #    label='High PSD', color='#740937', linewidth=1.9, where='pre'
        #)

        # Rest of your formatting code remains the same...
        plt.xlabel(xlabels[col])
        #if col == "NEA_pl_masse" or col == "NEA_pl_sma" or col == "NEA_st_age":
        #    plt.ylabel("Probability density") # [24/10/2025]
        if col == "NEA_pl_masse" or col == "NEA_pl_period" or col == "NEA_st_age":
            plt.ylabel("Probability density") # [11/03/2026]
        else:
            plt.ylabel("")
        plt.ylim(bottom=0)
        plt.xlim(np.nanmin(bin_edges), np.nanmax(bin_edges))

        # Annotate with the number of planets in each subsample, bottom right [05/09/2025]
        if col == "NEA_pl_masse":
            plt.text(0.02, 0.98, r"$N_{\rm low} = $" + f"{len(x)}", transform=plt.gca().transAxes, ha='left', va='top', color='#061727', fontsize=14)
            plt.text(0.02, 0.90, r"$N_{\rm high} = $" + f"{len(y)}", transform=plt.gca().transAxes, ha='left', va='top', color='#740937', fontsize=14)
            # Moved from lower right to upper left on 17/02/2026
        else:
            plt.text(0.98, 0.98, f"{len(x)}", transform=plt.gca().transAxes, ha='right', va='top', color='#061727', fontsize=14)
            plt.text(0.98, 0.90, f"{len(y)}", transform=plt.gca().transAxes, ha='right', va='top', color='#740937', fontsize=14)

        if save_dir is not None:
            plt.savefig(path.join(save_dir, f"{col}_hist_mc_inc_amb_{inc_amb}_{data_date}.png"), dpi=300, bbox_inches='tight')
            pickle.dump(fig4, open(path.join(save_dir, f"{col}_hist_mc_inc_amb_{inc_amb}_{data_date}.pickle"), 'wb'))
        if show:
            plt.show()
        plt.close(fig4)

    return stats




    

