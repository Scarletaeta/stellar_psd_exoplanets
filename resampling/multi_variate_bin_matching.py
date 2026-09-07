### Subsampling functions

# Import dependencies:
import numpy as np
import random
from plotting.histogram_functions import get_bin_width, get_nbins, get_bin_edges
from plotting.stats_analysis import stats_tests_all_properties


### Step 1: Define the bins and counts

def get_bins_and_counts(param, df, low_psd_loc, amb_psd_loc, high_psd_loc, bin_width=None, verbose=False): # [13/03/2025]

    low_subsample_param = df.loc[low_psd_loc, param]#.dropna() # Dropna added on [13/03/2025]
    amb_subsample_param = df.loc[amb_psd_loc, param]#.dropna()
    high_subsample_param = df.loc[high_psd_loc, param]#.dropna()

    # Get the bin width:
    if bin_width is None:
        
        #if param == 'log_NEA_st_age' or param == 'NEA_st_age': # [09/04/2026]
        #    age1 = df['NEA_st_age'] + df['NEA_st_ageerr1'] # +ve (or NaN)
        #    age2 = df['NEA_st_age'] + df['NEA_st_ageerr2'] # -ve (or NaN)
        #    age_diff = age1 - age2
        #    if param == 'log_NEA_st_age':
        #        log_age_diff = np.log10(age1) - np.log10(age2)
        #        bin_width = np.nanmedian(log_age_diff) 
        #    elif param == 'NEA_st_age':
        #        age_diff = age1 - age2
        #        bin_width = np.nanmedian(age_diff)
        #    else:
        #        raise ValueError(f"Invalid parameter for age bin width calculation, {param}.")
        
        #else:
        bin_width = get_bin_width(param, df, method='residuals', verbose=verbose) # [24/03/2025]

    # Create the bin edges from the min and max values, and bin widths:
    nbins = get_nbins(param, df, low_psd_loc, amb_psd_loc, high_psd_loc, bin_width) # [14/03/2025]

    # Get the bin edges from the number of bins (could instead set bin_type='bin_width' and use bins=bin_width):
    bin_edges = get_bin_edges(param, df, low_psd_loc, amb_psd_loc, high_psd_loc, bins=nbins, bin_type='nbins', verbose=False) # [14/03/2025]

    # Get the counts for each bin:
    low_psd_bin_counts = np.histogram( low_subsample_param, bins=bin_edges, density=False )[0] # [07/03/2025]
    amb_psd_bin_counts = np.histogram( amb_subsample_param, bins=bin_edges, density=False )[0]
    high_psd_bin_counts = np.histogram( high_subsample_param, bins=bin_edges, density=False )[0]

    if verbose:
        #print("bin_edges:\n", bin_edges)
        print(f"nbins for {param}: {nbins}")
        print("len(low_psd_bin_counts):", len(low_psd_bin_counts))
        print("len(amb_psd_bin_counts):", len(amb_psd_bin_counts))
        print("len(high_psd_bin_counts):", len(high_psd_bin_counts))

    return low_psd_bin_counts, amb_psd_bin_counts, high_psd_bin_counts, bin_edges



### Step 2: For each bin, check which subsample has the fewest counts:

def get_lowest_bin_counts(low_psd_bin_counts, amb_psd_bin_counts, high_psd_bin_counts, verbose=False):

    # Verify that the bin count arrays are the same size:
    if len(low_psd_bin_counts) != len(high_psd_bin_counts) != len(amb_psd_bin_counts):
        raise ValueError("Bin count arrays must have the same size.")

    # Initialise empty array for storing the minimum counts for each bin:
    bin_counts_min = []

    # Loop over the number of bins, and find the minimum counts for each bin:
    for i in range(len(low_psd_bin_counts)): # len() is max(index)+1, so, this is fine [13/03/2025]
        bin_counts_min.append( np.nanmin( [ low_psd_bin_counts[i], amb_psd_bin_counts[i], high_psd_bin_counts[i] ])  )
    
    if verbose:
        print("bin_counts_min:\n", bin_counts_min)

    return bin_counts_min



### Step 3: Resample the bins

def resample_bins(param, subsample, bin_edges, bin_counts, verbose=False):

    """
    subsample: df.loc[low_psd_low] or df.loc[high_psd_loc]
    bin_counts: The desired counts per bin for the resampled subsample. Resampled bin counts.
    """

    # Get the parameter values for the subsample:
    subsample_param = subsample[param]#.dropna() # dropna added on [13/03/2025]

    # Initialise empty array for storing the indicies of resampled data: 
    resample_indices = []
    
    # Loop over the number of bins:
    #for i in range(len(bin_counts)-1): # [13/03/2025] range goes from 0 to len()-1-1 = 0 to max(index) - 1
    for i in range(len(bin_counts)): # including the last bin [06/04/2026]

        if verbose:
            print("bin number:", i)

        # Indices of the subsample in the bin range:
        #if i == len(bin_counts)-2: # [13/03/2025]
        if i == len(bin_counts)-1: # The last bin? [06/04/2026]
            subsample_bin_idx = list( subsample[ (subsample_param >= bin_edges[i]) & (subsample_param <= bin_edges[i+1])  ].index )
        else:
            subsample_bin_idx = list( subsample[ (subsample_param >= bin_edges[i]) & (subsample_param < bin_edges[i+1])  ].index )

        if verbose:
            print("subsample_bin_idx:\n", subsample_bin_idx)
            print("len(subsample_bin_idx):\n", len(subsample_bin_idx))

        # If the number of counts in the bin is more than the desired number of counts, resample N = bin_counts indices from the subsample in the bin:
        if len(subsample_bin_idx) > bin_counts[i]:
            
            resample_bin_idx = random.sample(subsample_bin_idx, bin_counts[i])
            resample_indices.extend(resample_bin_idx)
            if verbose:
                print("resample_bin_idx:\n", resample_bin_idx)
                print("len(resample_bin_idx):", len(resample_bin_idx))
        
        # If not, no need to resample, so use the same indices as before:
        elif len(subsample_bin_idx) <= bin_counts[i]:    
            resample_indices.extend(subsample_bin_idx)
            if verbose:
                print("Original indices retained:", subsample_bin_idx)
                print("Original indices retained, len:", len(subsample_bin_idx))
        
        else:
            raise ValueError("Something went wrong with the bin counts.")

    return resample_indices



### Step 4: Collate the functions for a single control

def apply_control(param, df, low_psd_loc, amb_psd_loc, high_psd_loc, bin_widths=None, verbose=False, check_params=None):

    if bin_widths is not None: # 24/03/2025
        bin_width = bin_widths[param]
    else:
        bin_width = get_bin_width(param, df, method='residuals', verbose=verbose) # [24/03/2025]

    # Get the bins and counts for the low and high PSD subsamples:
    low_psd_bin_counts, amb_psd_bin_counts, high_psd_bin_counts, bin_edges = get_bins_and_counts(param, df, low_psd_loc, amb_psd_loc, high_psd_loc, bin_width, verbose=verbose)

    # Get the minimum bin counts and the class that has the minimum bin counts:
    bin_counts_min = get_lowest_bin_counts(low_psd_bin_counts, amb_psd_bin_counts, high_psd_bin_counts)

    # Resample the bins:
    low_psd_resample_idx = resample_bins(param, df.loc[low_psd_loc], bin_edges, bin_counts_min, verbose=verbose)
    amb_psd_resample_idx = resample_bins(param, df.loc[amb_psd_loc], bin_edges, bin_counts_min, verbose=verbose)
    high_psd_resample_idx = resample_bins(param, df.loc[high_psd_loc], bin_edges, bin_counts_min, verbose=verbose)

    # Statistical results:
    stats = stats_tests_all_properties(df, low_psd_resample_idx, amb_psd_resample_idx, high_psd_resample_idx, params=check_params)

    if verbose:
        print(stats)

    return low_psd_resample_idx, amb_psd_resample_idx, high_psd_resample_idx, stats



### Step 5: Collate results after applying multiple controls
# Not used in analysis [17/06/2025]
def collate_results(low_psd_resample_idx, amb_psd_resample_idx, high_psd_resample_idx, stats, params=None ):

    # Compile results into a dictionary:
    headings = ["ks_p_val", "ad_p_val"]
    new_headings = ["ks", "ad"]
    if params==None:
        params = ["st_logg", "st_mh", "log_st_mass", "log_st_teff", "log_st_lum", "log_distance", "NEA_st_age"] # "NEA_st_feh", 
    
    results = {}

    for p in params:
        for i in range(len(headings)):
            key_name = f"{p}_{new_headings[i]}"
            results[key_name] = stats.loc[headings[i], p]
    
    weights = {
        "st_logg_ad": 1,
        "st_mh_ad": 1,
        "NEA_st_feh_ad": 1,
        "log_st_mass_ad": 1,
        "log_st_teff_ad": 1,
        "log_st_lum_ad": 1,
        "log_distance_ad": 1,
        "NEA_st_age": 1,
        }

    results["collated_ks"] = sum([results[key] * weights[key] for key in results if key in weights])
    results["collated_ad"] = sum([results[key] * weights[key] for key in results if key in weights])

    results["no_low"] = len(low_psd_resample_idx)
    results["no_amb"] = len(amb_psd_resample_idx)
    results["no_high"] = len(high_psd_resample_idx)
    
    results["low_idx"] = low_psd_resample_idx
    results["amb_idx"] = amb_psd_resample_idx
    results["high_idx"] = high_psd_resample_idx
    
    return results


def collate_pl_results(df, low_psd_resample_idx, amb_psd_resample_idx, high_psd_resample_idx ):

    # Compile results into a dictionary:
    headings = ["ks_p_val", "ad_p_val"]
    new_headings = ["ks", "ad"]
    params = ['log_NEA_pl_rade', 'log_NEA_pl_masse', 'log_NEA_pl_period', 'log_NEA_pl_sma', 'NEA_pl_e', 'NEA_pl_trueobliq']
    
    results = {}

    # Statistical results:
    stats = stats_tests_all_properties(df, low_psd_resample_idx, amb_psd_resample_idx, high_psd_resample_idx, type='planet', params=params)

    for p in params:
        for i in range(len(headings)):
            key_name = f"{p}_{new_headings[i]}"
            results[key_name] = stats.loc[headings[i], p]
    
    # Weights as 1 for each param
    weights = {f"{p}_{new_headings[i]}": 1 for p in params for i in range(len(headings))}

    results["collated_ks"] = sum([results[key] * weights[key] for key in results if key in weights])
    results["collated_ad"] = sum([results[key] * weights[key] for key in results if key in weights])

    results["no_low"] = len(low_psd_resample_idx)
    results["no_amb"] = len(amb_psd_resample_idx)
    results["no_high"] = len(high_psd_resample_idx)
    
    results["low_idx"] = low_psd_resample_idx
    results["amb_idx"] = amb_psd_resample_idx
    results["high_idx"] = high_psd_resample_idx
    
    return results