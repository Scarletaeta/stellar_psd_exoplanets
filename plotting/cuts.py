# TODO: I probably only use separate_psds_v2 now, so can delete st_param_cuts and separate_psds [12/12/2025]

import numpy as np
import pandas as pd
pd.options.mode.use_inf_as_na = True

from scipy.stats import ks_2samp as ks
from scipy.stats import anderson_ksamp as ad
from math import sqrt

from preprocessing.analyse_errs import ratio_err, err_x_div_x_plus_y
from plotting.stats_analysis import check_p_val

# Function for finding intersection between the cut masses and ages:
#def st_param_cuts(masses, ages, mass_min, mass_max, age_min, age_max):
#    loc_st_mass_cut = np.where( np.isfinite(masses) & (masses >= mass_min) & (masses <= mass_max) )[0]
#    loc_st_age_cut = np.where( np.isfinite(ages) & (ages >= age_min) & (ages <= age_max) )[0]
#    loc_cut = np.intersect1d(loc_st_mass_cut, loc_st_age_cut)
#    return loc_cut

# New version: 
# takes the bounds input as a 1 x 4 array
#def st_param_cuts(masses, ages, bounds):
#    """
#    Inputs:
#    masses: 1D array of stellar masses
#    ages: 1D array for stellar ages
#    bounds: 1 x 4 array [mass_min, mass_max, age_min, age_max]
#    """
#    mass_min = bounds[0]
#    mass_max = bounds[1]
#    age_min = bounds[2]
#    age_max = bounds[3]

#    loc_st_mass_cut = np.where( np.isfinite(masses) & (masses >= mass_min) & (masses <= mass_max) )[0]
#    print("loc_st_mass_cut:\n", loc_st_mass_cut)
#    loc_st_age_cut = np.where( np.isfinite(ages) & (ages >= age_min) & (ages <= age_max) )[0]
#    print("\nloc_st_age_cut:\n", loc_st_age_cut)
#    cut_loc = np.intersect1d(loc_st_mass_cut, loc_st_age_cut)
    #("\ncut_loc:\n", cut_loc)
    #masses_cut = masses[cut_loc]
    #ages_cut = ages[cut_loc]
    #print("\nmasses_cut:\n", masses_cut)
    #print("\nages_cut:\n", ages_cut)
#    return cut_loc


# Function to separate the data into finite, low, amb, and high PSDs:
#def separate_psds(df, verbose=False):
#    """
#    Input:
#    df: pandas dataframe
#    verbose: boolean, default False
#    Output:
#    cuts: dictionary of the cuts
#    """

#    finite_GDR3_psd_loc = np.where( df['GDR3_class_6d'].notna() & (df["GDR3_p_null"] < 0.05) )[0]
#    low_GDR3_psd_loc = np.where( df['GDR3_class_6d'].notna() & (df["GDR3_class_6d"] == 0.) & (df["GDR3_p_null"] < 0.05) )[0]
#    amb_GDR3_psd_loc = np.where( df['GDR3_class_6d'].notna() & (df["GDR3_class_6d"] == 1.) & (df["GDR3_p_null"] < 0.05) )[0]
#    high_GDR3_psd_loc = np.where( df['GDR3_class_6d'].notna() & (df["GDR3_class_6d"] == 2.) & (df["GDR3_p_null"] < 0.05) )[0]

#    length = len(df)
#    no_finite_GDR3_psd = len(finite_GDR3_psd_loc)
#    no_low_GDR3_psd = len(low_GDR3_psd_loc)
#    no_amb_GDR3_psd = len(amb_GDR3_psd_loc)
#    no_high_GDR3_psd = len(high_GDR3_psd_loc)

#    GDR3_cuts = {'finite_GDR3_psd_loc': finite_GDR3_psd_loc, 
#                    'low_GDR3_psd_loc': low_GDR3_psd_loc,
#                    'amb_GDR3_psd_loc': amb_GDR3_psd_loc,
#                    'high_GDR3_psd_loc': high_GDR3_psd_loc}

#    GDR3_results_dict = {'length': length,
#                    'no_finite_psd': no_finite_GDR3_psd,
#                    'no_low_psd': no_low_GDR3_psd,
#                    'no_amb_psd': no_amb_GDR3_psd,
#                    'no_high_psd': no_high_GDR3_psd}
        
#    GDR3_results_df = pd.DataFrame.from_dict(GDR3_results_dict, orient='index', columns=['GDR3'])


    # NB: the GDR2 table doesn't have p_null listed in it rip
#    finite_GDR2_psd_loc = np.where( df['GDR2_class_6d'].notna() )[0]
#    low_GDR2_psd_loc = np.where( df['GDR2_class_6d'].notna() & (df["GDR2_class_6d"] == 0.) )[0]
#    amb_GDR2_psd_loc = np.where( df['GDR2_class_6d'].notna() & (df["GDR2_class_6d"] == 1.) )[0]
#    high_GDR2_psd_loc = np.where( df['GDR2_class_6d'].notna() & (df["GDR2_class_6d"] == 2.) )[0]

#    length = len(df)
#    no_finite_GDR2_psd = len(finite_GDR2_psd_loc)
#    no_low_GDR2_psd = len(low_GDR2_psd_loc)
#    no_amb_GDR2_psd = len(amb_GDR2_psd_loc)
#    no_high_GDR2_psd = len(high_GDR2_psd_loc)

#    GDR2_cuts = {'finite_GDR2_psd_loc': finite_GDR2_psd_loc,
#                    'low_GDR2_psd_loc': low_GDR2_psd_loc,
#                    'amb_GDR2_psd_loc': amb_GDR2_psd_loc,
#                    'high_GDR2_psd_loc': high_GDR2_psd_loc}

#    GDR2_results_dict = {'length': length,
#                    'no_finite_psd': no_finite_GDR2_psd,
#                    'no_low_psd': no_low_GDR2_psd,
#                    'no_amb_psd': no_amb_GDR2_psd,
#                    'no_high_psd': no_high_GDR2_psd}
        
#    GDR2_results_df = pd.DataFrame.from_dict(GDR2_results_dict, orient='index', columns=['GDR2'])


#    cuts = {**GDR3_cuts, **GDR2_cuts}
#    results = pd.concat([GDR3_results_df, GDR2_results_df], axis=1)
#    if verbose==True:
#        print("Results:\n", results)
#    return cuts, results



# Function to separate the data into finite, low, amb, and high PSDs:
def separate_psds_v2(df, verbose=False, exclude_amb=False, exclude_outliers=False, class_col='combined_class'):
    """
    Input:
    df: pandas dataframe
    verbose: boolean, default False
    Output:
    cuts: dictionary of the cuts
    """
    
    finite_psd_loc = np.where( df[class_col].notna() )[0]
    
    #if exclude_amb:
    #    low_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 0) )[0]
    #    amb_psd_loc = np.where( df[class_col].notna() & ( (df[class_col] == 1) | (df[class_col] == 2) | (df[class_col] == 3) ) )[0]
    #    high_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 4) )[0]
    #else:
    #    low_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 0) | (df[class_col] == 1) )[0]
    #    amb_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 2) )[0]
    #    high_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 3) | (df[class_col] == 4) )[0]

    low_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 0) )[0]
    #amb_psd_loc = np.where( df[class_col].notna() & ( (df[class_col] == 1) | (df[class_col] == 2) | (df[class_col] == 3) ) )[0]
    amb_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 2) )[0] # [27/03/2024]
    high_psd_loc = np.where( df[class_col].notna() & (df[class_col] == 4) )[0]

    if exclude_outliers:
        non_outliers = np.where( df['three_sig_flag'] )[0]
        low_psd_loc = np.intersect1d(low_psd_loc, non_outliers)
        amb_psd_loc = np.intersect1d(amb_psd_loc, non_outliers)
        high_psd_loc = np.intersect1d(high_psd_loc, non_outliers)
        finite_psd_loc = np.intersect1d(finite_psd_loc, non_outliers)

    length = len(df)
    no_finite_psd = len(finite_psd_loc)
    no_low_psd = len(low_psd_loc)
    no_amb_psd = len(amb_psd_loc)
    no_high_psd = len(high_psd_loc)

    cuts = {'finite_psd_loc': finite_psd_loc, 
                    'low_psd_loc': low_psd_loc,
                    'amb_psd_loc': amb_psd_loc,
                    'high_psd_loc': high_psd_loc}

    results_dict = {'length': length,
                    'no_finite_psd': no_finite_psd,
                    'no_low_psd': no_low_psd,
                    'no_amb_psd': no_amb_psd,
                    'no_high_psd': no_high_psd}
        
    results_df = pd.DataFrame.from_dict(results_dict, orient='index', columns=['no.'])


    if verbose==True:
        print("Results:\n", results_df)
    
    return cuts, results_df