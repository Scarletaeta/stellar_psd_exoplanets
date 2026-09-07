import numpy as np
import pandas as pd
pd.options.mode.use_inf_as_na = True
from scipy.stats import ks_2samp as ks
from scipy.stats import anderson_ksamp as ad
from scipy import stats
from math import sqrt
import warnings

from preprocessing.analyse_errs import err_x_div_x_plus_y, ratio_err

# General results for a data frame, for a given parameter:
def general_results(df, param):
    """
    Returns a df of the length, number of non-nan values, min, max, mean, and median of the given parameter.
    Input:
        df: pandas dataframe
        param: string
    Output:
        results_df: pandas dataframe
    """
    # Verify that param is a string:
    if not isinstance(param, str):
        raise ValueError("param must be a string")
    
    length = len(df[param])
    no_na = len(np.where(df[param].isnull())[0])
    no_not_na = len(df[param].dropna())
    min_val = df[param].min(skipna=True)
    max_val = df[param].max(skipna=True)
    mean = df[param].mean(skipna=True)
    std = df[param].std(skipna=True)
    err = std / sqrt(no_not_na)
    median = df[param].median(skipna=True)

    results = {'length': length,
                'no_na': no_na,
                'no_not_na': no_not_na,
                'min': min_val,
                'max': max_val,
                'mean': mean,
                'median': median,
                'std': std,
                'err': err}

    results_df = pd.DataFrame.from_dict(results, orient='index', columns=[param])
    
    return results_df


def above_below(df, value=0., print_above=False):
    """
    Returns the number of values above and below a given value.
    Input:
        df: df or df column of values
        value: value to compare to
    Output:
        results: dictionary with the number of values above and below the given value, and the indicies of the values
    """
    above =  np.where( np.isfinite(df) & (df > value) )[0]
    below =  np.where( np.isfinite(df) & (df < value) )[0]

    results = {"no_above_" + str(value): len(above), "indicies_above_" + str(value): above, "no_below_" + str(value): len(below), "indicies_below_" + str(value): below}

    if print_above:
        print("Entries with values > " + str(value) + ":\n")
        print(df.loc[above])

    return results


# Function to check whether p-values pass null hypothesis:
def check_p_val(p_val, type="planet", p_null=0.05):
    
    # Checks the validity of the null hypothesis

    # p is the likelihood that the 2 samples are drawn from the same parent distribution
    # Null hypothesis: the distribiutions are indestinguishable if p > p-null
    check=[]
    if type == "planet":
        
        if p_val > p_null:
            # if p_val > p_null, the distributions are indistinguishable. That is NOT what we want for planets
            check = False
        else:
            # If p_val < p_null, the distrubutions are distinguishable. That is what we want for planets:
            check = True

    elif type == "star":
        if p_val > p_null:
             # if p_val > p_null, the distributions are indistinguishable. That IS what we want for stars
            check = True
        else:
            check = False

    else:
        print("Type not recognised. Type must be \"planet\" or \"star\".")
    
    return check
#(lambda f,x: f[x] if (f is not None) else x)(None, low_psd_st_loc) 


## For UserWarning
def fxnUw():
    warnings.warn("UserWarning arose", UserWarning)

# Function to perform KS amd AD tests, and compare the p-values to the null hypothesis:
#headings = ["mean", "median", "min_val", "max_val", "no_non-na", "no_low_psd", "no_amb_psd", "no_high_psd", "ks_stat", "ks_p_val", "ad_stat", "ad_p_val", "ks_check", "ad_check"]
headings = ["no_low_psd", "no_amb_psd", "no_high_psd", "ks_stat", "ks_p_val", "ad_stat", "ad_p_val", "ks_check", "ad_check"]

def stats_results(param_name, param_low_psd, param_amb_psd, param_high_psd, type="planet", verbose=False):
    """
    Analyses the full, low, amb, and high psd (sub)samples of a parameter.
    Performs KS and AD tests between low and high subsamples.
    Outputs results as a dictionary.

    Input:
    param_name: string
    param: array of values for the parameter
    param_low_psd: array of values for the parameter where the host is in low psd
    verbose=False (default): bool, whether to print full KS and AD test results, and the dictionary output
    """

    # TODO: edit, or add another function that uses this one, so that it takes the param name and exoplanets df and can do the stuff for you?

    no_low_psd = len(param_low_psd.dropna())
    no_amb_psd = len(param_amb_psd.dropna())
    no_high_psd = len(param_high_psd.dropna())

    # TODO: count the number of outliers?

    # If there are low and high psd samples, perform KS and AD tests:
    if no_low_psd != 0 and no_high_psd != 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fxnUw()
            # Statistical tests between low and high PSD populations:
            ks_test = ks(param_low_psd, param_high_psd, nan_policy='omit') # gives a 'statistic', and pvalue. Added 'omit' on 12/03/2025 to avoid returning NaN when NaNs present in sample
            # NOTE: nan_policy='omit' needed on Mac but not on Dell. Probaby differences in scipy versions?
            ad_test = ad(samples=[param_low_psd, param_high_psd]) # returns statistic, critical values (array), and p-value
        
    # If there are no low psd samples, or no high psd samples, we cannot perform the tests. Set the tests to None:
    else:
        ks_test = (np.nan, np.nan)
        ad_test = (np.nan, np.nan, np.nan)
        if verbose:
            print(f"No low or high psd samples available for {param_name}. Cannot perform KS or AD tests.")

    # Analysing the p-values:
    ks_check = check_p_val(ks_test[1], type=type) if ks_test[1] is not np.nan else np.nan # p-value
    ad_check = check_p_val(ad_test[2], type=type) if ad_test[2] is not np.nan else np.nan # p-value
    
    # Collate the results in a dictionary:
    dict = {param_name: [no_low_psd, no_amb_psd, no_high_psd, ks_test[0], ks_test[1], ad_test[0], ad_test[2], ks_check, ad_check]}

    if verbose==True:
        print(ks_test)
        print("Pass?", ks_check)
        print(ad_test)
        print("Pass?", ad_check)
        print(dict)

    return dict



def stats_tests_all_properties(df, low_psd_loc, amb_psd_loc, high_psd_loc, params=None, type='star'):
    # Stellar property results
    headings = ["no_low_psd", "no_amb_psd", "no_high_psd", "ks_stat", "ks_p_val", "ad_stat", "ad_p_val", "ks_check", "ad_check"]

    if params == None:
        params = ["st_logg", "st_mh", "log_st_mass", "log_st_teff", "log_st_lum", "log_distance"] # "NEA_st_feh",

    results_dict = {}

    for param in params:
        param_results = stats_results(param, df.loc[low_psd_loc, param], df.loc[amb_psd_loc, param], df.loc[high_psd_loc, param], type=type, verbose=False)
        results_dict = {**results_dict, **param_results}
    
    results_df = pd.DataFrame(data=results_dict, index=headings)

    return results_df



# Function for calculating HJ GG ratios and errors
def HJ_GG_results(pl_masses, pl_smas, verbose=False):
    """
    input arrays for low or high PSD subsamples
    pl_masses: array of planet masses [Earth mass]

    """

    # Create a dataframe to store the results:
    headings = ["no_pls", "no_pls_err", "no_giants", "no_giants_err", "no_HJs", "no_HJs_err", "no_Js", "no_Js_err", "no_ice_giants", "no_ice_giants_err", "HJ:all", "HJ:all_err"]
    df = pd.DataFrame(columns=headings)

    all_pls_index = np.where( np.isfinite(pl_masses) | np.isfinite(pl_smas) )[0]
    giants_index = np.where( np.isfinite(pl_masses) & np.isfinite(pl_smas) & (pl_masses >= 50.0 ) )[0]
    HJs_index = np.where( np.isfinite(pl_masses) & np.isfinite(pl_smas) & (pl_masses >=50.0) & (pl_smas <= 0.2) )[0]
    Js_index = np.where( np.isfinite(pl_masses) & np.isfinite(pl_smas)  & (pl_masses >=50.0) & (pl_smas > 0.2) & (pl_smas < 19))[0]
    ice_giants_index = np.where( np.isfinite(pl_masses) & np.isfinite(pl_smas)  & (pl_masses >=50.0) & (pl_smas >= 19) )[0] # Uranus' orbit is at 19.8 AU

    df.no_pls = len(all_pls_index) # number of planets with either a mass or sma available
    df.no_giants = len(giants_index)
    df.no_HJs = len(HJs_index)
    df.no_Js = len(Js_index)
    df.no_ice_giants = len(ice_giants_index)

    # Ratios:
    df["HJ:GG"] = df.no_HJs / df.no_giants
    df["HJ:all"] = df.no_HJs / df.no_pls

    # Errors:
    df.no_pls_err = round( sqrt(df.no_pls), 2)
    df.no_giants_err = round( sqrt(df.no_giants), 2)
    df.no_HJs_err = round( sqrt(df.no_HJs), 2)
    df.no_Js_err = round( sqrt(df.no_Js), 2)
    df.no_ice_giants_err = round( sqrt(df.no_ice_giants), 2)

    df["HJ:all_err"] = round( ratio_err(df.no_HJs, df.no_pls), 2)
    df["HJ:GG_err"] = round( ratio_err(df.no_HJs, df.no_giants), 2)

    # Collating results:
    #array = [all_pls_no, round(all_pls_no_err, 2), giants_no, round(giants_no_err, 2), HJs_no, round(HJs_no_err, 2), Js_no, round(Js_no_err, 2), 
    #         ice_giants_no, round(ice_giants_no_err, 2), HJ_all_pls_ratio, round(HJ_all_pls_ratio_err, 2), HJ_giants_ratio, 
    #         round(HJ_giants_ratio_err, 2) ]
    
    
    #headings = ["no_pls", "no_pls_err", "no_giants", "no_giants_err", "no_HJs", "no_HJs_err", "no_Js", "no_Js_err", "no_ice_giants", "no_ice_giants_err", "HJ:all", "HJ:all_err", "HJ:GG", "HJ:GG_err"]
    #dictionary = {headings[i]: array[i] for i in range(len(headings))}
    #df = pd.DataFrame(data=dictionary, index=[0])

    if verbose == True:
        print(df)
    
    return df



def HJ_proportions(low_HJ_no, high_HJ_no, low_HJ_no_err=None, high_HJ_no_err=None, verbose=False):
    """Essentially x / (x + y) and errors"""
    # If you want the corrected value, input low_HJ_no = (low_HJ_no / all low) etc instead and errors 

    # DataFrame to store results in:
    cols = ["low_PSD", "high_PSD"]
    df = pd.DataFrame(columns=cols)

    # Ratios:
    low_HJs_prop = low_HJ_no / (low_HJ_no + high_HJ_no)
    high_HJs_prop = high_HJ_no / (low_HJ_no + high_HJ_no)

    # Errors:
    low_HJs_prop_err = err_x_div_x_plus_y(low_HJ_no, high_HJ_no, low_HJ_no_err, high_HJ_no_err)
    high_HJs_prop_err = err_x_div_x_plus_y(high_HJ_no, low_HJ_no, high_HJ_no_err, low_HJ_no_err)

    #dict = {"low": [low_HJs_prop, low_HJs_prop_err],
    #        "high": [high_HJs_prop, high_HJs_prop_err]}
    
    df.low_PSD = [low_HJs_prop, low_HJs_prop_err]
    df.high_PSD = [high_HJs_prop, high_HJs_prop_err]

    if verbose == True:
        #print(dict)
        print(df)

    return df



# Check whether errors overlap
def sigma_analysis(x, dx):
    """Returns the 1, 2, and 3 sigma values for a given x and dx"""
    sigma_positive1 = x + dx
    sigma_positive2 = x + 2*dx
    sigma_positive3 = x + 3*dx

    sigma_negative1 = x - dx
    sigma_negative2 = x - 2*dx
    sigma_negative3 = x - 3*dx

    dict = {"positive": [sigma_positive1, sigma_positive2, sigma_positive3],
            "negative": [sigma_negative1, sigma_negative2, sigma_negative3]}
    
    return dict



def consistency_check(x, dx, y, dy, level=3, verbose=False):
    """Checks whether x and y are consistent with one another, i.e. the same value within errors"""

    # TODO: you could edit this (or add another function) such that it goes through levels 1-3 sigma
    # And outputs a df (difference, quadratic erros, consistent?) vs (L1, L2, L3)
     
    diff = abs(x - y)
    equality = level * sqrt( dx**2 + dy**2)

    if (diff < equality):
        check = True
    elif (diff >= equality):
        check = False
    else:
        check = None
        print("Something went wrong")

    dict = {level: [diff, equality, check]}

    headings = ["difference", "quadratic_errs", "consistent?"]
    df =  pd.DataFrame(data=dict, index=headings)#.round(2)

    if verbose == True:
        print(df)
    
    return df

#def all_con_checks():

# For pKS < 0.05, make strings 'p_{\rm KS} < 0.05'. For pKS >= 0.05, 'p_{\rm KS} = {value:.2f}'.
# same for pAD
def format_p_value(p, test_type='KS'):
    if p <= 0.05:
        return f"$p_{{\\rm {test_type}}}$ < 0.05"
    else:
        return f"$p_{{\\rm {test_type}}}$ > 0.05"

