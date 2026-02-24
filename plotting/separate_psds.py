import numpy as np
import pandas as pd
pd.options.mode.use_inf_as_na = True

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