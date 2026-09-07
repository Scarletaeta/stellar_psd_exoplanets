# Residuals functions

import pandas as pd
import numpy as np

def diff_and_errs(df, param, catalogues, logarithmic=False):
    """
    Calculate the differences and errors between a parameter from different catalogues.

    Parameters:
    df (pd.DataFrame): DataFrame containing the data.
    param (str): The parameter for which to calculate differences (e.g., 'distance').
    catalogues (list): List of catalogue prefixes to compare.
    logarithmic (bool): If True, calculate differences in log space.

    Returns:
    pd.DataFrame: DataFrame with differences and errors.
    """
    diffs = pd.DataFrame(index=df.index)

    for i in range(len(catalogues)):
        for j in range(i + 1, len(catalogues)):
            cat1 = catalogues[i]
            cat2 = catalogues[j]
            col1 = f"{cat1}{param}"
            col2 = f"{cat2}{param}"
            
            # Check whether there is an "err1". If not, use "err" instead. If there is no "err" either, then set the error to NaN
            if f"{cat1}{param}err1" in df.columns:
                cat1_err1 = f"{cat1}{param}err1"
            elif f"{cat1}{param}err" in df.columns:
                cat1_err1 = f"{cat1}{param}err"
            else:
                cat1_err1 = np.nan
                print(f"Warning: No error column found for {col1}. Setting error to NaN.")

            if f"{cat1}{param}err2" in df.columns:
                cat1_err2 = f"{cat1}{param}err2"
            elif f"{cat1}{param}err" in df.columns:
                cat1_err2 = f"{cat1}{param}err"
            else:
                cat1_err2 = np.nan

            # Repeat for the second catalogue
            if f"{cat2}{param}err1" in df.columns:
                cat2_err1 = f"{cat2}{param}err1"
            elif f"{cat2}{param}err" in df.columns:
                cat2_err1 = f"{cat2}{param}err"
            else:
                cat2_err1 = np.nan
                print(f"Warning: No error column found for {col2}. Setting error to NaN.")

            if f"{cat2}{param}err2" in df.columns:
                cat2_err2 = f"{cat2}{param}err2"
            elif f"{cat2}{param}err" in df.columns:
                cat2_err2 = f"{cat2}{param}err"
            else:
                cat2_err2 = np.nan

            # TODO: check the logarithmic version [01/07/2026]
            if logarithmic:
                diffs[f"{cat1}{cat2}{param}_diff"] = np.log10(df[col1]) - np.log10(df[col2])
                diffs[f"{cat1}{cat2}{param}_diff_err"] = ((df[cat1_err1] / df[col1])**2 + (df[cat1_err2] / df[col2])**2)**(1/2)
            else:
                diffs[f"{cat1}{cat2}{param}_diff"] = df[col1] - df[col2]
                diffs[f"{cat1}{cat2}{param}_diff_err"] = ( ((df[cat1_err1] + np.abs(df[cat1_err2]))/2)**2 + ((df[cat2_err1] + np.abs(df[cat2_err2]))/2)**2 )**(1/2)

    return diffs



def diffs_for_param(params, catalogues, df, logarithmic=False):
    diffs_dict = {}

    df_cols = df.columns
    cat_cols = []
    for param in params:
        for cat in catalogues:
            cat_cols.append(f"{cat}{param}")
    real_cat_cols = [col for col in cat_cols if col in df_cols]

    for col_a in real_cat_cols:
        if col_a not in df_cols:
            continue
        for col_b in real_cat_cols:
            if col_b not in df_cols:
                continue
            if col_a == col_b:
                continue
            if logarithmic:
                cola_linear = 10**df[col_a]
                colb_linear = 10**df[col_b]
                diff = cola_linear - colb_linear
            else:
                diff = df[col_a] - df[col_b]
            
            diffs_dict.update({f"{col_a}_{col_b}":diff})

    # Convert the dictionary to a DataFrame:
    diffs_df = pd.DataFrame(diffs_dict)

    return diffs_df



def fractional_diff(df1, df2, logarithmic=False):
    """
    Calculate the fractional difference between two DataFrames.

    Args:
        df1 (DataFrame): The first DataFrame for a column.
        df2 (DataFrame): The second DataFrame for a column.
        logarithmic (bool): If True, the logarithm of the difference is returned.

    Returns:
        Series: The fractional difference between the two DataFrames.
    """

    indicies1 = df1.index
    indicies2 = df2.index
    # Verify that the indices are the same:
    if not np.array_equal(indicies1, indicies2):
        raise ValueError("The indices of the DataFrames are not the same.")
    
    if logarithmic:
        # (x1 - x2)/x1 = 1 - x2/x1
        # If y = log(x)
        # In log space, this is equivalent to: 
        #frac_diff = 1 - 10**(df2 - df1)

        # Test with unlogging it:
        df1_linear = 10**df1
        df2_linear = 10**df2
        frac_diff = (df1_linear - df2_linear) / df1_linear
    else: 
        frac_diff = (df1 - df2) / df1
    
    # Add indicies to the DataFrame:
    frac_diff.index = indicies1

    # frac_diff is not a DataFrame, it is a Series
    #print(type(frac_diff))
    #pandas.core.series.Series

    return frac_diff



def frac_diff_for_param(params, catalogues, df, logarithmic=False):
    """
    Calculate the fractional differences between the values of a parameter in different catalogues.

    Args:
        params (list, (and/or) str): The parameter to calculate the fractional differences for.
        catalogues (list, str): The list of catalogues to compare.
        df (DataFrame, float): The DataFrame containing the data.
        logarithmic (bool): Whether the parameter is logarithmic.

    Returns:
        DataFrame: A DataFrame containing the fractional differences between the values of the parameter in different catalogues.
    """
    
    frac_diffs_dict = {}

    df_cols = df.columns
    #cat_cols = [f"{cat}{param}" for cat in catalogues]
    cat_cols = []
    for param in params:
        for cat in catalogues:
            cat_cols.append(f"{cat}{param}")
    real_cat_cols = [col for col in cat_cols if col in df_cols]

    for col_a in real_cat_cols:
        if col_a not in df_cols:
            continue
        for col_b in real_cat_cols:
            if col_b not in df_cols:
                continue
            if col_a == col_b:
                continue
            frac_diff = fractional_diff(df[col_a], df[col_b], logarithmic=logarithmic)
            
            frac_diffs_dict.update({f"{col_a}_{col_b}":frac_diff})

    # Convert the dictionary to a DataFrame:
    frac_diffs_df = pd.DataFrame(frac_diffs_dict)

    return frac_diffs_df




def frac_diff_results(df, threshold=0.2):

    # No. na, no. non-na, min, max, mean, median, std, err, number of absolute vals > 0.2

    frac_diff_results_dict = {}

    for col in df.columns:
        na = df[col].isna().sum()
        non_na = df[col].notna().sum()
        min_val = df[col].min(skipna=True)
        max_val = df[col].max(skipna=True)
        mean_val = df[col].mean(skipna=True) # TODO: should I take the mean of the absolute values (too)?
        median_val = df[col].median(skipna=True)
        std_val = df[col].std(skipna=True)
        err_val = std_val / np.sqrt(non_na)
        no_above_ = len(np.where(np.abs(df[col]) > threshold)[0])
        frac_diff_results_dict.update({col:[na, non_na, min_val, max_val, mean_val, median_val, std_val, err_val, no_above_]})

    # Convert the dictionary to a DataFrame:
    frac_diff_results_df = pd.DataFrame(frac_diff_results_dict, index=["no_na", "no_not_na", "min", "max", "mean", "median", "std", "err", f"no_above_{str(threshold)}"])

    return frac_diff_results_df



def calc_mse(col1, col2):
    """
    Calculate the mean squared error between two dataframes.

    Parameters:
    col1 (pd.DataFrame): First dataframe column.
    col2 (pd.DataFrame): Second dataframe column (same indices as col1).

    Returns:
    float: Mean squared error between the two dataframes.
    """
    df = pd.merge(col1, col2, left_index=True, right_index=True, how='inner')
    mse = np.nanmean((df[col1.name] - df[col2.name]) ** 2)
    return mse


def mses_for_cats(df, param, catalogues):
    """
    Calculate the mean squared errors between different catalogues for a given parameter.

    Parameters:
    df (pd.DataFrame): DataFrame containing the data.
    param (str): The parameter for which to calculate MSE (e.g., 'distance').
    catalogues (list): List of catalogue prefixes to compare.
    
    Returns:
    dict: Dictionary with catalogue pairs as keys and their corresponding MSE as values.
    """
    mses = {}
    for cat1 in catalogues:
        col1 = f"{cat1}{param}"
        for cat2 in catalogues:
            if cat1 != cat2:
                col2 = f"{cat2}{param}"
                mses[f"{cat1}{cat2}"] = calc_mse(df[col1], df[col2])
            else:
                continue
    return mses




catalogues_met = ["NEA_", "gdr3_gspphot_calib_", "gdr3_gspspec_calib_", "apog_"]
catalogues_teff = ["NEA_", "CKSII_", "gdr3_gspphot_", "gdr3_gspspec_", "apog_"]
catalogues_mass = ["NEA_", "CKSII_", "gdr3_flame_"]
catalogues_logg = ["NEA_", "gdr3_gspphot_", "gdr3_gspspec_calib_", "apog_"]
catalogues_dist = ["NEA_", "gdr3_gspphot_", "gedr3_", "gdr2_", "simbad_mD_"]
catalogues_vr = ["gdr3_", "NEA_", "CKS_", "apog_", "simbad_rvz_"]
catalogues_dist = ["gdr3_gspphot_", "NEA_", "gedr3_", "gdr2_"]#, "simbad_mD_", "gdr2_"]

# Dictionary for converting catalogue names to a LaTex format for paper
catalogues = {"NEA_": "NEA",
            "gdr3_gspphot_calib_": "GSP-Phot",
            "apog_": "APOGEE",
            "gdr3_gspspec_calib_": "GSP-Spec",
            "CKSII_": "CKSII",
            "gdr3_gspphot_":"GSP-Phot", 
            "gdr3_gspspec_":"GSP-Spec",
            "gdr3_flame_": "FLAME",
            "gedr3_": "B.Jones+21",
            "gdr2_": "B.Jones+18",
            "simbad_mD_": "SIMBAD",
            "simbad_rvz_": "SIMBAD",
            "CKS_": "CKSI",
            "gdr3_": "GDR3",
            }

# And the same for the stellar parameter names
params_dict = {"st_mh": r"$\mathrm{[M/H]}$",
            "st_teff": r"$T_\mathrm{eff}$~[K]",
            "st_mass": r"$M_* ~[\mathrm{M}_{\odot}]$", 
            "distance": r"$d$~[pc]", 
            "st_lum": r"$L_*$~[L$_\odot$]", 
            "st_logg": r"$\log{g}$~[dex]",
            "radv": r"$v_r$~[km/s]",
            }



def calc_diffs(df, params, catalogues=None, logarithmic=False, add_diff_to_df=False):
    
    # If param is just a single string, convert it to a list of one string
    if isinstance(params, str):
        params = [params]

    for param in params:

        if catalogues is None:
            # Find che column heading that end in "param", and use the part before "param" as the catalogue name
            catalogues = [ col.split(param)[0] for col in df.columns if col.endswith(param) ]

        # The number of comparisons you will make (for indexing the df)
        num_comparisons = len(catalogues) * (len(catalogues) - 1) // 2

        # Initialise a diff df, to store the names of cat1, cat2, and the sdev of the differences
        #diffs_stats = pd.DataFrame(columns=["cat1", "cat2", "mean_diff", "median_diff", "sdev_diff", "mean_diff_over_error", "median_diff_over_error", "sdev_diff_over_error", "mse"])
        diffs_stats = {}

        # Loop over the catalogues, but avoid repeating the same pair
        for i in range(len(catalogues)):
            cat1 = catalogues[i]
            #print("cat1:", cat1)

            col1 = f"{cat1}{param}"

            # Check whether there is an "err1". If not, use "err" instead. If there is no "err" either, then set the error to NaN
            if f"{cat1}{param}err1" in df.columns:
                cat1_err1 = f"{cat1}{param}err1"
            elif f"{cat1}{param}err" in df.columns:
                cat1_err1 = f"{cat1}{param}err"
            else:
                cat1_err1 = np.nan
                print(f"Warning: No error column found for {col1}. Setting error to NaN.")

            if f"{cat1}{param}err2" in df.columns:
                cat1_err2 = f"{cat1}{param}err2"
            elif f"{cat1}{param}err" in df.columns:
                cat1_err2 = f"{cat1}{param}err"
            else:
                cat1_err2 = np.nan

            for j in range(i+1, len(catalogues)):
            #for j in range(len(catalogues)): # do duplicate
                cat2 = catalogues[j]
                if cat1 == cat2:
                    continue
                
                if cat1 == "simbad_mD_" or cat2 == "simbad_mD_":
                    verbose = True
                else:
                    verbose = False

                #print("cat2:", cat2)
                col2 = f"{cat2}{param}"

                # Repeat for the second catalogue
                if f"{cat2}{param}err1" in df.columns:
                    cat2_err1 = f"{cat2}{param}err1"
                elif f"{cat2}{param}err" in df.columns:
                    cat2_err1 = f"{cat2}{param}err"
                else:
                    #cat2_err1 = np.nan
                    #print(f"Warning: No error column found for {col2}. Setting error to NaN.")
                    print(f"Warning: No +ve error column found for col2 ({col2}). Using the same error column as col1 ({col1}).")
                    cat2_err1 = cat1_err1

                if f"{cat2}{param}err2" in df.columns:
                    cat2_err2 = f"{cat2}{param}err2"
                elif f"{cat2}{param}err" in df.columns:
                    cat2_err2 = f"{cat2}{param}err"
                else:
                    #cat2_err2 = np.nan
                    print(f"Warning: No -ve error column found for col2 ({col2}). Using the same error column as col1 ({col1}).")
                    cat2_err2 = cat1_err2

                if (cat1_err1 is np.nan or cat1_err2 is np.nan) and (cat2_err1 is not np.nan and cat2_err2 is not np.nan):
                    print(f"Warning: No error column found for col1 ({col1}). Using the same error column as col2 ({col2}).")
                    cat1_err1 = cat2_err1
                    cat1_err2 = cat2_err2
                #else:
                    # Set all errors as 10% of the values
                    #print(f"Warning: No error column found for col1 ({col1}) or col2 ({col2}). Setting errors to 10% of the values.")
                    # TODO: to use this, you will need to assigne the actual error columns to the errorsß

                if logarithmic:
                    # I am not super sure whether I should use this or not... [14/08/2026]
                    # Do not use it for now, as I do not unlog [M/H] or logg. I am checking the agreeming on the logged values
                    diff = 10**df[col1] - 10**df[col2]
                    diff_err = np.sqrt( (10**df[cat1_err1] + 10**np.abs(df[cat1_err2]))**2/4 + (10**df[cat2_err1] + 10**np.abs(df[cat2_err2]))**2/4 )
                    diff_over_err = diff / diff_err
                    # But then re-log it??
                    # Fractional difference = (a - b) / ((a + b)/2)
                    fac_diff = 2 * diff / (10**df[col1] - 10**df[col2])
                
                else:
                    diff = df[col1] - df[col2]
                    diff_err_sq = ((df[cat1_err1] + np.abs(df[cat1_err2]))**2)/4 + ((np.abs(df[cat2_err1]) + np.abs(df[cat2_err2]))**2)/4
                    diff_err = np.sqrt( diff_err_sq.values.astype(float) ) # This was because of an error I had when including simbad distances [18/08/20260]
                    diff_over_err = diff / diff_err
                    frac_diff = 2 * diff / (df[col1] + df[col2])

                if add_diff_to_df:
                    # Add the difference to the df, with a column name that indicates the two catalogues being compared
                    diff_col_name = f"{cat1}{cat2}{param}_diff"
                    df[diff_col_name] = diff
                    print("Added column:", diff_col_name)
                    
                mean_diff = np.nanmean(diff)
                median_diff = np.nanmedian(diff)
                sdev_diff = np.nanstd(diff)
                mean_diff_over_error = np.nanmean(diff_over_err) # Absolute difference over errors
                median_diff_over_error = np.nanmedian(diff_over_err)
                sdev_diff_over_error = np.nanstd(diff_over_err)
                #mse = np.nanmean(diff**2)

                median_error = np.nanmedian(diff_err)
                mean_error = np.nanmean(diff_err)
                sdev_error = np.nanstd(diff_err)

                mean_diff_over_mean_err = mean_diff / mean_error

                # Add the results to the dictionary
                diffs_stats[(cat1, cat2)] = {
                    "param": param,
                    "cat1": cat1,
                    "cat2": cat2,
                    "mean_diff": mean_diff,
                    #"median_diff": median_diff,
                    "sdev_diff": sdev_diff,
                    #"mse": np.nanmean(diff**2),
                    "mean_diff_over_error": mean_diff_over_error,
                    #"median_diff_over_error": median_diff_over_error,
                    "sdev_diff_over_error": sdev_diff_over_error,
                    "mean_error": mean_error,
                    #"median_error": median_error,
                    "sdev_error": sdev_error,
                    "mean_diff_over_mean_err": mean_diff_over_mean_err,
                    "mean_frac_diff": np.nanmean(frac_diff),
                    "sdev_frac_diff": np.nanstd(frac_diff)
                }
        
    # Convert to a df
    diffs_stats_df = pd.DataFrame.from_dict(diffs_stats, orient='index')

    # Reset the index to have a simple integer index
    #diffs_stats_df.reset_index(drop=True, inplace=True)
        
    return diffs_stats_df



#latex_cols = ["param", "cat1", "cat2", "mean_diff", "sdev_diff", "mean_diff_over_error", "sdev_diff_over_error", "mean_frac_diff", "sdev_frac_diff"]
latex_cols = ["param", "cat1", "cat2", "mean_diff", "sdev_diff", "mean_error", "sdev_error", "mean_diff_over_error", "mean_diff_over_mean_err"]

#mh_diff_stats_latex = mh_diff_stats[latex_cols].copy()

# Rename param, cat1, and cat2 in line with the dictionaries
#mh_diff_stats_latex["param"] = mh_diff_stats["param"].apply(lambda x: params_dict[x])
#mh_diff_stats_latex["cat1"] = mh_diff_stats["cat1"].apply(lambda x: catalogues[x])
#mh_diff_stats_latex["cat2"] = mh_diff_stats["cat2"].apply(lambda x: catalogues[x])

# Rename the columns
#new_latex_cols = ["Param.", "Cat. 1", "Cat. 2", "Mean offset", "Sdev offset", "Mean offset-over-error", "Sdev offset-over-error", "Mean fractional offset", "Sdev fractional offset"]

# Convert to latex table
#caption = ""
#print(mh_diff_stats_latex.to_latex(columns=latex_cols, na_rep='-', float_format="{:0.3f}".format, sparsify=True, multicolumn=False, multirow=False, bold_rows=False, escape=False, label='table:', caption=caption, position='', index=False))

#mh_diff_stats_latex