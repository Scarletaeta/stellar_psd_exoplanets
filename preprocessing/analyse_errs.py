import numpy as np
from math import sqrt
import pandas as pd

#NOTE: I have had to switch from numpy operations to pandas operations to accopodate pd.NA values
# pd.NA values preserve the data type of DataFrame columns, crucial for keeping significant figures and thus keeping Gaia IDs!

# The error in x/y:
def ratio_err(x,y,dx=None,dy=None):
    if dx == None:
        dx = sqrt(x)
    if dy == None:
        dy = sqrt(y)
    ratio_err = sqrt( (dx/y)**2 + (x*dy/y**2)**2 ) if y != 0 else np.nan
    return ratio_err



# Error on x / (x + y):
def err_x_div_x_plus_y(x,y, dx=None, dy=None):
    if dx==None:
        dx = sqrt(x)
    if dy==None:
        dy = sqrt(y)
    ddx = y / (x+y)**2 * sqrt(dx**2 + dy**2)
    return ddx

def calc_percent_errs(values, errs, logarithmic=False):
    """
    values = values numpy array
    err = mean errors numpy array
    
    returns percent_errs = df of percentage errors
    """
    
    #values.to_numpy()
    #errs.to_numpy()
    
    if logarithmic:
        percent_errs = np.absolute( errs.subtract(values) ).multiply(100)
    else:
        percent_errs = np.absolute( errs.divide(values) ).multiply(100)
    
    return percent_errs



# I also have this function in preprocessing.st_params_exopls_xmatch.ipynb
def mean_percent_errs(data, assume_1_err=True, max_out=False, verbose=False, logarithmic=False):
    """
    Calculate mean percentage errors from a dataframe with values and errors.

    Args:
        data (pd.DataFrame): DataFrame with columns values, errs1, errs2. All errs must be +ve.
        assume_1_err (bool): If True, assume both errors are the same when only one is listed.
        max_out (bool): If True, set mean percentage error to 1 million for values with both errors as NaN.
        verbose (bool): If True, print error statistics.

    Returns:
        pd.DataFrame: DataFrame with columns mean_errs, mean_per_errs, flags.
        Note: There is a runtime warning for entries where both err1 and err2 is nan - it can be ignored   
    """
    
    # Print the columns of the data for debugging
    #if verbose:
    #    print("Columns in data:", data.columns)

    # Check if the required columns are present
    if data.shape[1] < 3:
        raise IndexError("DataFrame does not have enough columns. Expected at least 3 columns.")
    
    # Convert the values and errors to absolute values (+ve) as numpy arrays:
    #values = np.absolute(data.iloc[:,0]).to_numpy(dtype=float) # values
    values = data.iloc[:,0].to_numpy(dtype=float) # values
    # TODO: I cannot convert the values to +ve for logarithmic parameters (those are the ones that are negative)
    errs1 = np.absolute(data.iloc[:,1]).to_numpy(dtype=float) # errs1 
    errs2 = np.absolute(data.iloc[:,2]).to_numpy(dtype=float) # errs2

    not_nan_values_loc = np.where( ~np.isnan(values) & (values != 0.) )[0]
    nan_values_loc = np.where( np.isnan(values) )[0]

    # Where the value is not nan, but at least one of the errors is nan:
    nan_one_err = np.where( np.isfinite(values) & ( np.isnan(errs1) | np.isnan(errs2) ) )[0]
    # Where there is a value, but errors are nan:
    finite_val_nan_both_err = np.where( np.isfinite(values) & np.isnan(errs1) & np.isnan(errs2) )[0]
    # Where there are no values:
    no_vals = np.where( np.isnan(values) )[0]

    # Array of flags to indicate the status of the values abd errors:
    flags = np.zeros(len(values)) # 0 if value and both errors available
    flags[nan_values_loc] = 1 # 1 if value is nan
    flags[nan_one_err] = 2 # one of the errors is nan
    flags[finite_val_nan_both_err] = 3 # both of the errors are nan
    flags[no_vals] = 4 # no value

    # Calculate the mean error:
    mean_errs = np.nanmean([errs1, errs2], axis=0) # mean of errs1 and errs2 # TODO: error here - [11/12/2024] there doesn't seem to be an error any more. Did I fix it?
    mean_errs[nan_values_loc] = np.nan # if value is nan, mean_errs is nan
    
    # If you do not want to assume that err1 == err2 when only one is listed:
    if not assume_1_err:
        # Replace the mean error with NaN 
        mean_errs[nan_one_err] = np.nan

    # Array of nan values to store the mean % errors in:
    percent_errs = np.full(len(data), np.nan)

    # Calculate the mean percent error:
    if logarithmic:
        # For logarithmic parameters (e.g. metallicities, logg)
        percent_errs[not_nan_values_loc] = mean_errs[not_nan_values_loc] * np.log(10) * 100
    else:
        # For linear parameters (e.g. masses, radii, ages)
        percent_errs[not_nan_values_loc] = np.divide(mean_errs[not_nan_values_loc], np.absolute(values[not_nan_values_loc])) * 100

    if max_out:
        # Where both errors are nan, make the mean % error 10^6
        # so that this error will only be chosen by best_values if there are no other values available
        percent_errs[finite_val_nan_both_err] = 10**6

    # Data Frame for the mean errors, the mean percentage errors, and the flags:
    mean_errs_df = pd.DataFrame({"mean_errs":mean_errs, "mean_per_errs":percent_errs, "flags":flags})

    if verbose:
        results = {
            "length":len(values),
            "finite_vals": np.sum(np.isfinite(values)),                         # Number of finite values
            "zero_vals": np.sum(values == 0.),                                  # Number of zero values
            "finite_err1": np.sum(np.isfinite(errs1)),                          # Number of finite err1
            "finite_err2": np.sum(np.isfinite(errs2)),                          # Number of finite err2
            "finite_one_err": np.sum(np.isfinite(errs1) | np.isfinite(errs2)),  # Number of finite values with at least one error
            "finite_both_errs": np.sum(np.isfinite(errs1) & np.isfinite(errs2)),# Number of finite values with both errors
            "finite_per_errs": np.sum(np.isfinite(percent_errs)),               # Number of finite mean percentage errors
        }
        results_df = pd.DataFrame(results, index=[0])
        print("Error results:\n", results_df)
        # TODO: I could also return results
        # I could collect them for each catalogue in in the best_values() function
        # And make a dictionary/df of results for each catalogue, for the parameter being used
        # Could include a summary of the statistics, i.e. using general_results()
        # This could me useful to compare the size of uncertainties in each catalogue, for the given parameter

    return mean_errs_df
# Ignore the runtime warning
# TODO: I could also return results, so that I can use them in best_values function.
# I could add the % error results to the dictionary for the results in the best_values function
# Actually, I can't do that, because I would get these results for every single catalogue
# TODO: separate the results section in to a separate function, and call it in here
# Then it can also be called later
# Or, I can pretty much just apply the general_results() function to columns of interest

# I also have this function in preprocessing.st_params_exopls_xmatch.ipynb
def locate_best_values(df, param, catalogues, verbose=False, add_to_df=False, logarithmic=False):
    """
    Locate the best values based on mean percentage errors in a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing parameter values and errors.
        param (str): Parameter name.
        catalogues (list): List of catalogues to consider.
        verbose (bool): If True, print additional information.
        add_to_df (bool): If True, add the best values to the original DataFrame.

    Returns:
        pd.DataFrame or tuple: If add_to_df is True, returns a tuple containing the modified DataFrame and results_dict.
                              If add_to_df is False, returns a tuple containing the best values DataFrame and results_dict.
    """
    # Empty df to store the mean percent error in:
    mean_errs = pd.DataFrame()
    mean_per_errs = pd.DataFrame()
    flags = pd.DataFrame()

    for i in catalogues:

        # List the df column headings:
        df_cols = list(df)

        # Empty array to store the column headings that match the parameter:
        param_cols = []
        
        # The string we want to find in df_cols:
        string = i + param

        # Find the column headings that contain the string:
        for j in df_cols:
            if string in j:
            #if j.__contains__(string):
                param_cols.append(j)        
        
        if len(param_cols) > 0:
            
            # Calculate the mean percentage errors for each parameter value in that column:
            if verbose == True:
                print("\n" + string)
            param_mean_errs = mean_percent_errs(df[param_cols], max_out=True, verbose=verbose, logarithmic=logarithmic)
            #print("param_mean_errs\n", param_mean_errs)
            
            # Add to the appropriate dfs:
            mean_errs = pd.concat([mean_errs, param_mean_errs["mean_errs"]], axis=1)
            mean_errs.rename(columns={"mean_errs":string}, inplace=True)
            #print("mean_errs\n", mean_errs)

            mean_per_errs = pd.concat([mean_per_errs, param_mean_errs["mean_per_errs"]], axis=1)
            mean_per_errs.rename(columns={"mean_per_errs":string}, inplace=True)
            #print("mean_per_errs\n", mean_per_errs)

            flags = pd.concat([flags, param_mean_errs["flags"]], axis=1)
            flags.rename(columns={"flags":string}, inplace=True)
            #print("flags\n", flags)

    # Empty df to store the names of the best columns, flag, values, err1, err2, and mean percent error:
    best_cols = pd.DataFrame( columns=np.arange(6) )

    # Get the colum heading of the smallest value in each row:
    best_cols[0] = mean_per_errs.idxmin(axis=1, skipna=True)

    # Where best_cols is nan:
    nan_loc = np.where( best_cols[0].isnull() )[0]
    # Where best_cols is not nan:
    finite_loc = np.where( best_cols[0].notnull() )[0]

    # Get the corresponding flags, values, err1, err2, and mean percent error:
    # Where best_cols is not nan:
    for k in finite_loc:
        best_cols.loc[k, 1] = flags.loc[k, str(best_cols.loc[k, 0])]            # flags
        best_cols.loc[k, 2] = df.loc[k, str(best_cols.loc[k, 0])]               # values
        best_cols.loc[k, 3] = df.loc[k, str(best_cols.loc[k, 0]) + "err1"]      # err1
        best_cols.loc[k, 4] = df.loc[k, str(best_cols.loc[k, 0]) + "err2"]      # err2
        best_cols.loc[k, 5] = mean_per_errs.loc[k, str(best_cols.loc[k, 0])]    # mean percent error

    # Where the best_cols column name is nan, make the flag, value, err1, and err2 nan:
    best_cols.loc[nan_loc, [1,2,3,4,5]] = np.nan
    # Error but it works

    # Replace the 10^6 percentage errors with NaN:
    best_cols.loc[np.where(best_cols[5] == 10**6)[0], 5] = np.nan
    # Error but it works

    # Rename the column headings:
    cols = {0:param + "_best_col", 
            1:param + "_best_flag", 
            2:param + "_best_val", 
            3:param + "_best_val_err1", 
            4:param + "_best_val_err2", 
            5:param + "_best_val_per_err"}

    best_cols.rename(columns=cols, inplace=True)

    # Convert appropriate columns to float 64:
    best_cols[param + "_best_val"] = best_cols[param + "_best_val"].astype("float64")
    best_cols[param + "_best_val_err1"] = best_cols[param + "_best_val_err1"].astype("float64")
    best_cols[param + "_best_val_err2"] = best_cols[param + "_best_val_err2"].astype("float64")
    best_cols[param + "_best_val_per_err"] = best_cols[param + "_best_val_per_err"].astype("float64")

    
    # The number of best values that come from each catalogue
    results_dict = dict(zip(catalogues, [len(np.where(best_cols[param + "_best_col"] == str(l + param))[0]) for l in catalogues]))
    # This is indeed working. No ages are selected from CKSI
    # TODO: Add a row for total number of best values

    # If desired, add the best_cols to the original df:
    if add_to_df == True:
        df = pd.concat([df, best_cols], axis=1)
        #print("df:\n", df)

    if verbose == True:
        print("Mean percent errors:\n", mean_per_errs)
        print("Column heading with the best values, flags, values, and corresponding errors:\n", best_cols)
        #print([str(l + param) for l in catalogues])
        print("Number of parameters from each catalogue:\n", results_dict)
    
    # Return the best_cols, or add the best_cols to the df:
    if add_to_df == True:
        # Return the df with the best_cols added, and the results:
        return df, results_dict
    else:
        # Return the best_cols data frame, and the results:
        return best_cols, results_dict
# TODO: try asking Chat GPT to refactor this again


def best_vals_results(params, catalogues, df):
    # TODO: this does not work when in the analyse_errs file - dict not callable

    """
    Get the number of best values from each catalogue for each parameter.

    Args:
        params (list): List of parameter names.
        catalogues (list): List of catalogues to consider.
        df (pd.DataFrame): DataFrame containing parameter values and errors.

    Returns:
        pd.DataFrame: DataFrame with columns as parameters and rows as catalogues.
    """
    results = {}
    for param in params:
        for i in catalogues:

            # List the df column headings:
            df_cols = list(df)

            # Empty array to store the column headings that match the parameter:
            param_cols = []

            # The string we want to find in df_cols:
            string = i + param

            # Find the column headings that contain the string:
            for j in df_cols:
                if string in j:
                #if j.__contains__(string):
                    param_cols.append(j)

        results.update({param:dict(zip(catalogues, [len(np.where(df[param + "_best_col"] == str(l + param))[0]) for l in catalogues]))})
    
    #results_df = pd.DataFrame(results)
    
    return results