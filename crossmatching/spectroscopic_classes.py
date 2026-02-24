import pandas as pd

def check_harvard_classes(df, verbose=False, print_full_counts=False): # df is host_stars["NEA_st_spectype"]

    """
    Check the number of stars in each Harvard class.
    Input:
        df: pandas Series. The column of the dataframe containing the spectral types.
        verbose: bool, optional. Whether to print the results or not. Default is False.
        print_full_counts: bool, optional. Whether to print the full counts of each spectral type or not. Default is False.
    Output:
        harvard_class_dict: dict. A dictionary containing the number of stars in each Harvard class.
    """

    # Harvard stellar spectral classes:
    harvad_class = ["O", "B", "A", "F", "G", "K", "M"]

    # Unique host star specttypes and counts:
    spectype_counts = df.value_counts()

    # Dictionary of the number of stars in each Harvard class:
    harvard_class_dict = {harvad_class[i]: spectype_counts.filter(like=harvad_class[i], axis=0).sum() for i in range(len(harvad_class))}

    # Add the sum of all stars in the dictionary with Harvard classes:
    harvard_class_dict["tot"] = sum(harvard_class_dict[specclass] for specclass in harvad_class)

    if verbose:
        print("Number of stars with spectral types:", df.count())
        print("Harvard classes:\n", harvard_class_dict)
        print("O: hottest, M: coolest")
    
    if print_full_counts:
        pd.set_option('display.max_rows', None) # Set pandas to display all rows
        print("Spectral type counts:\n", spectype_counts)
        pd.reset_option('display.max_rows') # Unset pandas dislay all rows
        #print("Data type:", df.dtype)
        print("Shape:", df.shape)
    
    return harvard_class_dict



def harvard_class_indices(df, col_name):
    harvard_class = {"O": [], "B": [], "A": [], "F":[], "G":[], "K":[], "M":[]}

    for letter, arr in harvard_class.items():
        for row in df[col_name].index.values:
            value = df.loc[row, col_name]
            if isinstance(value, str):  # Ensure the value is a string
                if letter in value:  # Now safe to use "in"
                    arr.append(row)

    return harvard_class




def check_mkk_classes(df, verbose=False, print_full_counts=False): # df is host_stars["NEA_st_spectype"]

    """
    Check the number of stars in each MKK class.
    Input:
        df: pandas Series. The column of the dataframe containing the spectral types.
        verbose: bool, optional. Whether to print the results or not. Default is False.
        print_full_counts: bool, optional. Whether to print the full counts of each spectral type or not. Default is False.
    Output:
        mkk_class_dict: dict. A dictionary containing the number of stars in each MK.
    """

    # MKK classes in Roman numerals:
    mkk_class = ["I", "II", "III", "IV", "V", "VI"] # supergiants, bright giants, normal giants, subgiants, MS stars (dwarfs), subdwarfs  

    # Unique host star specttypes and counts:
    spectype_counts = df.value_counts()     

    mkk_class_dict = {}
    for specclass in mkk_class:
        # Create the regex pattern:
        pattern = rf"(?<![IV]){specclass}(?![IV])"
        # Count matches using the regex pattern:
        count = spectype_counts[spectype_counts.index.str.contains(pattern, regex=True)].sum()
        # Add the count to the dictionary:
        mkk_class_dict[specclass] = count

    # Add the sum of all stars in the dictionary with MKK spectral classes:
    mkk_class_dict["tot"] = sum(mkk_class_dict[specclass] for specclass in mkk_class)

    if verbose:
        print("Number of stars with spectral types:", df.count())
        print("MKK classes:\n", mkk_class_dict)
        print("I: supergiants, II: bright giants, III: normal giants, IV: subgiants, V: MS stars (dwarfs), VI: subdwarfs")
    
    if print_full_counts:
        
        pd.set_option('display.max_rows', None) # Set pandas to display all rows
        print("Spectral type counts:\n", spectype_counts)
        pd.reset_option('display.max_rows') # Unset pandas dislay all rows
        #print("Data type:", df.dtype)
        print("Shape:", df.shape)
    
    return mkk_class_dict