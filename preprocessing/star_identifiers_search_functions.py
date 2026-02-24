import numpy as np
import pandas as pd
from astropy import units as u
 


# Function for extracting the star identifiers from SIMBAD tables:
def extract_identifiers_from_ids(ids_str, names_df):
    # Doc string:
    """
    Extracts the Gaia DR3 designation, Gaia DR2 designation, HD name, HIP name, TIC ID, and the input star name that was matched with SIMBAD.
    
    Parameters:
    ids_str (str): The SIMBAD ids string. String of star ids separated by '|'.
    names_df (DataFrame): The original DataFrame (1 column) containing star names used in the SIMBAD query.
    
    Returns:
    gaia_dr3_designation (str): The Gaia DR3 designation.
    gaia_dr2_designation (str): The Gaia DR2 designation.
    hd_name (str): The HD name.
    hip_name (str): The HIP name.
    tic_id (str): The TIC ID.
    name (str): The name of the star in the original names_df DataFrame.
    idx (int): The index of the star names in the original names_df DataFrame.
    """
    
    # Split the string into a list of identifiers:
    identifiers = ids_str.split('|')
    gaia_dr3_designation = np.nan # np.nan is the default for DataFrames. Use it from the start to avoid compinations of null values.
    gaia_dr2_designation = np.nan
    hd_name = np.nan
    hip_name = np.nan
    tic_id = np.nan
    name = np.nan
    idx = np.nan
    for identifier in identifiers:
        # Remove spaces:
        #identifier = identifier.replace(' ', '')
        # Remove spaces at the begining and end of the identifier:
        #identifier = identifier.strip()
        # If the identifier is in names_list, then save it:
        if identifier in names_df.to_list():
            idx = names_df.loc[names_df == identifier].index[0]
            name = identifier
        # If the identifier is one of the names I am looking for, save it:
        if identifier.startswith('Gaia DR3'):
            gaia_dr3_designation = identifier
        if identifier.startswith('Gaia DR2'):
            gaia_dr2_designation = identifier
        if identifier.startswith('HD'):
            hd_name = identifier
        if identifier.startswith('HIP'):
            hip_name = identifier
        if identifier.startswith('TIC'):
            tic_id = identifier

    return gaia_dr3_designation, gaia_dr2_designation, hd_name, hip_name, tic_id, name, idx


# Funtion for creating a DataFrame of star identifiers from the SIMBAD tables:
def identifiers_df(simbad_table, names_df, verbose=False):
    # Add doctstring
    """
    Creates a DataFrame of star identifiers from a SIMBAD table.
    
    Parameters:
    simbad_table (Table): The SIMBAD table containing the star identifiers.
    names_df (DataFrame): The original DataFrame (1 column) containing star names used in the SIMBAD query.
    verbose (bool): If True, prints information on the DataFrame.
    
    Returns:
    identifiers_df (DataFrame): A DataFrame containing the star identifiers.
    """

    d = {}
    for i in range(len(simbad_table)):
        ids_str = simbad_table.to_pandas().loc[i, 'ids']
        gaia_dr3_designation, gaia_dr2_designation, hd_name, hip_name, tic_id, name, idx = extract_identifiers_from_ids(ids_str, names_df)
        d[i] = {'gaia_dr3_designation': gaia_dr3_designation, 'gaia_dr2_designation': gaia_dr2_designation, 'hd_name': hd_name, 'hip_name': hip_name, 'tic_id': tic_id, 'name': name, 'idx': idx, 'simbad_oid': simbad_table.to_pandas().loc[i, 'oidref']}
    # Convert to DataFrame:
    identifiers_df = pd.DataFrame.from_dict(d, orient='index')
    # Drop those without matched names (false matches, should also drop NaN 'index' )
    identifiers_df = identifiers_df.dropna(subset=['name'])
    # Convert 'index' to integer and set as index:
    identifiers_df['idx'] = identifiers_df['idx'].astype(int)
    identifiers_df.set_index('idx', drop=True, inplace=True, verify_integrity=True)
    # Reorder based on new indicies:
    identifiers_df.sort_index(inplace=True)

    # Check for duplicates within each column and make into a table of dictionary, ignoring nans:
    gdr3_dupes = identifiers_df[(~identifiers_df.gaia_dr3_designation.isnull() & identifiers_df.gaia_dr3_designation.duplicated(keep=False))]
    gdr2_dupes = identifiers_df[(~identifiers_df.gaia_dr2_designation.isnull() & identifiers_df.gaia_dr2_designation.duplicated(keep=False))]
    hd_dupes = identifiers_df[(~identifiers_df.hd_name.isnull() & identifiers_df.hd_name.duplicated(keep=False))]
    hip_dupes = identifiers_df[(~identifiers_df.hip_name.isnull() & identifiers_df.hip_name.duplicated(keep=False))]
    tic_dupes = identifiers_df[(~identifiers_df.tic_id.isnull() & identifiers_df.tic_id.duplicated(keep=False))]
    name_dupes = identifiers_df[(~identifiers_df.name.isnull() & identifiers_df.name.duplicated(keep=False))]
    oid_dupes = identifiers_df[(~identifiers_df.simbad_oid.isnull() & identifiers_df.simbad_oid.duplicated(keep=False))]
    dupes = {'gaia_dr3_designation': gdr3_dupes, 'gaia_dr2_designation': gdr2_dupes, 'hd_name': hd_dupes, 'hip_name': hip_dupes, 'tic_id': tic_dupes, 'name': name_dupes, 'simbad_oid': oid_dupes}
    
    # Dictionary of the number of duplicates in each column:
    num_dupes = {key: len(dupes[key]) for key in dupes.keys()}
    # If there are any duplicates, print the number:
    for key in dupes.keys():
        if len(dupes[key]) > 0:
            print(f"Number of duplicates in {key}:", len(dupes[key]))
            # If verbose, print the duplicated entries:
            if verbose:
                print(f'Duplicates in %s:' % key)
                print(dupes[key])

    if verbose:
        # Print the number of duplicates in each column:
        #print('Number of duplicates:\n', num_dupes)
        # Print the first entry of 'name':
        print('Info. for table with name\'s like %s:\n' % identifiers_df['name'].iloc[0])
        print(identifiers_df.info())
        
    return identifiers_df

# Function to make 2 DataFrames the same length and width
def make_same_length(df1, df2):
    """
    Make two DataFrames the same length by adding in NaNs where necessary.
    
    Parameters:
    df1 (DataFrame): The first DataFrame.
    df2 (DataFrame): The second DataFrame.
    
    Returns:
    df1 (DataFrame): The first DataFrame with added NaNs.
    df2 (DataFrame): The second DataFrame with added NaNs.
    """
    
    df1 = df1.copy()
    df2 = df2.copy()

    # Find the indicies that are missing in each DataFrame:
    missing_idx1 = df2.index[~df2.index.isin(df1.index)]
    missing_idx2 = df1.index[~df1.index.isin(df2.index)]
    
    # Add in the missing indicies:
    for idx in missing_idx1:
        df1.loc[idx] = np.nan
    for idx in missing_idx2:
        df2.loc[idx] = np.nan
        
    # Sort the indicies:
    df1.sort_index(inplace=True)
    df2.sort_index(inplace=True)

    # Find the missing columns in each DataFrame:
    missing_cols1 = df2.columns[~df2.columns.isin(df1.columns)]
    missing_cols2 = df1.columns[~df1.columns.isin(df2.columns)]

    # Add in the missing columns:
    for col in missing_cols1:
        df1[col] = np.nan
    for col in missing_cols2: 
        df2[col] = np.nan

    # Sort the columns:
    df1 = df1[sorted(df1.columns)]
    df2 = df2[sorted(df2.columns)]
    
    return df1, df2



# Trying to get GAIA DR2 IDs from the coordinates
def gaia_dr2_radius_query(ra, dec, radius=1 * u.arcsec):
    '''Return an ADQL query string for Gaia DR2 + geometric distances 
        from Bailer-Jones et al. 2018 '''
    query_string = '''SELECT *, DISTANCE(POINT('ICRS',g.ra, g.dec), 
                    POINT('ICRS', %s, %s)) as r
                    FROM gaiadr2.gaia_source AS g, external.gaiadr2_geometric_distance AS d
                    WHERE g.source_id = d.source_id AND CONTAINS(POINT('ICRS',g.ra, g.dec), 
                    CIRCLE('ICRS',%15.10f, %15.10f,%15.10f))=1 ORDER BY r ASC''' % \
        (ra, dec, ra, dec, radius.to(u.degree).value) 
    return(query_string)


# Trying to get GAIA DR3 IDs from the coordinates
def gaia_dr3_radius_query(ra, dec, radius=1 * u.arcsec):
    """
    Returns an ADQL query string for a Gaia DR3 point search.

    Parameters:
    ra (float): The right ascension in degrees.
    dec (float): The declination in degrees.
    radius (float): The radius of the search in degrees.
    gaia_dr (str): The Gaia data release.
    
    Returns:
    query_string (str): The ADQL query string.
    """
    query_string = '''SELECT *, DISTANCE(POINT('ICRS',g.ra, g.dec), 
                    POINT('ICRS', %s, %s)) as r
                    FROM gaiadr3.gaia_source AS g
                    WHERE CONTAINS(POINT('ICRS',g.ra, g.dec), 
                    CIRCLE('ICRS',%15.10f, %15.10f,%15.10f))=1 ORDER BY r ASC''' % \
        (ra, dec, ra, dec, radius.to(u.degree).value) 
    return(query_string)


