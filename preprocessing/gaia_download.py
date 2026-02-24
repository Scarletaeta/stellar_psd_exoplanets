# Keep [12/12/2025]

from astroquery.gaia import Gaia

def gaia_query(upload_filename, usr="sroyle", upload_match_column="GDR3_source_id", gaia_version="gaiadr3", gaia_table="gaia_source", gaia_cols=["*"], gaia_match_column="source_id"):

    """
    Query Gaia archive for data on a list of host stars. 
    """
    
    cols_str = ""
    for i in gaia_cols[:-1]:
        cols_str += f"{gaia_version}.{gaia_table}." + i + ", "
    cols_str += f"{gaia_version}.{gaia_table}." + gaia_cols[-1]
    print("cols_str:", cols_str)
    
    query = f"""SELECT user_{usr}.{upload_filename}.{upload_match_column}, {cols_str}
    FROM user_{usr}.{upload_filename}
    JOIN {gaia_version}.{gaia_table}
	    ON user_{usr}.{upload_filename}.{upload_match_column} = {gaia_version}.{gaia_table}.{gaia_match_column}"""
    return query
