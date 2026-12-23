#### Code adapted from Michal Motylinski, Sephi, https://github.com/MichalMotylinski/Sephi/blob/master/preprocessing/calc_density.py
# Motylinski, M. 2021 Prediction of star phase space density using five-parameter astrometric data (Liverpool John Moores University), masters Thesis. 
# Kruijssen, J. M. D., Longmore, S. M., Chevance, M., et al. 2021, arXiv e-prints, arXiv:2109.06182. 
# Modified to correct spherical to Cartesian transformations for exoplanet host stars crossmatch, and added functions to calculate peculiar and Galactocentric velocities.

# TODO: rename _exoplanet_cross_spherical.csv to _host_stars_cross_spherical.csv

import numpy as np
from os import path
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

def gaia_exoplanets_cross(gaia_filename, gaia_dir, hosts_dir, hosts_filename, data_date, save_gaia_id=False, return_data=False, save_spherical=True):
    """
    Cross match Gaia dataset with 6D exoplanet host stars data.

    :param gaia_filename: Name of the file to read Gaia information from (e.g. all_gdr3.csv).
    :param gaia_dir: Directory where the all stars Gaia data is stored.
    :param hosts_dir: Directory where the exoplanet hosts 6D data is stored.
    :param hosts_filename: Name of the file to read exoplanet hosts 6D data from (e.g. host_stars_6d.csv).
    :param save_gaia_id: Bool to save source_id values in a separate file
    :param return_data: Return crossmatched gaia data for further use
    :param save_spherical: Save spherically transformed data to a new file

    :return: Cross matched host-stars-Gaia dataset
    """

    # Columns to use for the exoplanet hosts 6D data:
    hosts_6d_cols = ["hostname", "source_id", "ra", "dec", "pmra", "pmdec", "radial_velocity", "distance"]
    # Units: ra, dec in degrees; pmra, pmdec in mas/yr; radial_velocity in km/s; distance in pc

    # Read the 6D parameters of exoplanet hosts, load source_id as a string:
    hosts_6d_params = pd.read_csv(path.join(hosts_dir, hosts_filename), header=0, usecols=hosts_6d_cols, dtype={"source_id": str})
    # I could load the source id as an object instead

    # Gaia columns to use:
    gaia_columns = ["SOURCE_ID", "ra", "dec", "pmra", "pmdec", "radial_velocity", "distance_gspphot"]

    # Read Gaia data (this is e.g. all_gdr3.csv), load the SOURCE_ID as a string:
    gaia = pd.read_csv(path.join(gaia_dir, gaia_filename), usecols=gaia_columns, dtype={"SOURCE_ID": str})

    # Rename the SOURCE_ID and distance_gspphot columns to source_id and distance, respectively:
    gaia.rename(columns={"SOURCE_ID":"source_id","distance_gspphot": "distance"}, inplace=True)
    
    # Remove the exoplanet hosts from Gaia:
    gaia = gaia[~gaia["source_id"].isin(hosts_6d_params["source_id"])]

    # Concatenate exoplanet hosts back, however with the hosts at the top of the dataframe:
    # We later iterate only over first N_host_stars number of entries.
    gaia = pd.concat([hosts_6d_params, gaia])

    # Convert ra and dec from degrees to radians:
    # Note: we use x, y, z in pc to calculate the distances between stars
    gaia["ra"] = (gaia["ra"] * np.pi) / 180.
    gaia["dec"] = (gaia["dec"] * np.pi) / 180.

    # Save hostname and source_id in a separate files for (a) all stars and (b) host stars only:
    if save_gaia_id:
        # All stars (host stars and those in Gaia):
        gaia[["hostname", "source_id"]].to_csv(path.join(gaia_dir, f"{gaia_filename.split('.')[0]}_star_labels_{data_date}.csv"), index=False)
        # Host stars only:
        host_star_labels = gaia[["hostname", "source_id"]].dropna(subset=["hostname"])
        host_star_labels.to_csv(path.join(gaia_dir, f"{gaia_filename.split('.')[0]}_host_star_labels_{data_date}.csv"), index=False)
    
    # Drop all unnecessary data leaving only 6 coordinates, their errors and distance
    gaia = gaia[["ra", "pmra", "dec", "pmdec", "distance", "radial_velocity"]]
    # Units: ra, dec in radians; pmra, pmdec in mas/yr; distance in pc; radial_velocity in km/s

    # Save "spherically transformed" data to a new file:
    if save_spherical:
        gaia.to_csv(path.join(gaia_dir, f"{gaia_filename.split('.')[0]}_exoplanet_cross_spherical_{data_date}.csv"),
                    index=False)

    # Return the concatenated, processed host star and Gaia all stars data:
    if return_data:
        return gaia



def transform_to_cart(gaia, table_name, crossmatch_dir, data_date, return_data=True):
    """
        :param gaia: Gaia dataset
        :param table_name: Name of the Gaia table used
        :param crossmatch_dir: Directory to save the crossmatched data
        :param data_date: Date string for the data version
        :return_data: Return Gaia dataset with converted coordinates
    """

    # First 3 coordinates remain the same for all options
    gaia["x"], gaia["y"], gaia["z"] = sph2cart(gaia["distance"], gaia["ra"], gaia["dec"])
    # Input units: distance in pc, ra and dec in radians
    # Output units: x, y, z in pc

    gaia["vx"], gaia["vy"], gaia["vz"] = vsph2cart(gaia["radial_velocity"], gaia["pmra"], gaia["pmdec"],
                                                       gaia["distance"], gaia["ra"], gaia["dec"])
    # Input units: radial_velocity in km/s, pmra and pmdec in mas/yr, distance in pc, ra and dec in radians
    # Output units: vx, vy, vz in km/s

    # Drop original spherical coorinates and velocities and retain cartesian
    gaia.drop(gaia.columns[:-6], axis=1, inplace=True)

    # Add in combined spatial distance and velocity [02/09/2025] - not implemented
    #gaia["xy"] = np.sqrt(gaia["x"] ** 2 + gaia["y"] ** 2)  # [pc]
    #gaia["vsky"] = np.sqrt(gaia["vx"] ** 2 + gaia["vy"] ** 2)  # [km/s]

    # Add in UVW velocities and peculiar velocity relative to LSR [02/09/2025] - not implemented
    #gaia['U_lsr'], gaia['V_lsr'], gaia['W_lsr'] = calc_uvw_lsr(gaia['vx'], gaia['vy'], gaia['vz'])
    #gaia['vpec_lsr'] = uvw_to_vpec_lsr(gaia['U_lsr'], gaia['V_lsr'], gaia['W_lsr'])

    # Save to CSV
    gaia.to_csv(path.join(crossmatch_dir, f"{table_name}_exoplanet_cross_cartesian_6d_{data_date}.csv"), index=False)

    if return_data:
        return gaia



# Function to convert positions from spherical to cartesian coordinates
def sph2cart(r, ra, dec):
    """
    Convert positions from spherical to cartesian coordinates.
    :param r: Distance [pc]
    :param ra: Right ascension [radians]
    :param dec: Declination [radians]
    :return: x, y, z [pc]
    """

    x = r * np.cos(ra) * np.cos(dec)
    y = r * np.sin(ra) * np.cos(dec)
    z = r * np.sin(dec)

    return x, y, z



# Function to convert velocities from spherical to cartesian coordinates
def vsph2cart(rdot, radot_, decdot, r, ra, dec):
    """
    Convert velocities from spherical to cartesian coordinates.
    :param rdot: Velocity in r direction [km/s]
    :param radot_: Velocity in ra direction as radot* = radot * np.cos(dec) [mas/yr]
    :param decdot: Velocity in dec direction [mas/yr]
    :param r: r position (distance) [pc]
    :param ra: ra position [radians] 
    :param dec: dec position [radians]
    :return: xdot, ydot, zdot [km/s]
    """
    # Note: radot_ (Gaia pmra*) = radot * np.cos(dec)
    
    # Conversion factor from (mas/yr * pc) to km/s
    k = 0.00474047 # [km/s] / ( [mas/yr] * [pc] )
    
    # Calculate cartesian velocities
    xdot = np.cos(ra) * np.cos(dec) * rdot + k * r * (radot_ * -np.sin(ra) - decdot * np.cos(ra) * np.sin(dec) )
    ydot = np.sin(ra) * np.cos(dec) * rdot + k * r * (radot_ * np.cos(ra) - decdot * np.sin(ra) * np.sin(dec) )
    zdot = rdot * np.sin(dec) + k * r * decdot * np.cos(dec)

    return xdot, ydot, zdot



# Calculate Galactocentric velocities
def calc_uvw_lsr(vx, vy, vz):

    """
    Calculate U, V, W velocities relative to the local standard of rest (LSR).
    :param vx: Velocity in x direction [km/s]
    :param vy: Velocity in y direction [km/s]
    :param vz: Velocity in z direction [km/s]
    :return: U, V, W velocities relative to LSR [km/s]
    """

    v_icrs = np.array([vx, vy, vz]) # In [km/s] (shape (3,N) or (3,))

    # Rotation matrix from Hipparcos/ICRS to Galactic coordinates
    R = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                [ 0.4941094279, -0.4448296300,  0.7469822445],
                [-0.8676661490, -0.1980763734,  0.4559837762]])

    # Transform velocities to Galactic coordinates
    v_gal = R.dot(v_icrs)   # shape (3,N)
    U_helio, V_helio, W_helio = v_gal[0], v_gal[1], v_gal[2]

    # Solar motion (Schönrich+2010)
    U_sun, V_sun, W_sun = 11.1, 12.24, 7.25  # [km/s]

    # Velocities relative to LSR
    U_lsr = U_helio - U_sun
    V_lsr = V_helio - V_sun
    W_lsr = W_helio - W_sun

    return U_lsr, V_lsr, W_lsr



def uvw_to_vpec_lsr(U, V, W):
    """
        Calculate peculiar velocity from U, V, W components.
        :param U: Velocity component toward the Galactic center [km/s]
        :param V: Velocity component in the direction of Galactic rotation [km/s]
        :param W: Velocity component toward the north Galactic pole [km/s]
        :return: Peculiar velocity [km/s]
    """

    v_pec_lsr = np.sqrt(U**2 + V**2 + W**2)
    
    return v_pec_lsr



def ra_dec_pm_to_vpec(ra, dec, pmra, pmdec, rv, distance):
    """
        Calculate peculiar velocities (3D space velocity) from proper motions, radial velocity, and distance. 
        Does not use astropy SkyCoord -> faster but less accurate than ra_dec_pm_to_vpec_lsr. 
        
        :param ra: right ascensions [rad]
        :param dec: declinations [rad]
        :param pmra: proper motions in right ascension [mas/yr]
        :param pmdec: proper motions in declination [mas/yr]
        :param rv: radial velocities [km/s]
        :param distance: distances [pc]
        :return: peculiar velocities [km/s] (numpy array)
    """

    # Tranverse velocity components in km/s
    k = 0.00474047  # Conversion factor from (mas/yr * pc) to km/s
    vt_ra = k * pmra * distance
    vt_dec = k * pmdec * distance

    # Calculate total space velocity
    v_pec = np.sqrt(vt_ra**2 + vt_dec**2 + rv**2)

    return v_pec



# TODO: consider getting L, B, ecl_lon, ecl_lat from Gaia so you can calculate peculiar velocities for all Gaia stars [02/09/2025]
def ra_dec_pm_to_vpec_lsr(ra, dec, distance, pmra, pmdec, rv):
    
    """
    Calculate peculiar velocities relative to local standard of rest (LSR), accounting for solar motion, using astropy SkyCoord 
    -> slower but more accurate than ra_dec_pm_to_vpec.
    :param ra: Right ascensions [dec deg]
    :param dec: Declinations [dec deg]
    :param distance: Distances [pc]
    :param pmra: Proper motions in right ascension [mas/yr]
    :param pmdec: Proper motions in declination [mas/yr]
    :param rv: Radial velocities [km/s]
    :return: Peculiar velocities relative to LSR [km/s]
    """
    
    # Note: This cannot be run parallelised as it uses astropy SkyCoord [02/09/2025]
    # This also makes it slower than the other functions
    # That does not matter for exoplanet_gaia_crossmatch. It is not run in parallel. You can add in future if needed or do in run-calcs-save-neighbours.ipynb

    # Calculate basic space velocity first
    v_pec = ra_dec_pm_to_vpec(ra, dec, pmra, pmdec, rv, distance)

    # Check that the input arrays are the same length
    if not (len(ra) == len(dec) == len(distance) == len(pmra) == len(pmdec) == len(rv) == len(v_pec)):
        raise ValueError("Input arrays must be the same length.")
    
    # Convert star positions to Galactic coordinates
    glon = np.zeros(len(ra))
    glat = np.zeros(len(ra))
    for i in range(len(ra)):
        coords = SkyCoord(ra=ra[i]*u.deg, dec=dec[i]*u.deg, frame='icrs')
        galactic = coords.galactic
        glon1 = galactic.l.deg
        glat1 = galactic.b.deg
        glon[i] = glon1
        glat[i] = glat1
        # For every 10,000th i, print progress
        if i % 10000 == 0:
            print(f"Processed {i} stars for galactic coordinates.")

    # Calculate correction for solar motion
    # (This is a simplified approach; a more rigorous treatment would involve full coordinate transformations)
    glon_rad = np.radians(glon)
    glat_rad = np.radians(glat)

    # Solar motion (from Schönrich et al. 2010)
    U_sun = 11.1  # km/s (toward galactic center)
    V_sun = 12.24  # km/s (in direction of galactic rotation)
    W_sun = 7.25   # km/s (toward north galactic pole)
    
    # Project solar motion onto star's direction
    v_corr = (U_sun * np.cos(glon_rad) * np.cos(glat_rad) + \
             (V_sun * np.sin(glon_rad)) * np.cos(glat_rad) + \
             (W_sun * np.sin(glat_rad)))
    
    # Adjust peculiar velocity
    v_pec_lsr = v_pec - v_corr
    
    return v_pec_lsr