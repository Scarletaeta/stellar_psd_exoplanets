#### Code adapted from Michal Motylinski, Sephi, https://github.com/MichalMotylinski/Sephi/blob/master/preprocessing/calc_density.py
# Motylinski, M. 2021 Prediction of star phase space density using five-parameter astrometric data (Liverpool John Moores University), masters Thesis. 
# Kruijssen, J. M. D., Longmore, S. M., Chevance, M., et al. 2021, arXiv e-prints, arXiv:2109.06182. 
# Modified to work on CPU only and to return the indicies of neighbours in Set 1 (within 40 pc) and Set 2 (within 80pc). 

import math
from numba import njit, prange, float64 #, cuda
import numpy as np

# Global variables
N_DIST_CLOSE = 40
N_DIST_FAR = 80

@njit(parallel=False)
def two_sets_indicies_cpu(target_index, gaia):
    """
    Create two sets of neigbours of the target star within given range (by default 40pc and 80pc).

    :param target_index: int: index of the target star (Cartesian coordinates)
    :param gaia: arr: x, y, z (all in pc) for all stars in Gaia dataset. There can be other columns but x, y, z must be the first 3 columns

    :return: indicies1, indicies2, arr: Return 2 sets of neighbours within the given distances.
    """

    # Empty lists to store indicies of stars in Set 1 and Set 2
    indicies1 = []
    indicies2 = []

    for i in range(gaia.shape[0]):

        # Calculate distance from target star to Gaia star i
        z = np.zeros((3,))
        for j in range(3):
            z[j] = gaia[target_index][j] - gaia[i][j]
        dist = np.sqrt(np.sum(z ** 2, 0))

        # Check if value fits into predefined ranges (40 pc and 80 pc default). 
        # If so add index to the appropriate array.
        if dist < N_DIST_CLOSE: # Within 40 pc (Set 1)
            indicies1.append(i)

        if dist < N_DIST_FAR: # Within 80 pc (Set 2)
            indicies2.append(i)

    # Convert lists to numpy arrays before returning
    indicies1 = np.array(indicies1)
    indicies2 = np.array(indicies2)

    return indicies1, indicies2



@njit(parallel=True)
def calc_mah_cpu(set1_star, set2, set2_inv):
    """
    Calculate Mahalanobis distance to all neighbours of the target star and select 20th closest.

    :param set1_star: Set1 star coordinates.
    :param set2: Entire second set of neighbours.
    :param set2_inv: Inverse second set of neighbours.

    :return: Mahalanobis distance to the 20th closest neighbour of the target.
    """

    # Create an array with infinite numbers. for 20 closest stars.
    # The idea here is that as the new values are being calculated the largest values will be replaced in the list.
    mahal_dist = np.full(20, np.inf, dtype="float64")

    for j in prange(set2.shape[0]):
        # Below is a manual implementation of mahalanobis distance as numba does not support scipy function.

        delta = set1_star - set2[j]
        m = np.dot(np.dot(delta, set2_inv), delta)

        # New value is compared to currently stored values and it replaces the highest value if new value < highest value in the set.
        if m < mahal_dist.max():
            mahal_dist[mahal_dist.argmax()] = m

    # Return 20th closest neighbour, which in this case is the last value in the set.
    return np.sqrt(mahal_dist.max())



@njit
def calc_dense(mah_dist_arr, dims=6, nth_star=20):
    """
    Calculate phase space density for each neighbour.

    :param mah_dist_arr: List of mahalanobis distances from target star to all neighbours.
    :param dims: Number of dimensions (phase space density coordinates used to calculate mahalanobis distance).
    :param nth_star: Nth closest neighbour distance.

    :return: List of phase space densities of all neighbours.
    """

    density = nth_star / mah_dist_arr ** dims
    norm_density = density / np.median(density)
    return norm_density



def get_densities_v2(labels, gaia, start=0, stop=1000):
    """
    Calculate phase space density for a list of stars supplied in first argument.

    :param labels: List of star labels (hostname, source_id) from Gaia dataset.
    :param gaia: List of cartesian coordinates for all gaia stars.
    :param start: Start from given integer.
    :param stop: Stop at given integer.
    :param step: Increment value.
    :param run_on_gpu: Set True to run pipeline on GPU.

    :return: List of target stars with their corresponding densities and densities of their neighbours.
    Second value returns list of dropped stars that have less than 400 neighbours within given distance.
    """
    # This is SR new version of get_densities. I am editing it to use two_sets_indicies_cpu()
    # Only works on cpu

    # Initialising empty lists to store dropped stars and stars with densities calculated:
    dropped = []
    densities = []

    # The step should always be 1 to go through all stars in the batch:
    step = 1

    # Loop over all stars in the batch:
    for i in range(start, stop, step): # for each host star in the batch
        
        # Generate sets of star neighbours
        #target = gaia[i]
        indicies1, indicies2 = two_sets_indicies_cpu(i, gaia)


        # Drop stars with less than 400 neighbours
        if indicies1.shape[0] < 400:
            dropped.append([labels[i][0], labels[i][1], i, indicies1.shape[0], indicies2.shape[0]])
            continue

        # Get index of the target star and remove it from set2
        host_idx = np.where(indicies1 == i)[0] # where the host index lies in the list of indicies
        indicies2 = np.delete(indicies2, np.where(indicies2 == host_idx)[0], 0)

        astrometry1 = gaia[indicies1]
        astrometry2 = gaia[indicies2]

        # Create inverted covariance matrix of set2
        astrometry2_inv = np.atleast_2d(np.linalg.inv(np.cov(astrometry2.T)))

        # Calculate mahalanobis distance for all neighbours from set1
        mah_dist_arr = np.zeros(astrometry1.shape[0], dtype="float64")
        for j in range(astrometry1.shape[0]): 
            mah_dist_arr[j] = (calc_mah_cpu(astrometry1[j], astrometry2, astrometry2_inv))

        # Calculate densities for each neighbour from set1
        norm_density_set1 = calc_dense(mah_dist_arr, gaia.shape[1])

        # Extract host from the list and remove it from the list for further use
        host_norm_density = norm_density_set1[host_idx]
        norm_density_set1 = np.delete(norm_density_set1, host_idx, 0)
        indicies1 = np.delete(indicies1, host_idx, 0) # Delete the host star from Set1 indicies

        # Save both target host density and its neighbours densities to an array
        densities.append([labels[i][0], labels[i][1], i, host_norm_density, astrometry1.shape[0],   astrometry2.shape[0], indicies1, indicies2, norm_density_set1])
        # Note: the length of set1 includes the host star, but the array of PSDs does not

    return densities, dropped



#### USED in final files
def calculate_peculiar_velocity(df):
    """
    Calculate peculiar velocity (3D space velocity) from proper motions, radial velocity, and distance.
    
    Parameters:
    df (DataFrame): DataFrame containing the star data with columns:
                   - ra, dec [dec deg]
                   - pmra, pmdec (proper motions) [mas/yr]
                   - radial_velocity [km/s]
                   - distance [pc]
    
    Returns:
    numpy array: peculiar velocities [km/s]
    """

    # Convert proper motions from mas/yr to arcsec/yr
    pmra_arcsec = df['pmra'] / 1000  # mas to arcsec
    pmdec_arcsec = df['pmdec'] / 1000
    
    # Calculate transverse velocities
    # 4.74047 km/s constant to convert proper motions in mas/yr into km/s
    # vt [km/s] = 4.74 * distance [pc] * pm [arcsec/yr]
    vt_ra = 4.74 * df['distance'] * pmra_arcsec
    vt_dec = 4.74 * df['distance'] * pmdec_arcsec
    
    # Get radial velocity [km/s]
    vr = df['radial_velocity']
    
    # Calculate total space velocity
    v_pec = np.sqrt(vt_ra**2 + vt_dec**2 + vr**2)
    
    return v_pec



#### USED in final files
def calculate_peculiar_velocity_lsr(df):
    """
    Calculate peculiar velocity relative to local standard of rest (LSR),
    accounting for solar motion, using astropy SkyCoords.

    Parameters:
    df (DataFrame): DataFrame containing the star data with columns:
                   - NEA_glon, NEA_glat (Galactic coordinates, if available) [deg] 
                   - ra, dec [dec deg]
                   - pmra, pmdec (proper motions) [mas/yr]
                   - distance [pc]
    Returns:
    numpy array: peculiar velocities relative to LSR [km/s]
    """

    # Calculate basic space velocity first
    v_pec = calculate_peculiar_velocity(df)
    
    # Solar motion parameters (values from Schönrich et al. 2010)
    U_sun = 11.1  # km/s (toward galactic center)
    V_sun = 12.24  # km/s (in direction of galactic rotation)
    W_sun = 7.25   # km/s (toward north galactic pole)
    
    # Convert star positions to galactic coordinates if not already present
    if 'NEA_glon' not in df or 'NEA_glat' not in df:
        coords = SkyCoord(ra=df['ra']*u.deg, dec=df['dec']*u.deg, frame='icrs')
        galactic = coords.galactic
        df['NEA_glon'] = galactic.l.deg
        df['NEA_glat'] = galactic.b.deg
    
    # Calculate correction for solar motion
    # (This is a simplified approach; a more rigorous treatment would involve full coordinate transformations)
    glon_rad = np.radians(df['NEA_glon'])
    glat_rad = np.radians(df['NEA_glat'])
    
    # Project solar motion onto star's direction
    v_corr = (U_sun * np.cos(glon_rad) * np.cos(glat_rad) + \
             (V_sun * np.sin(glon_rad)) * np.cos(glat_rad) + \
             (W_sun * np.sin(glat_rad)))
    
    # Adjust peculiar velocity
    v_pec_lsr = v_pec - v_corr
    
    return v_pec_lsr

