import numpy as np

# Functions for GSP-Spec [M/H] and logg calibrations:

def logg_gspspec_cal_calc(logg_arr):

    """logg_arr = np.array(df["logg_gspspec"])
    """

    logg_calib = logg_arr + 0.4496 - 0.0036*logg_arr - 0.0224*logg_arr**2

    return logg_calib


def logg_gspspec_calibration(df):

    logg_calib = logg_gspspec_cal_calc(np.array(df["logg_gspspec"]))
    logg_calib_lower = logg_gspspec_cal_calc(np.array(df["logg_gspspec_lower"]))
    logg_calib_upper = logg_gspspec_cal_calc(np.array(df["logg_gspspec_upper"]))

    # Make 3 column array:
    logg_calib_arr = np.column_stack((logg_calib, logg_calib_lower, logg_calib_upper))
    print("Shape:", logg_calib_arr.shape)

    return logg_calib_arr

def mh_gspspec_cal_calc(mh_arr, logg_arr):

    """mh_arr = np.array(df["mh_gspspec"])
    logg_arr = np.array(df["logg_gspspec"])
    """

    mh_calib = mh_arr + 0.274 - 0.1373*logg_arr - 0.0050*logg_arr**2 + 0.0048*logg_arr**3

    return mh_calib


def mh_gspspec_calibration(df):

    mh_calib = mh_gspspec_cal_calc(np.array(df["mh_gspspec"]), np.array(df["logg_gspspec"]))
    mh_calib_lower = mh_gspspec_cal_calc(np.array(df["mh_gspspec_lower"]), np.array(df["logg_gspspec_upper"]))
    mh_calib_upper = mh_gspspec_cal_calc(np.array(df["mh_gspspec_upper"]), np.array(df["logg_gspspec_lower"]))

    # Make 3 column array:
    mh_calib_arr = np.column_stack((mh_calib, mh_calib_lower, mh_calib_upper))
    print("Shape:", mh_calib_arr.shape)

    return mh_calib_arr


def mh_gspspec_oc_cal_calc(mh_arr, logg_arr):
    """For metal rich stars"""

    mh_calib_oc = mh_arr - 0.7541 + 1.8108*logg_arr - 1.1779*logg_arr**2 + 0.2809*logg_arr**3 - 0.0222*logg_arr**4

    return mh_calib_oc


def mh_gspspec_oc_calibration(df):
    # Note: don't try to find members of OCs, that would be another paper...
    
    mh_calib_oc = mh_gspspec_oc_cal_calc(np.array(df["mh_gspspec"]), np.array(df["logg_gspspec"]))
    mh_calib_oc_lower = mh_gspspec_oc_cal_calc(np.array(df["mh_gspspec_lower"]), np.array(df["logg_gspspec_upper"]))
    mh_calib_oc_upper = mh_gspspec_oc_cal_calc(np.array(df["mh_gspspec_upper"]), np.array(df["logg_gspspec_lower"]))

    # Make 3 column array:
    mh_calib_oc_arr = np.column_stack((mh_calib_oc, mh_calib_oc_lower, mh_calib_oc_upper))
    print("Shape:", mh_calib_oc_arr.shape)

    return mh_calib_oc_arr
