import pandas as pd
import numpy as np

# TODO: check all of this as some planets seem to be counted twice [05/11/2025]

def classify_planets(df, definitions, mp_or_rp='both', p_or_a='both', 
                     e=None, e_col= 'NEA_pl_e',
                     mp_col='NEA_pl_masse', rp_col='NEA_pl_rade', 
                     p_col='NEA_pl_period', a_col='NEA_pl_sma'):
    """
    Classify planets according to definitions and return counts + fractions (+/- errors).
    Assumes columns 'xxxerr1' and 'xxxerr2' exist for error bars.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing planet data.
    definitions : dict
        Dictionary defining planet categories and their parameter bounds.
    mp_or_rp : str, optional
        Which planetary property to use for classification: 'mass', 'radius', or 'both'.
        Default is 'both'.
    p_or_a : str, optional
        Which orbital property to use for classification: 'period', 'sma', or 'both'.
        Default is 'both'.
    mp_col : str, optional
        Column name for planetary mass. Default is 'NEA_pl_masse'.
    rp_col : str, optional
        Column name for planetary radius. Default is 'NEA_pl_rade'.
    p_col : str, optional
        Column name for orbital period. Default is 'NEA_pl_period'.
    a_col : str, optional
        Column name for semi-major axis. Default is 'NEA_pl_sma'.
    """

    df2 = df.copy()
    
    # Get rid of any rows with NaNs in the relevant columns
    if mp_or_rp in ['mass']:
        df2 = df2[ df2[mp_col].notna() & df2[f"{mp_col}err1"].notna() & df2[f"{mp_col}err2"].notna() ]
    elif mp_or_rp in ['radius']:
        df2 = df2[ df2[rp_col].notna() & df2[f"{rp_col}err1"].notna() & df2[f"{rp_col}err2"].notna() ]
    elif mp_or_rp in ['both']:
        df2 = df2[ (df2[mp_col].notna() & df2[f"{mp_col}err1"].notna() & df2[f"{mp_col}err2"].notna()) |
                 (df2[rp_col].notna() & df2[f"{rp_col}err1"].notna() & df2[f"{rp_col}err2"].notna()) ]
        # 'both' means either mass or radius is available
    else:
        raise ValueError("mp_or_rp must be 'mass', 'radius', or 'both'")

    if p_or_a in ['period']:
        df2 = df2[ df2[p_col].notna() & df2[f"{p_col}err1"].notna() & df2[f"{p_col}err2"].notna() ]
    elif p_or_a in ['sma']:
        df2 = df2[ df2[a_col].notna() & df2[f"{a_col}err1"].notna() & df2[f"{a_col}err2"].notna() ]
    elif p_or_a in ['both']:
        df2 = df2[ (df2[p_col].notna() & df2[f"{p_col}err1"].notna() & df2[f"{p_col}err2"].notna()) |
                 (df2[a_col].notna() & df2[f"{a_col}err1"].notna() & df2[f"{a_col}err2"].notna()) ]
        # 'both' means either period or sma is available
    else:
        raise ValueError("p_or_a must be 'period', 'sma', or 'both'")

    # Initialize results dictionary
    results = {}

    # Add the total number of planets to the results
    results['Total'] = {
        "count": len(df2),
        "err1": np.sqrt(len(df2)), # was 0 [06/11/2025]
        "err2": np.sqrt(len(df2)) # was 0 [06/11/2025]
    }

    def build_mask(bounds, col, err=None):
        """Helper: make mask for col within [lo, hi] (+ optional error shift)."""
        if not bounds:# or not col: # Not sure about the "or not col" [06/11/2025]
            return pd.Series(True, index=df2.index)  # no restriction
        if not col:
            print(f"Warning: No column {col}. \nNote: Bounds being used: {bounds}.")
            #return pd.Series(False, index=df2.index) # [06/11/2025] - not enacted yet though
        lo, hi = bounds
        vals = df2[col]
        between = vals.between(lo, hi, inclusive="left") # inclusive="both" changed to "left" [06/11/2025] -- i.e. lo <= val < hi
        if err is not None:
            vals1 = vals + df2[f"{col}err1"]
            vals2 = vals + df2[f"{col}err2"]
            # For each value in vals1, vals2, check if either is in bounds
            between1 = vals1.between(lo, hi, inclusive="left") # inclusive="both" changed to "left" [06/11/2025] -- i.e. lo <= val < hi 
            between2 = vals2.between(lo, hi, inclusive="left")
            if err == 'min':
                between = between1 & between2 # True for each row where both are True
            elif err == 'max':            
                between = between1 | between2 # True for each row where either is True
            else:
                raise ValueError("err must be 'None' (default), 'min', or 'max'")

        #return vals.between(lo, hi, inclusive="both")
        return between # True/False whether each value is inside or outide of the bounds. They number can be retrieved from sum(between)
        # TODO: check that this works with the rest of the code [29/08/2025]

    for name, bounds in definitions.items():
        # central mask
        mask = pd.Series(True, index=df2.index) # All containing True. To be overwritten in this loop
        mask_hi = pd.Series(True, index=df2.index)
        mask_lo = pd.Series(True, index=df2.index)

        # mass
        if mp_or_rp in ['mass'] and 'mass' in bounds:
            mask    &= build_mask(bounds['mass'], mp_col) # Number without including errors
            mask_hi &= build_mask(bounds['mass'], mp_col, 'max') # Error induced maximum
            mask_lo &= build_mask(bounds['mass'], mp_col, 'min') # Error induced minimum
        # radius
        elif mp_or_rp in ['radius'] and 'radius' in bounds:
            mask    &= build_mask(bounds['radius'], rp_col)
            mask_hi &= build_mask(bounds['radius'], rp_col, 'max')
            mask_lo &= build_mask(bounds['radius'], rp_col, 'min')
        # mass or radius
        elif mp_or_rp in ['both'] and 'mass' in bounds and 'radius' in bounds:
            mask    &= ( build_mask(bounds['mass'], mp_col) | build_mask(bounds['radius'], rp_col) )
            mask_hi &= ( build_mask(bounds['mass'], mp_col, 'max') | build_mask(bounds['radius'], rp_col, 'max') )
            mask_lo &= ( build_mask(bounds['mass'], mp_col, 'min') | build_mask(bounds['radius'], rp_col, 'min') )
        # If either radius or mass are not in the bounds, ignore that property and just use the other property for classification


        # period
        if p_or_a in ['period'] and 'period' in bounds:
            mask    &= build_mask(bounds['period'], p_col)
            mask_hi &= build_mask(bounds['period'], p_col, 'max')
            mask_lo &= build_mask(bounds['period'], p_col, 'min')
        # semi-major axis
        elif p_or_a in ['sma'] and 'sma' in bounds:
            mask    &= build_mask(bounds['sma'], a_col)
            mask_hi &= build_mask(bounds['sma'], a_col, 'max')
            mask_lo &= build_mask(bounds['sma'], a_col, 'min')
        # period or semi-major axis
        elif p_or_a in ['both'] and 'period' in bounds and 'sma' in bounds:
            mask    &= ( build_mask(bounds['period'], p_col) | build_mask(bounds['sma'], a_col) )
            mask_hi &= ( build_mask(bounds['period'], p_col, 'max') | build_mask(bounds['sma'], a_col, 'max') )
            mask_lo &= ( build_mask(bounds['period'], p_col, 'min') | build_mask(bounds['sma'], a_col, 'min') )

        if e in ['e'] and 'e' in bounds:
            mask   &= build_mask(bounds['e'], e_col)
            mask_hi &= build_mask(bounds['e'], e_col, 'max')
            mask_lo &= build_mask(bounds['e'], e_col, 'min')

        # counts
        n_central = mask.sum()
        n_hi = mask_hi.sum()
        n_lo = mask_lo.sum()

        err_plus  = n_hi - n_central
        err_minus = n_central - n_lo

        err_root_n = np.sqrt(n_central)

        # If err_plus > err_root_n, then use err_plus. Otherwise, use err_root_n
        err_plus = err_plus if err_plus > err_root_n else err_root_n
        err_minus = err_minus if err_minus > err_root_n else err_root_n

        results[name] = {
            "count": n_central,
            "err1": err_plus,
            "err2": err_minus,
        }

    # total & fractions
    #total = sum(r["count"] for r in results.values())
    total = results['Total']['count']
    tot_err = results['Total']['err1'] # err1 and err2 are the same for Total
    for r in results.values():
        if total > 0:
            frac = r["count"] / total
            frac_plus = np.sqrt( (r["err1"] / total)**2 + (r["count"] * tot_err / total**2)**2 ) # Now includes error on total counts [06/11/2025]
            frac_minus = np.sqrt( (r["err2"] / total)**2 + (r["count"] * tot_err / total**2)**2 ) # Now includes error on total counts [06/11/2025]
            #frac_plus  = (r["count"] + r["err1"]) / total - frac
            #frac_minus = frac - (r["count"] - r["err2"]) / total
        else:
            frac = frac_plus = frac_minus = 0.0
        r.update({"fraction": frac, "fracerr1": frac_plus, "fracerr2": frac_minus})

    return results


def pl_per_diff(df1, df2, planet_definitions):
    planets = list(planet_definitions.keys())
    per_diffs_dict = {}
    for planet in planets:
        n_pl1 = df1.loc[planet, 'count']
        n_pl2 = df2.loc[planet, 'count']
        #per_diff = np.abs(n_pl2 - n_pl1) / (0.5 * (n_pl1 + n_pl2))
        per_diff = np.abs(n_pl2 - n_pl1) / (n_pl1 + n_pl2)
        per_diffs_dict[planet] = per_diff
        # TODO: differentiate to get errors [15/06/2026]
    return per_diffs_dict