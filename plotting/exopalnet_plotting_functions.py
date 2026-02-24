### Functions for plotting exoplanet population plots e.g. m_p vs T (period) and e vs T

import numpy as np
import pandas as pd
pd.options.mode.use_inf_as_na = True

import matplotlib.pyplot as plt
from matplotlib import ticker, patches
import seaborn as sns
#%matplotlib inline

#from plotting.stats_analysis import general_results, HJ_GG_results, HJ_proportions
from preprocessing.analyse_errs import err_x_div_x_plus_y, ratio_err

# Set some global plotting parameters
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14, 'xtick.labelsize': 14, 'ytick.labelsize': 14,
                     'legend.fontsize': 14, 'figure.titlesize': 14, 
                     'axes.facecolor': 'lightgrey',
                     'axes.grid': True, 'axes.axisbelow': True,})

# Dictionary for planetary definitions (not used yet [11/07/2025])
planet_definitions = { # mass [M_Earth], radius [R_Earth], period [days]
    'Rocky': {'mass': [0, 10], 'radius': [0, 3]}, # mass or radius within these bounds
    'Neptune': {'mass': [10, 50], 'radius': [3, 8]}, # mass or radius within these bounds
    'Gas Giant': {'mass': [100, 8000], 'radius': [12, 42]}, # Max mass set as min BD mass. The radius limit is just set to a large radius 
    'Hot Jupiter': {'mass': [100, 20000], 'radius': [12, 42], 'period': [0, 10], 'sma': [0, 0.2]}, 
    'Warm Jupiter': {'mass': [100, 20000], 'radius': [12, 42], 'period': [], 'sma': []},
    'Cold Jupiter': {'mass': [100, 20000], 'radius': [12, 42], 'period': [], 'sma': []},
    'Plot Limits': {'mass': [0.1, 10000], 'radius': [0.3, 42], 'period': [0.1, 100000], 'sma': []}, # max period 1e9 includes all data but very squished
}
             

def hj_gg_results(df, mass_col='NEA_pl_masse', T_col='NEA_pl_period', max_T=10, min_mass=100):
    """
    Function to calculate the results for the HJ and GG populations.
    """

    # Note: err2 is the -ve error and in the NEA, it is negative.
    # You may want to change to absolute values at some point, and change some of the + s below to - s.

    # Count the total number of planets before filtering:
    n_all_0 = len(df)

    # Total number of planets with T and mass:
    T_m_loc = df[ (df[T_col].notna()) & (df[mass_col].notna()) ].index
    n_all_1 = len(T_m_loc)

    # Get rid of anything without values or errors:
    df = df[ df[T_col].notna() & df[mass_col].notna() & df[f'{T_col}err1'].notna() & df[f'{T_col}err2'].notna() & df[f'{mass_col}err1'].notna() & df[f'{mass_col}err2'].notna() ]
    n_all_2 = len(df)

    # "Rocky(ish)" planets:
    # mass < 10 M_earth
    max_rocky_mass = 10
    rocky_idx = df[  (df[mass_col] < max_rocky_mass) ].index
    min_rocky_idx = df [ df[mass_col] + df[f'{mass_col}err1'] < max_rocky_mass ].index
    max_rocky_idx = df [ df[mass_col] + df[f'{mass_col}err2'] < max_rocky_mass ].index
    n_rocky = len(rocky_idx)
    n_rockyerr2 = len(min_rocky_idx) - n_rocky # -ve error (err2)
    n_rockyerr1 = len(max_rocky_idx) - n_rocky # +ve error (err1)

    # Super-Earths: mass > 2 M_earth, mass < 10 M_earth
    
    # Mini-Neptunes:

    # HJ population:
    # period <= 10 days, mass > 10 M_earth, e < 0.9
    hj_idx = df[ (df[T_col] <= max_T) & (df[mass_col] > min_mass) ].index # Indices of HJs
    hj_min_idx = df [ ( df[T_col] + df[f'{T_col}err1'] <= max_T )  & ( df[mass_col] + df[f'{mass_col}err2'] > min_mass) ].index # Indices of minimum number of HJs
    hj_max_idx = df [ ( df[T_col] + df[f'{T_col}err2'] <= max_T )  & ( df[mass_col] + df[f'{mass_col}err1'] > min_mass) ].index # Indices of maximum number of HJs
    n_hj = len(hj_idx)
    n_hjerr2 = len(hj_min_idx) - n_hj
    n_hjerr1 = len(hj_max_idx) - n_hj

    # (C)J population (Jupiters and cooler):
    # period > 10 days, mass > 100 M_earth
    cj_idx = df[ (df[T_col] > max_T) & (df[mass_col] > min_mass) ].index
    cj_min_idx = df[ (df[T_col] + df[f'{T_col}err2'] > max_T) & (df[mass_col] + df[f'{mass_col}err2'] > min_mass) ].index
    cj_max_idx = df[ (df[T_col] + df[f'{T_col}err1'] > max_T) & (df[mass_col] + df[f'{mass_col}err1'] > min_mass) ].index
    n_cj = len(cj_idx)
    n_cjerr2 = len(cj_min_idx) - n_cj
    n_cjerr1 = len(cj_max_idx) - n_cj

    # Total GG population:
    # mass > 10 M_earth
    gg_idx = df[ df[mass_col] >= min_mass ].index
    min_gg_idx = df[ df[mass_col] + df[f'{mass_col}err2'] >= min_mass ].index
    max_gg_idx = df[ df[mass_col] + df[f'{mass_col}err1'] >= min_mass ].index
    n_gg = len(gg_idx)
    n_ggerr2 = len(min_gg_idx) - n_gg
    n_ggerr1 = len(max_gg_idx) - n_gg

    # Ratios:
    rocky_all_ratio = n_rocky / n_all_2 if n_all_2 > 0 else np.nan
    hj_all_ratio = n_hj / n_all_2 if n_all_2 > 0 else np.nan
    cj_all_ratio = n_cj / n_all_2 if n_all_2 > 0 else np.nan
    gg_all_ratio = n_gg / n_all_2 if n_all_2 > 0 else np.nan
    rocky_gg_ratio = n_rocky / n_gg if n_cj > 0 else np.nan
    hj_gg_ratio = n_hj / n_gg if n_gg > 0 else np.nan
    hj_cj_ratio = n_hj / n_cj if n_cj > 0 else np.nan
    
    # Ratio errors:
    rocky_all_ratioerr1 = n_rockyerr1 / n_all_2 if n_all_2 > 0 else np.nan 
    rocky_all_ratioerr2 = n_rockyerr2 / n_all_2 if n_all_2 > 0 else np.nan
    gg_all_ratioerr1 = n_ggerr1 / n_all_2 if n_all_2 > 0 else np.nan
    gg_all_ratioerr2 = n_ggerr2 / n_all_2 if n_all_2 > 0 else np.nan
    hj_all_ratioerr1 = n_hjerr1 / n_all_2 if n_all_2 > 0 else np.nan # n_all_2 does not have an error, so we just use the error from n_hj
    hj_all_ratioerr2 = n_hjerr2 / n_all_2 if n_all_2 > 0 else np.nan
    cj_all_ratioerr1 = n_cjerr1 / n_all_2 if n_all_2 > 0 else np.nan
    cj_all_ratioerr2 = n_cjerr2 / n_all_2 if n_all_2 > 0 else np.nan
    rocky_gg_ratioerr1 = ratio_err(n_rocky, n_gg, n_rockyerr1, n_ggerr1)
    rocky_gg_ratioerr2 = - ratio_err(n_rocky, n_gg, n_rockyerr2, n_ggerr2)
    hj_gg_ratioerr1 = ratio_err(n_hj, n_gg, n_hjerr1, n_ggerr1)
    hj_gg_ratioerr2 = - ratio_err(n_hj, n_gg, n_hjerr2, n_ggerr2)
    hj_cj_ratioerr1 = ratio_err(n_hj, n_cj, n_hjerr1, n_cjerr1)
    hj_cj_ratioerr2 = - ratio_err(n_hj, n_cj, n_hjerr2, n_cjerr2)
    
 
    # Collate results:
    #results = {
        # Counts, -ve err, +ve err:
    #    'n_rocky': [n_rocky, n_rockyerr1, n_rockyerr2],
    #    'n_hj': [n_hj, n_hjerr1, n_hjerr2],
    #    'n_cj': [n_cj, n_cjerr1, n_cjerr2],
    #    'n_gg': [n_gg, n_ggerr1, n_ggerr2], 
    #    'n_all': [n_all, None, None], # No errors for all planets

        # Ratios, -ve err, +ve err:
    #    'rocky_gg_ratio': [rocky_gg_ratio, rocky_gg_ratioerr1, rocky_gg_ratioerr2],
    #    'rocky_all_ratio': [rocky_all_ratio, rocky_all_ratioerr1, rocky_all_ratioerr2],
    #    'hj_cj_ratio': [hj_cj_ratio, hj_cj_ratioerr1, hj_cj_ratioerr2],
    #    'hj_gg_ratio': [hj_gg_ratio, hj_gg_ratioerr1, hj_gg_ratioerr2],
    #    'hj_all_ratio': [hj_all_ratio, hj_all_ratioerr1, hj_all_ratioerr2],
    #    'cj_all_ratio': [cj_all_ratio, cj_all_ratioerr1, cj_all_ratioerr2],
    #    'gg_all_ratio': [gg_all_ratio, gg_all_ratioerr1, gg_all_ratioerr2],
    #}

    results = {
        # Counts:
        'n_all_0': n_all_0, # Number of planets before filtering
        'n_all_1': n_all_1, # Number of planets with T and mass
        'n_all_2': n_all_2, # Number of planets after filtering (with T and mass, and errors)
        'n_rocky': n_rocky, 
        'n_rockyerr1': n_rockyerr1,
        'n_rockyerr2': n_rockyerr2,
        'n_gg': n_gg,
        'n_ggerr1': n_ggerr1,
        'n_ggerr2': n_ggerr2,
        'n_hj': n_hj,
        'n_hjerr1': n_hjerr1,
        'n_hjerr2': n_hjerr2,
        'n_cj': n_cj,
        'n_cjerr1': n_cjerr1,
        'n_cjerr2': n_cjerr2,
        
        # Ratios:
        'rocky_all': rocky_all_ratio,
        'rocky_allerr1': rocky_all_ratioerr1,
        'rocky_allerr2': rocky_all_ratioerr2,
        'gg_all': gg_all_ratio,
        'gg_allerr1': gg_all_ratioerr1,
        'gg_allerr2': gg_all_ratioerr2,
        'hj_all': hj_all_ratio,
        'hj_allerr1': hj_all_ratioerr1,
        'hj_allerr2': hj_all_ratioerr2,
        'cj_all': cj_all_ratio,
        'cj_allerr1': cj_all_ratioerr1,
        'cj_allerr2': cj_all_ratioerr2,
        'rocky_gg': rocky_gg_ratio, 
        'rocky_ggerr1': rocky_gg_ratioerr1, 
        'rocky_ggerr2': rocky_gg_ratioerr2,
        'hj_gg': hj_gg_ratio,
        'hj_ggerr1': hj_gg_ratioerr1,
        'hj_ggerr2': hj_gg_ratioerr2,
        'hj_cj': hj_cj_ratio,
        'hj_cjerr1': hj_cj_ratioerr1,
        'hj_cjerr2': hj_cj_ratioerr2,


        # Indicies:
        'rocky_idx': rocky_idx,
        'hj_idx': hj_idx,
        'cj_idx': cj_idx,
        'gg_idx': gg_idx,
    }

    return results


### Calculate the values +/- the erros for the exoplanet populations, for the consistency checks
### NOT USED
def sigma_analysis(x: float, dx: float, level: int = 3):
    """"Function to calculate the values +/- the errors for the exoplanet populations.
    Args:
        x: Value.
        dx: Error.
        level: Maximum multiplier for the error. Default is 3.
    
    Returns:
        dict: Dictionary with the values +/- i * error for i = 1, 2, ..., level.
    """

    dict = {'positive': [], 'negative': []}
    for i in range(1, level+1):
        sigma_positive = x + i*dx
        sigma_negative = x - i*dx
        dict['positive'].append(sigma_positive)
        dict['negative'].append(sigma_negative)
    
    return dict


from math import sqrt
### Function for consistency checks
def consistency_check(x: float, dx: float, y: float, dy: float, levels: list = [1, 2, 3]):
    """Function to check the consistency of two values with their errors.
    
    Args:
        x: Value 1.
        dx: Error 1.
        y: Value 2.
        dy: Error 2.
        level: Maximum multiplier for the error. Default is 3.
    
    Returns:
        bool: True if the values are consistent, False otherwise.
    """
    
    # Calculate the absolute difference between the two populations
    delta = abs(x - y)

    dict = {}
    for i in levels:

        # Calculate the equality:
        equality = i * sqrt(dx**2 + dy**2)

        # Check if the absolute difference is less than the equality:
        if delta < equality:
            check = True
        elif delta >= equality:
            check = False
        else:
            raise ValueError("Invalid values for x, dx, y, and/or dy. Please check the inputs.")
        
        dict[i] = [delta, equality, check]
    
    return dict


### Plotting mp vs T (period)

figsize_inc_amb = [21, 7] # [16 ,5] ~Used for host star AP comparison plots
figsize_exc_amb = [14, 7] # [10, 5] ~Used for host star AP comparison plots

palette_inc_amb = ['#648fff', '#ffb000', '#dc267f'] # Blue, orange, pink
palette_exc_amb = ['#648fff', '#dc267f'] # Blue, pink

min_gg_mass = 100
max_gg_mass = 20000 # BD mass

min_hj_T = 0
max_hj_T = 10 # days

solar_system = {
    # Name: [(T, mass), ha],
    #'Mercury': [(88, 0.055), 'center'],
    'Venus': [(225, 0.815), 'right'],
    'Earth': [(365, 1), 'left'],
    'Mars': [(687, 0.107), 'left'],
    'Jupiter': [(4333, 317.8), 'left'],
    'Saturn': [(10759, 95.2), 'left'],
    }

labels_inc_amb = ['a: Low PSD', 'b: Amb PSD', 'c: High PSD']
labels_exc_amb = ['a: Low PSD', 'b: High PSD']
psd_labels_inc_amb = ['Low PSD', 'Amb PSD', 'High PSD']
psd_labels_exc_amb = ['Low PSD', 'High PSD']

axes_labels = {
    'NEA_pl_period': r'Period [days]',
    'NEA_pl_masse': r'Mass [M$_\oplus$]',
    'NEA_pl_e': r'Eccentricity',
    'NEA_pl_rade': r'Radius [R$_\oplus$]',
    'NEA_pl_insol': r'Insolation [S$_\oplus$]',
    'NEA_pl_sma': r'Semi-major axis [AU]',
}

axes_limits = {
    'NEA_pl_period': [None, None],
    'NEA_pl_masse': [0.1, 10000],
    'NEA_pl_e': [None, None], # e > 1 is open (I think)
    'NEA_pl_rade': [None, None],
    'NEA_pl_insol': [None, None],
    'NEA_pl_sma': [None, None], 
}




def pl_scatter_plots(df, x='NEA_pl_period', y='NEA_pl_masse', class_col='combined_class', inc_amb=False, show_counts=True, show_pops=True, colour_code='class', type='scatter', show=True, verbose=False):
    
    #### Define parameters for dividing up planet populations
    # Define column headings for planet population checks:
    mass_col = 'NEA_pl_masse'
    T_col = 'NEA_pl_period'

    # Define gas giants and hot Jupiters:
    min_gg_mass = 100
    max_gg_mass = 20000 # BD mass
    min_hj_T = 0
    max_hj_T = 10 # days

    #### Filter the data
    # Get rid of anything without x and y values:
    drop_idx_1 = df[ df[x].isna() | df[y].isna() ].index
    df.drop(drop_idx_1, axis=0, inplace=True)

    # If you want to do a errorbar plot, you also need errors:
    if type == 'errorbar':
        drop_idx_2 = df[ df[f'{x}err1'].isna() | df[f'{x}err2'].isna() | df[f'{y}err1'].isna() | df[f'{y}err2'].isna() ].index
        df.drop(drop_idx_2, axis=0, inplace=True)
    
    # If you want to display the ratios of the different planet populations, you need to have the masses, periods, and errors:
    if show_pops:
        drop_idx_3 = df[ df[T_col].isna() | df[f'{T_col}err1'].isna() | df[f'{T_col}err2'].isna() # I need the mass and period for Rocky and HJ ratios
            | df[mass_col].isna() | df[f'{mass_col}err1'].isna() | df[f'{mass_col}err2'].isna() ].index
        df.drop(drop_idx_3, axis=0, inplace=True)

    #### Set up the figure
    # Set style here:
    sns.set(rc={'axes.facecolor':'white', 'figure.facecolor':(0,0,0,0)}, style='ticks')
    sns.set_context("poster")
    
    # Figure parameters:
    ncols = 3 if inc_amb else 2
    figsize = figsize_inc_amb if inc_amb else figsize_exc_amb
    classes = [0, 2, 4] if inc_amb else [0, 4]
    labels = labels_inc_amb if inc_amb else labels_exc_amb

    if colour_code == 'class':
        hue = None
        hue_order = None
        palette = palette_inc_amb if inc_amb else palette_exc_amb
        legend=False
    elif colour_code == 'pops':
        # Make a palette of brown (rocky), blue (HJ), and green (CG):
        palette = ['#8B4513', '#1E90FF', '#228B22', '#84228b', 'k'] # Brown, blue, green, purple, black
        hue = 'pops'
        hue_order = ['Rocky', 'HJ', 'CJ', 'GG', 'no']
        legend=True
        # Create a new column in the dataframe for the populations and set it to 'no' to start with:
        df.loc[:, 'pops'] = 'no'

    # Define the figure:
    fig, ax = plt.subplots(nrows=1, ncols=ncols, sharex=True, sharey=True, figsize=figsize, tight_layout=True)

    #### Plot the data:
    for i, no in enumerate(classes):
        
        if x == 'NEA_pl_period' and y == 'NEA_pl_masse':
            
            # Make the HJ box (has to be re-made for each axes):
            hj_box_mT = patches.Rectangle( xy=(min_hj_T, min_gg_mass), width=max_hj_T, height= max_gg_mass-min_gg_mass, linestyle='--', linewidth=1, edgecolor='black', fill=False, label=None)
            
            # Deliniate HJ region (Moved 08/04/2025): 
            ax[i].add_patch(hj_box_mT)
            ax[i].annotate("Hot Jupiters", (max_hj_T, min_gg_mass), color='black', fontsize=20, rotation='vertical', ha='left', va='bottom')
            
            # Add Venus, Earth, Mars, and Jupiter to the plots (Moved 08/04/2025):
            for planet, [(T, mass), ha] in solar_system.items():
                ax[i].scatter(T, mass, color='black', s=50, marker='o', label=None)
                ax[i].annotate(planet, (T, mass), color='black', fontsize=20, ha=ha, va='bottom')
                # Note: maybe this cannot be done before setting the scales

        # Format axes scales:

        # Format ticks:

        # Assign the planets to theur respective populations:
        if colour_code == 'pops' or show_pops:
            pl_pop_results = hj_gg_results(df[df[class_col] == no])

        # Add the planet types to the df:
        if colour_code == 'pops':
            df.loc[pl_pop_results['rocky_idx'], 'pops'] = 'Rocky'
            df.loc[pl_pop_results['gg_idx'], 'pops'] = 'GG'
            df.loc[pl_pop_results['hj_idx'], 'pops'] = 'HJ'
            df.loc[pl_pop_results['cj_idx'], 'pops'] = 'CJ'
            
        # Scatterplot:
        if type == 'scatter':
            f = sns.scatterplot(data=df[df[class_col] == no], x=x, y=y, color=palette[i], ax=ax[i], legend=legend, size=2, alpha=0.5, edgecolor=None, hue=hue, hue_order=hue_order, palette=palette)
        elif type == 'errorbar':
            f = ax[i].errorbar(x=df[df[class_col] == no][x], y=df[df[class_col] == no][y], 
                            xerr=[ df[df[class_col] == no][f'{x}err2'], df[df[class_col] == no][f'{x}err1'] ],
                            yerr=[df[df[class_col] == no][f'{y}err2'], df[df[class_col] == no][f'{y}err1']  ],
                            fmt='none', color=palette[i], elinewidth=0.8, capsize=3, capthick=1)

        # Labels:
        ax[i].set(xlabel=axes_labels[x], ylabel = axes_labels[y], facecolor='white') #, fontsize=22
        ax[i].set_title(labels[i], loc='left', fontsize=22, fontweight='bold')

        # Deliniate HJ region:

        # Annotate with the total number of planets and population proportions:
        # TODO: if show_pops is False, just add in the toatl number with x and y params


        if show_pops:
            pl_pop_results = hj_gg_results(df[df[class_col] == no])
            ax[i].annotate( 'Total: {0}'.format(pl_pop_results['n_all_2']), xy=(0.02, 0.17), xycoords='axes fraction', ha='left', va='bottom', fontsize=20, color='k')
            ax[i].annotate( r'Rocky/Total: ${:.2f}^{{+{:.2f}}}_{{{:.2f}}}$'.format(pl_pop_results['rocky_all'], pl_pop_results['rocky_allerr1'], pl_pop_results['rocky_allerr2']), xy=(0.02, 0.09), xycoords='axes fraction', ha='left', va='bottom', fontsize=20)
            ax[i].annotate( r'HJ/Total: ${:.2f}^{{+{:.2f}}}_{{{:.2f}}}$'.format(pl_pop_results['hj_all'], pl_pop_results['hj_allerr1'], pl_pop_results['hj_allerr2']), xy=(0.02, 0.01), xycoords='axes fraction', ha='left', va='bottom', fontsize=20)

        # Add Venus, Earth, Mars, and Jupiter to the plots:

        # Format axes scales (Moved 08/04/2025):
        ax[i].set_xscale('log')
        ax[i].xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax[i].xaxis.set_minor_locator(ticker.LogLocator(base=10.0, numticks=10, subs='auto'))
        
        ax[i].set_yscale('log')
        ax[i].yaxis.set_major_formatter(ticker.ScalarFormatter())
        ax[i].yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs='auto', numticks=10)) # seems to alredy be done by default

        # Format ticks (Moved 08/04/2025):
        #ax[i].tick_params(axis='both', which='both', direction='in', length=10, width=2)

    # Axes limits:
    plt.xlim(axes_limits[x])
    plt.ylim(axes_limits[y])

    if show:
        # Show the plot:
        plt.show()

    return fig, ax



def n_pl_per_system_hist(df, class_col='combined_class', inc_amb=False, show=True, verbose=False):
    """
    Function to plot the number of planets per system histogram.
    """

    # Set style here:
    sns.set(rc={'axes.facecolor':'white', 'figure.facecolor':(0,0,0,0)}, style='ticks')
    #sns.set_context("poster")

    # Figure parameters:
    figsize = (6, 5)
    hue_order = [4, 2, 0] if inc_amb else [4, 0]
    legend_labels = ["Low", "Ambiguous", "High"] if inc_amb else ["Low", "High"]
    palette = palette_inc_amb[::-1] if inc_amb else palette_exc_amb[::-1]
    stat = 'density'
    pnum_col = 'sy_pnum_x'

    # Define the figure:
    fig, ax = plt.subplots(nrows=1, ncols=1, sharex=True, sharey=True, figsize=figsize, tight_layout=True)

    # Plot the data:
    f = sns.histplot(data=df, x=pnum_col, binwidth=1, stat=stat, common_norm=True, ax=ax, legend=True, hue=class_col, hue_order=hue_order, element='step', fill=False, palette=palette, alpha=0.6, linewidth=2)

    # Labels:
    ax.set_xlabel(r'Number of planets per system', fontsize=18)
    ax.set_ylabel(r'Density', fontsize=18)
    
    # Format ticks:
    ax.tick_params(axis='both', which='both', direction='in', length=10, width=2, labelsize=16)
    ax.set_xlim( np.nanmin(df[pnum_col]), np.nanmax(df[pnum_col]) )

    # Legend:
    ax.legend(title='PSD', labels=legend_labels, loc='upper right', fontsize=16, title_fontsize=18)

    # Number of planets in each group:
    for i, no in enumerate(hue_order):
        n_pl = sum( df.loc[ df[class_col].dropna().index, class_col ] == no ) # Row == no returns a boolean, so we sum to get the number of rows where true
        # Annotate the bottom left of the plot, from bottom up (high psd -> low psd at the top):
        ax.annotate( f'{n_pl}', xy=(0.02, 0.02+i*0.05), xycoords='axes fraction', ha='left', va='bottom', fontsize=16, color=palette[i])

    if show:
        # Show the plot:
        plt.show()

    return fig, ax