### Functions for histograms

# Dependencies:
import numpy as np
import pandas as pd
pd.options.mode.use_inf_as_na = True
import seaborn as sns
import matplotlib.pyplot as plt
#%matplotlib inline
from plotting.stats_analysis import general_results, stats_results

plt.rcParams.update({
    #'text.usetex': True, # Messes up because I do not have TeX installed
    # Use A&A font
    #'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14, 'xtick.labelsize': 14, 'ytick.labelsize': 14,
                     'legend.fontsize': 12, 'figure.titlesize': 14, 
                     'axes.facecolor': 'lightgrey',
                     'axes.grid': True, 'axes.axisbelow': True, # Put grid behind data
                     'lines.linewidth': 1.2, 'lines.markersize': 8, # Sets marker size for scatter plots but also possibly line plots
                    'lines.markeredgecolor': 'none',
                    'image.cmap': 'inferno_r', # default colormap
                    'xtick.direction': 'in', 'ytick.direction': 'in',
                    'xtick.major.size': 7, 'ytick.major.size':7, #default 3.5
                    'xtick.minor.size': 3, 'ytick.minor.size':3, #default 2
                    #'patch.edgecolor': 'none', 'patch.force_edgecolor': False, 
                    #'scatter.edgecolors': 'none', #edgecolors
                    #'scatter.s': 8, # default size
                     #'lines.linestyle': 'dashed', # does not work with rcParams (copilot comment: use plt.plot() instead)
                     #'lines.color': 'r',
                     })


#### Universal params:

#st_nrows = 4
#st_ncols = 2 
# #st_figsize = [12, 21]
#st_nrows, st_ncols = 3, 3
#st_figsize = [15, 15]
st_nrows, st_ncols = 2, 3
st_figsize = [8, 5]

#st_prop_locs = {
#    "st_logg": (0,0),
#    "log_st_mass": (0,1),
#    "log_st_teff": (1,0),
#    "log_st_lum": (1,1),
#    "st_mh": (2,0),
#    "NEA_st_feh": (2,1),
#    "log_distance": (3,0),
#    }

st_prop_locs = {
    "st_logg": (0,0),
    "log_st_mass": (0,1),
    "log_st_teff": (0,2),
    "log_st_lum": (1,0),
    "st_mh": (1,1),
    "log_distance": (1,2),
#    "NEA_st_feh": (2,0),
    }

st_labels = {
    "st_logg": "a",
    "log_st_mass": "b",
    "log_st_teff": "c",
    "log_st_lum": "d",
    "st_mh": "e",
    "log_distance": "f",
    #"NEA_st_feh": "g",
    }

# Figure sizes
# single column
# 2 cols, 2 rows (was used when share x and share y): 8, 8
# 3 cols, 2 rows: 8, 6
# 3 cols, 4 rows: 8, ?

# double column
# 6 cols, 2 rows: 16, 5 


#pl_nrows = 4
single_col_x_figsize = 8 
double_col_x_figsize = 16
#pl_figsize = [12, 16]

# For planet properties in 2 rows, 3 cols (mp, rp, ap, P, e, and i)
pl_nrows = 2
pl_ncols = 3 
pl_figsize = [8, 5]
pl_prop_locs = {
    "log_NEA_pl_masse": (0,0), # [27/03/2025]
    "log_NEA_pl_rade": (0,1),
    "log_NEA_pl_sma": (0,2),
    "log_NEA_pl_period": (1,0),
    "NEA_pl_e": (1,1),
    'NEA_pl_trueobliq': (1,2),
#    "log_NEA_pl_i": (1,2),
#    "NEA_pl_i": (1,2),
#    'log_NEA_pl_ratror': (2,0),
#    'NEA_pl_ratror': (2,0),    
#    'log_NEA_pl_trueobliq': (2,1),
#    'NEA_pl_trueobliq': (2,1),
#    'log_NEA_pl_insol': (2,2),
#    'log_NEA_pl_teq': (3,0),
#    "log_NEA_pl_dens": (3,1),
    }

# For all in one row, 6 cols, 1 row (mp, rp, ap, P, and e)
#pl_figsize = [16, 4] # for all in one row
#pl_prop_locs = {
#    "log_NEA_pl_masse": (0,0), # [27/03/2025]
#    "log_NEA_pl_rade": (0,1),
#    "log_NEA_pl_sma": (0,2),
#    "log_NEA_pl_period": (0,3),
#    "NEA_pl_e": (0,4),
#}



pl_labels = {
    "log_NEA_pl_masse": "a",
    "log_NEA_pl_rade": "b",
    "log_NEA_pl_sma": "c",
    "log_NEA_pl_period": "d",
    "NEA_pl_e": "e",
    'NEA_pl_trueobliq': "f",
#    "log_NEA_pl_i": "f",
#    "NEA_pl_i": "f",
#    'log_NEA_pl_ratror': "g",
#    'NEA_pl_ratror': "g",
#    'log_NEA_pl_trueobliq': "h",
#    'NEA_pl_trueobliq': "h",
#    'log_NEA_pl_insol': "i",
#    'log_NEA_pl_teq': "j",
#    "log_NEA_pl_dens": "k",
    }



#### Functions:

def scotts_formula(sigma, N):
    """
    Scott's formula for the bin width of a histogram.
    sigma: standard deviation of the data.
    N: number of data points.
    """
    return 3.49 * sigma / N**(1/3)



def get_bin_width(param, df, method='residuals', verbose=False):
    """
    Calculate the bin width for a histogram of a parameter.
    param: column name of the parameter.
    df: pandas DataFrame containing the parameter.
    method: method to calculate the bin width. Options are 'scotts' and 'residuals'.
    verbose: whether to print the bin width.

    Returns:
    bin_width: the bin width.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if param == 'log_NEA_st_age' or param == 'NEA_st_age': # [09/04/2026]
        age1 = df['NEA_st_age'] + df['NEA_st_ageerr1'] # +ve (or NaN)
        age2 = df['NEA_st_age'] + df['NEA_st_ageerr2'] # -ve (or NaN)
        age_diff = age1 - age2
        if param == 'log_NEA_st_age':
            log_age_diff = np.log10(age1) - np.log10(age2)
            bin_width = np.nanmedian(log_age_diff) 
        elif param == 'NEA_st_age':
            age_diff = age1 - age2
            bin_width = np.nanmedian(age_diff)

    #if method == 'scotts':
    elif method == 'scotts':
        bin_width = scotts_formula(np.nanstd(df[param]), len(df[param].dropna()))

    elif method == 'residuals':
        col = f"{param}_diff"

        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame")
        
        bin_width = np.nanstd(df[str(col)])
    
    elif method == 'errors':
        val1 = df[param] + df[f"{param}err1"] # +ve error (or NaN)
        val2 = df[param] + df[f"{param}err2"] # -ve error (or NaN)
        val_diff = val1 - val2
        #bin_width = np.nanstd(val_diff)
        # Set the bin width as the median of the error differences
        bin_width = np.nanmedian(val_diff)

    else:
        raise ValueError("method must be 'scotts', 'residuals', or 'errors'.")
    
    if verbose:
        print(f'Bin width for {param} via method {method}: {bin_width}')

    return bin_width



def st_param_plot_bin_widths(df, param_cols=None, method='all', verbose=False ):
    """"
    Calculate the bin widths for the histograms of the stellar parameters.
    df: pandas DataFrame containing the stellar parameters.
    param_cols: list of column names of the stellar parameters. Default is None: ["st_logg", "log_st_teff", "st_mh", "log_st_mass", "log_st_lum", "log_distance"]
    method: method to calculate the bin width. Options are 'all', 'scotts', and 'residuals'. Default is 'all'. 'all' will use the maximum of 'scotts' and 'residuals'.
    verbose: whether to print the bin widths.

    Returns:
    bin_widths: dictionary of the bin widths for each parameter.
    """

    if param_cols is None:
        param_cols = ["st_logg", "log_st_teff", "st_mh", "log_st_mass", "log_st_lum", "log_distance"]
    
    bin_widths = {}

    for col in param_cols:
        if method == 'all':
            # Get the bin widths for each parameter by taking the maximum between the residuals and Scotts method:
            bin_widths[col] = np.nanmax( [ get_bin_width(col, df, method=method, verbose=verbose) for method in ['residuals', 'scotts'] ] )
        elif method == 'residuals':
            bin_widths[col] = get_bin_width(col, df, method='residuals', verbose=verbose) # [24/03/2025]
        elif method == 'scotts':
            bin_widths[col] = get_bin_width(col, df, method='scotts', verbose=verbose)
        else:
            raise ValueError("method must be 'all', 'residuals', or 'scotts'.")

    # I don't have residuals for NEA_st_feh, so I have to use Scotts:
    #bin_widths["NEA_st_feh"] = get_bin_width(col, df, method='scotts', verbose=verbose)
    
    # The implementation of Scotts does not take the fact that the subsamples are different sizes into account, but idc

    if verbose:
        print(f'bin widths: {bin_widths}')

    return bin_widths



def get_nbins(param, df, low_psd_idx, amb_psd_idx, high_psd_idx, bin_width):
    """
    Given the bin widths, estimate the number of bins for a histogram."
    df: pandas Series or DataFrame."
    bin_width: desired width of the bins."
    """
    #return ceil( ( np.nanmax(df) - np.nanmin(df) ) / bin_width)

    min_val = np.nanmin( [ np.nanmin(df.loc[low_psd_idx, param]), np.nanmin(df.loc[amb_psd_idx, param]), np.nanmin(df.loc[high_psd_idx, param]) ] ) # [14/03/2025]
    max_val = np.nanmax( [ np.nanmax(df.loc[low_psd_idx, param]), np.nanmax(df.loc[amb_psd_idx, param]), np.nanmax(df.loc[high_psd_idx, param]) ] )

    nbins = round( ( np.abs(max_val - min_val) ) / bin_width) # 14/03/2025

    return nbins



def get_bin_edges(param, df, low_psd_idx, amb_psd_idx, high_psd_idx, bins, bin_type='nbins', verbose=False):

    # Find the minimum and maximum values of the parameter for the subsamples:
    min_val = np.nanmin( [ np.nanmin(df.loc[low_psd_idx, param]), np.nanmin(df.loc[amb_psd_idx, param]), np.nanmin(df.loc[high_psd_idx, param]) ] )
    max_val = np.nanmax( [ np.nanmax(df.loc[low_psd_idx, param]), np.nanmax(df.loc[amb_psd_idx, param]), np.nanmax(df.loc[high_psd_idx, param]) ] )

    # Get the number of bins:
    if bin_type == 'nbins':
        nbins = bins
    elif bin_type == 'bin_width':    
        nbins = get_nbins(param, df, low_psd_idx, amb_psd_idx, high_psd_idx, bin_width=bins)

    # Calculate the bin edges from nbins:
    bin_edges = np.linspace(min_val, max_val, nbins+1) # ALWAYS USE nbins+1 !!
    # Note [13/03/2025]: Linspace includes the start and stop values by default. But, if I add one more bin, I get better agreement... (even distance agrees). So, I use this version.

    if verbose:
        print("min_val:", min_val)
        print("max_val:", max_val)
        print("bin_edges:", bin_edges)

    return bin_edges



def st_param_histogram_1d_subplots(df, stats, low_psd_idx, amb_psd_idx, high_psd_idx, inc_all=False, inc_amb=False, legend_axis=(0,0), legend_loc='center left', show=True, verbose=False):
    # TODO: you could add stats=None and show_stats=True. If show_stats is True, then the stats will be printed on the plot.
    # TODO: you could add st_param_results_low, etc and show_results=False. If show_results is True, then means and errors will be printed on the plot.
    # You could just add the low_idx, amb_idx, and high_idx, then use them to calc stats and results, if they are not None and show_stats and/or show_results are True.
    
    log_bin_widths = st_param_plot_bin_widths(df, verbose=verbose)

    # Set the palette, hue order, and labels:
    palette = ['#648fff', '#ffb000', '#dc267f'] if inc_amb else ['#648fff', '#dc267f']
    #legend_labels = ["High", "Ambiguous", "Low"] if inc_amb else ["High", "Low"]
    legend_labels = ["High", "Ambiguous", "Low"] if inc_amb else ["High PSD", "Low PSD"]
    if inc_all:
        legend_labels.insert(0, "All")

    # Set the figure style:
    #sns.set(rc={'axes.facecolor':'white', 'figure.facecolor':(0,0,0,0)}, style='ticks')

    fig, ax = plt.subplots(nrows=4, ncols=2, sharey=False, figsize=[12, 21])

    # Increase spacing between subplots:
    fig.subplots_adjust(hspace=0.3, wspace=0.2)

    # Set the stat, whether to plot bin counts or proportions (normalised so sum(heights)=1):
    bin_stat = 'proportion' if inc_all else 'count'
    norm = True if inc_all else False

  
    # Plot the histograms:
    for param, ax_loc in st_prop_locs.items():

        nbins = get_nbins(param, df, low_psd_idx, amb_psd_idx, high_psd_idx, log_bin_widths[param])

        lower_edge = np.nanmin( [ np.nanmin(df.loc[low_psd_idx, param]), np.nanmin(df.loc[high_psd_idx, param]) ] )
        upper_edge = np.nanmax( [ np.nanmax(df.loc[low_psd_idx, param]), np.nanmax(df.loc[high_psd_idx, param]) ] )
        bin_edges = np.linspace(lower_edge, upper_edge, nbins+1) # I am not sure whether I should use nbins+1 or not

        # Plot the all class histogram:
        if inc_all:
            sns.histplot(data=df, x=param, stat=bin_stat, ax=ax[ax_loc], legend=False, color='k', element='step', fill=False, common_norm=norm, bins=bin_edges, label='All hosts')

        # High PSD subsample:
        sns.histplot(data=df.loc[high_psd_idx], x=param, ax=ax[ax_loc], legend=False, color=palette[-1], element="step", fill=False, common_norm=norm, stat=bin_stat, bins=bin_edges, alpha=0.8, label="High PSD")
        # Ambiguous PSD subsample:
        if inc_amb:
            sns.histplot(data=df.loc[amb_psd_idx], x=param, ax=ax[ax_loc], legend=False, color=palette[1], element="step", fill=False, common_norm=norm, stat=bin_stat, bins=bin_edges, alpha=0.8, label="Ambiguous PSD")
        # Low PSD subsample:
        sns.histplot(data=df.loc[low_psd_idx], x=param,  ax=ax[ax_loc], legend=False, color=palette[0], element="step", fill=False, common_norm=norm, stat=bin_stat, bins=bin_edges, alpha=0.8, label="Low PSD")
        
        # Annotate with the number of stars in each category:
        ax[ax_loc].text(0.98, 0.98, str(sum(~df[param].isna())), va='top', ha='right', transform=ax[ax_loc].transAxes, color='k' ) # All host stars with PSDs with non-NaN values for the parameter
        ax[ax_loc].text(0.98, 0.90, str(stats.loc["no_low_psd", param]), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette[0]) # Low PSD host stars
        ax[ax_loc].text(0.98, 0.82, str(stats.loc["no_high_psd", param]), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette[-1]) # High PSD host stars
        if inc_amb:
            ax[ax_loc].text(0.98, 0.74, str(stats.loc["no_amb_psd", param]), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette[1]) # Ambiguous PSD host stars

        # Annotate with the mean and error of the parameter:
        #ax[ax_loc].text(0.04, 0.98,'$\\mu_{{\\rm low}}={:.3f}\\pm{:.3f}$'.format(st_param_results_low.loc["mean", param], st_param_results_low.loc["err", param]), horizontalalignment='left', verticalalignment='top', transform=ax1[loc].transAxes)
        #ax[ax_loc].text(0.04, 0.90,'$\\mu_{{\\rm high}}={:.3f}\\pm{:.3f}$'.format(st_param_results_high.loc["mean", param], st_param_results_high.loc["err", param]), horizontalalignment='left', verticalalignment='top', transform=ax1[loc].transAxes)
        #if inc_amb:
        #    ax[ax_loc].text(0.04, 0.82,'$\\mu_{{\\rm amb}}={:.3f}\\pm{:.3f}$'.format(st_param_results_amb.loc["mean", param], st_param_results_amb.loc["err", param]), horizontalalignment='left', verticalalignment='top', transform=ax1[loc].transAxes)

        # Annotate with the KS test and AD test p-values:
        ax[ax_loc].text(0.04, 0.98,'$p_{\\rm KS}=%.3E$'%(stats.loc["ks_p_val", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)
        ax[ax_loc].text(0.04, 0.90,'$p_{\\rm AD}=%.3E$'%(stats.loc["ad_p_val", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)

        # Set the title / label:
        ax[ax_loc].set_title(labels[param], loc='left')

    # Formatting the legend:
    ax[legend_axis].legend(title='PSD', labels=legend_labels, loc=legend_loc)

    if show:
        plt.show()

    return fig, ax




def st_param_cdf_plots(df, stats, class_col="combined_class", inc_all=False, inc_amb=False, legend_axis=(0,0), legend_loc='center left', show=True):

    # Set the palette, hue order, and labels:
    palette = ['#648fff', '#ffb000', '#dc267f'] if inc_amb else ['#648fff', '#dc267f']
    legend_labels = ["High", "Ambiguous", "Low"] if inc_amb else ["High", "Low"]
    #hue_order = [4, 2, 0] if inc_amb else [4, 0] # 4 = High PSD, 2 = Ambiguous PSD, 0 = Low PSD (always)
    if inc_all:
        legend_labels.insert(0, "All")
    
    # Set the figure style:
    #sns.set(rc={'axes.facecolor':'white', 'figure.facecolor':(0,0,0,0)}, style='ticks')
    
    fig, ax = plt.subplots(nrows=4, ncols=2, sharey=True, figsize=[12, 21])

    # Increase spacing between subplots:
    fig.subplots_adjust(hspace=0.3, wspace=0.2)

    # Set the stat, whether to plot bin counts or proportions (normalised so sum(heights)=1):
    norm = True if inc_all else False

    # Plot the CDFs:
    for param, ax_loc in st_prop_locs.items():

        # Plot the combined class CDF:
        if inc_all:
            sns.histplot(data=df, x=param, stat='density', cumulative=True, ax=ax[ax_loc], legend=False, color='k', element='step', fill=False, common_norm=norm, label='All hosts')
        
        # Plot the PSD separated CDFs:
        sns.histplot(data=df, x=param, stat='density', cumulative=True, ax=ax[ax_loc], legend=False, hue=class_col, palette=palette, hue_order=hue_order, element="step", fill=False, common_norm=norm, alpha=0.8)# bins=nbins,

        # Annotate with the number of stars in each category:
        #ax[ax_loc].text(0.98, 0.98, str(sum(~df[param].isna())), va='top', ha='right', transform=ax[ax_loc].transAxes, color='k' ) # All host stars with PSDs with non-NaN values for the parameter
        ax[ax_loc].text(0.98, 0.98, str(stats.loc["no_low_psd", param]), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette[0]) # Low PSD host stars
        ax[ax_loc].text(0.98, 0.90, str(stats.loc["no_high_psd", param]), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette[-1]) # High PSD host stars
        if inc_amb:
            ax[ax_loc].text(0.98, 0.82, str(stats.loc["no_amb_psd", param]), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette[1]) # Ambiguous PSD host stars

        # Annotate with the KS test and AD test p-values:
        ax[ax_loc].text(0.04, 0.98,'$p_{\\rm KS}=%.3E$'%(stats.loc["ks_p_val", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)
        ax[ax_loc].text(0.04, 0.90,'$p_{\\rm AD}=%.3E$'%(stats.loc["ad_p_val", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)

        # Set the title / label:
        ax[ax_loc].set_title(labels[param], loc='left')

    # Formatting the legend:
    ax[legend_axis].legend(title='PSD', labels=legend_labels, loc=legend_loc)

    # Set y-axis limits:
    ax[ax_loc].set_ylim(0, 1)

    if show:
        plt.show()

    return fig, ax


##############################################################################################
### Single histogram function that is more customisable:
# Can plot 1D histograms or CDF plots.
# Could also be modified for planet plots (may have to set options for nrows, ncols, and figsize)

xlabels = {
    "st_logg": r"$\log g \, [\rm dex]$",
    "log_st_mass": r"$\log M_* \, [M_{\odot}]$",
    "log_st_teff": r"$\log T_{\rm eff} \, [\rm K]$",
    "log_st_lum": r"$\log L_* \, [L_{\odot}]$",
    "st_mh": "[M/H]",
    #"NEA_st_feh": r"$[Fe/H]$ \, [\rm dex]",
    "log_distance": r"$\log d \, [\rm pc]$",
    "log_NEA_pl_masse": r"$\log m_{\rm p} \, [M_{\oplus}]$",
    "log_NEA_pl_rade": r"$\log r_{\rm p} \, [R_{\oplus}]$",
    "log_NEA_pl_sma": r"$\log a_{\rm p} \, [\rm AU]$",
    "log_NEA_pl_period": r"$\log P \, [\rm days]$",
    "NEA_pl_e": r"$e$",
    #"log_NEA_pl_i": r"$\log i_{\rm p} \, [\rm deg]$",
    #"NEA_pl_i": r"$i_{\rm p} \, [\rm deg]$",
    #"NEA_pl_ratror": r"$r_{\rm p}/R_*$",
    #"log_NEA_pl_trueobliq": r"$\log \theta_{\rm p} \, [\rm deg]$",
    "NEA_pl_trueobliq": r"$\theta_{\rm p} \, [\rm deg]$",
    #"log_NEA_pl_insol": r"$\log S_{\rm p} \, [{\rm erg \, s^{-1} \, cm^{-2}}]$",
    #"log_NEA_pl_teq": r"$\log T_{\rm eq} \, [\rm K]$",
    #"log_NEA_pl_dens": r"$\log \rho_{\rm p} \, [\rm g \, cm^{-3}]$",
    }

ylabels = {'count': 'Count', 
           'density': 'Density', # Probability density 
           'proportion': 'Proportion'}

def param_subplots(df, type='star', class_col='combined_class', inc_all=False, inc_amb=False, stat='count', cumulative=False, legend_axis=(0,0), legend_loc='center left', show_counts=True, show_stats=None, show=True, verbose=False):

    """
    stat: 'count' (default), 'proportion' (bar heights sum to 1), or 'density' (area sums to 1)
    cumulative: Boolean. If True, then the histogram is cumulative. Default is False.
    show_stats: None, 'means', 'tests'
    """

    if type == 'star':
        log_bin_widths = st_param_plot_bin_widths(df, verbose=verbose)

    # Set the palette, hue order, and labels:
    palette = ['#dc267f', '#ffb000', '#648fff'] if inc_amb else ['#dc267f', '#648fff'] # Pink, orange, blue
    palette_dict = {'All': 'k', 4: '#dc267f', 2: '#ffb000', 0: '#648fff'} # Black, pink, blue, orange
    hue_order = [4, 2, 0] if inc_amb else [4, 0] # 4 = High PSD, 2 = Ambiguous PSD, 0 = Low PSD (always)
    # Note: it plots 4, then 2, then 0. The labels are saved in reverse order (0, 2, 4), so the legend has to be in that order too:
    legend_labels = ["Low", "Ambiguous", "High"] if inc_amb else ["Low PSD", "High PSD"]

    #sharey = False if (stat == 'count' or cumulative == False) else True
    sharey = False if (stat == 'count') else True
    if inc_all:
        legend_labels.insert(0, "All")

    # Set the figure style:
    #sns.set(rc={'axes.facecolor':'white', 'figure.facecolor':(0,0,0,0)}, style='ticks')

    # Set the figure features:
    nrows = st_nrows if type == 'star' else pl_nrows
    ncols = st_ncols if type == 'star' else pl_ncols
    figsize = st_figsize if type == 'star' else pl_figsize
    
    # Set the parameter locations and labels:
    prop_locs = st_prop_locs if type == 'star' else pl_prop_locs
    labels = st_labels if type == 'star' else pl_labels
    
    # Define the figure:
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols, sharey=sharey, figsize=figsize, dpi=300)

    # Increase spacing between subplots:
    fig.subplots_adjust(hspace=0.4, wspace=0.2)

    # Set the stat, whether to plot bin counts or proportions (normalised so sum(heights)=1):
    norm = True if inc_all else False

    # Indicies of PSD subsamples (for calculating annotations):
    low_psd_loc = df[df[class_col] == 0].index
    amb_psd_loc = df[df[class_col] == 2].index
    high_psd_loc = df[df[class_col] == 4].index

    # Replace infinity with NaN:
    df = df.replace([np.inf, -np.inf], np.nan)

    # Plot the histograms:
    for param, ax_loc in prop_locs.items():

        # Get bin start and ends:
        lower_edge = np.nanmin( [ np.nanmin(df.loc[low_psd_loc, param]), np.nanmin(df.loc[high_psd_loc, param]) ] )
        upper_edge = np.nanmax( [ np.nanmax(df.loc[low_psd_loc, param]), np.nanmax(df.loc[high_psd_loc, param]) ] )
        binrange = lower_edge, upper_edge
        # Checke whether there is a NaN in the range. Give warning if so. 
        # Skip to next iteration OR set binrange to None. [29/03/2025]
        if np.isnan(lower_edge) or np.isnan(upper_edge):
                print(f"Warning: NaN found in the range for {param}. Lower edge: {lower_edge}, Upper edge: {upper_edge}.")
                print("Setting binrange to None for this parameter.")
                binrange = None
                #continue

        # Get param bin width:
        if type == 'star':
            bin_width = log_bin_widths[param]
        else:
            bin_width = None

        # Plot the all class histogram:
        if inc_all:
            sns.histplot(data=df, x=param, stat=stat, cumulative=cumulative, ax=ax[ax_loc], binwidth=bin_width, binrange=binrange, legend=False, color='k', element='step', fill=False, common_norm=norm, label='All')

        # Plot the PSD separated CDFs:
        sns.histplot(data=df, x=param, stat=stat, cumulative=cumulative, ax=ax[ax_loc], binwidth=bin_width, binrange=binrange, legend=False, hue=class_col, palette=palette, hue_order=hue_order, element="step", fill=False, common_norm=norm, alpha=0.8)

        # Annotate with the number of stars in each category:
        if show_counts == True:
            #ax[ax_loc].text(0.98, 0.98, str(sum(~df[param].isna())), va='top', ha='right', transform=ax[ax_loc].transAxes, color=palette_dict['All'] ) # All host stars with PSDs with non-NaN values for the parameter
            #ax[ax_loc].text(0.98, 0.98, str(sum(~df.loc[low_psd_loc, param].isna())), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette_dict[0]) # Low PSD host stars
            #ax[ax_loc].text(0.98, 0.90, str(sum(~df.loc[high_psd_loc, param].isna())), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette_dict[4]) # High PSD host stars
            # While I am doing the sampling tests:
            ax[ax_loc].text(0.98, 0.12, str(sum(~df.loc[low_psd_loc, param].isna())), ha='right', va='bottom', transform=ax[ax_loc].transAxes, color=palette_dict[0]) # Low PSD host stars
            ax[ax_loc].text(0.98, 0.02, str(sum(~df.loc[high_psd_loc, param].isna())), ha='right', va='bottom', transform=ax[ax_loc].transAxes, color=palette_dict[4]) # High PSD host stars
            if inc_amb:
                ax[ax_loc].text(0.98, 0.82, str(sum(~df.loc[amb_psd_loc, param].isna())), ha='right', va='top', transform=ax[ax_loc].transAxes, color=palette_dict[2]) # Ambiguous PSD host stars
            
        
        # Annotate with the means and errors of the parameter:
        if show_stats == 'means':
            st_param_results_low = general_results(df.iloc[low_psd_loc], param)
            st_param_results_amb = general_results(df.iloc[amb_psd_loc], param)
            st_param_results_high = general_results(df.iloc[high_psd_loc], param)

            # Annotate with the mean and error of the parameter:
            ax[ax_loc].text(0.04, 0.98,'$\\mu_{{\\rm low}}={:.2f}\\pm{:.2f}$'.format(st_param_results_low.loc["mean", param], st_param_results_low.loc["err", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)
            ax[ax_loc].text(0.04, 0.90,'$\\mu_{{\\rm high}}={:.2f}\\pm{:.2f}$'.format(st_param_results_high.loc["mean",param], st_param_results_high.loc["err", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)
            if inc_amb:
                ax[ax_loc].text(0.04, 0.82,'$\\mu_{{\\rm amb}}={:.2f}\\pm{:.2f}$'.format(st_param_results_amb.loc["mean", param], st_param_results_amb.loc["err", param]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)

        # Annotate with the KS test and AD test p-values:
        elif show_stats == 'tests':
            stats = stats_results(param, df.loc[low_psd_loc, param], df.loc[amb_psd_loc, param], df.loc[high_psd_loc, param], type=type, verbose=False)
            ax[ax_loc].text(0.04, 0.98,'$p_{\\rm KS}=%.2E$'%(stats[param][4]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)
            ax[ax_loc].text(0.04, 0.90,'$p_{\\rm AD}=%.2E$'%(stats[param][6]), horizontalalignment='left', verticalalignment='top', transform=ax[ax_loc].transAxes)


        #### Formatting 

        # Set x-axis label:
        ax[ax_loc].set_xlabel(xlabels[param])
        # Set y-axis label:
        ax[ax_loc].set_ylabel(ylabels[stat])
        # TODO: you may not need to set the y-axis label for every subplot [23/08/2025]

        # x-axis limits
        ax[ax_loc].set_xlim(left=lower_edge, right=upper_edge) if binrange is not None else None

        # y-axis limits
        if stat == 'count':
            ax[ax_loc].set_ylim(bottom=0)
        elif (stat == 'density') and (cumulative == True):
            ax[ax_loc].set_ylim(bottom=0, top=1.01)
        elif (stat == 'proportion') and (cumulative == True):
            ax[ax_loc].set_ylim(bottom=0, top=1.01)

        # Set the title / label (a, b, c, etc.):
        ax[ax_loc].set_title(labels[param], loc='left', fontsize=16)

        # If planet, make the x-axis log: # [27/03/2025]
        #if type == 'planet':
        #    ax[ax_loc].set_xscale('log')

        # Grey background
        #ax[ax_loc].set_facecolor('lightgrey')

        # Add grid
        #ax[ax_loc].grid(True, which='both', alpha=0.6)

        # Increase the font size of the x and y labels:
        ax[ax_loc].tick_params(axis='both', which='major')


    # Add the legend to the first axis:
    #ax[legend_axis].legend(labels=legend_labels, loc=legend_loc, framealpha=0)
    # Annotate with the a legend (labels in respective colours):
    ax[legend_axis].text(0.04, 0.6, 'Low', ha='left', va='top', transform=ax[legend_axis].transAxes, color=palette_dict[0])
    ax[legend_axis].text(0.04, 0.5, 'High', ha='left', va='top', transform=ax[legend_axis].transAxes, color=palette_dict[4])


    # Tight_layout()
    #plt.tight_layout()

    if show:
        plt.show()

    return fig, ax