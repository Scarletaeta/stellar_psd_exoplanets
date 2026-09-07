# Palette
def get_palette(inc_amb):
    return ['#dc267f', '#ffb000', '#648fff'] if inc_amb else ['#dc267f', '#648fff']

figsize_3_1 = (16, 5)

single_col_x = 8
double_col_x = 16
IBM_palette2 = ['#648fff', '#dc267f']
IBM_palette3 = ['#648fff', '#ffb000', '#dc267f']

# Label dictionaries
st_labels = {
    "st_logg": "a",
    "log_st_mass": "b",
    "log_st_teff": "c",
    "log_st_lum": "d",
    "st_mh": "e",
    "log_distance": "f",
}

pl_labels = {
    "log_NEA_pl_masse": "a",
    "log_NEA_pl_rade": "b",
    "log_NEA_pl_sma": "c",
    "log_NEA_pl_period": "d",
    "NEA_pl_e": "e",
    "log_NEA_pl_i": "f",
    "NEA_pl_ratror": "g",
    "NEA_pl_trueobliq": "h",
    "log_NEA_pl_insol": "i",
    "log_NEA_pl_teq": "j",
    "log_NEA_pl_dens": "k",
}

xlabels = {
    "st_logg": r"$\log g \, [\rm dex]$",
    "log_st_mass": r"$\log M_* \, [M_{\odot}]$",
    "log_st_teff": r"$\log T_{\rm eff} \, [\rm K]$",
    "log_st_lum": r"$\log L_* \, [L_{\odot}]$",
    "st_mh": "[M/H]",
    "log_distance": r"$\log d \, [\rm pc]$",
    "log_NEA_pl_masse": r"$\log m_{\rm p} \, [M_{\oplus}]$",
    "log_NEA_pl_rade": r"$\log r_{\rm p} \, [R_{\oplus}]$",
    "log_NEA_pl_sma": r"$\log a_{\rm p} \, [\rm AU]$",
    "log_NEA_pl_period": r"$\log P \, [\rm days]$",
    "NEA_pl_e": r"$e$",
    "log_NEA_pl_i": r"$\log i_{\rm p} \, [\rm deg]$",
    "NEA_pl_ratror": r"$r_{\rm p}/R_*$",
    "NEA_pl_trueobliq": r"$\theta_{\rm p} \, [\rm deg]$",
    "log_NEA_pl_insol": r"$\log S_{\rm p}$",
    "log_NEA_pl_teq": r"$\log T_{\rm eq} \, [\rm K]$",
    "log_NEA_pl_dens": r"$\log \rho_{\rm p} \, [\rm g cm^{-3}]$",
    "NEA_st_age": "Stellar age [Gyr]"
}

xlabels_non_log = {
    'NEA_pl_masse': r'$m_p \, [M_\oplus]$',
    'NEA_pl_rade': r'$r_p \, [R_\oplus]$',
    "NEA_pl_sma": r"$a_p \, [\rm AU]$",
    'NEA_pl_period': r'P \, [\rm days]',
    "NEA_pl_e": r"$e$",
    "NEA_pl_i": "Inclination [deg]",
    "NEA_pl_ratror": "Planet radius / Stellar radius",
    "NEA_pl_trueobliq": "Obliquity [deg]",
    'NEA_pl_insol': r'Insolation \, [S_\oplus]',
    "NEA_pl_teq": "Equilibrium temperature [K]",
    "NEA_pl_dens": r"Density \, [g/cm$^{3}$]",
    "NEA_st_age": "Stellar age [Gyr]",
    "frac": "HJ fraction",
}

xlabels_log10 = {
    'NEA_pl_masse': r'$\log m_p \, [M_\oplus]$',
    'NEA_pl_rade': r'$\log r_p \, [R_\oplus]$',
    "NEA_pl_sma": r"$\log a_p \, [{\rm AU}]$",
    'NEA_pl_period': r'$\log P \, [{\rm days}]$',
    "NEA_pl_e": r"$e$",
    "NEA_pl_i": "Inclination [deg]",
    "NEA_pl_ratror": "Planet radius / Stellar radius",
    "NEA_pl_trueobliq": "Obliquity [deg]",
    'NEA_pl_insol': r'Insolation \, [S_\oplus]',
    "NEA_pl_teq": "Equilibrium temperature [K]",
    "NEA_pl_dens": r"Density \, [g/cm$^{3}$]",
    "NEA_st_age": r"$\log{\tau} \, \mathrm[Gyr]$"
}


##### From generating_subsamples.ipynb

xlabels = {
    # For HR diagrams etc (non-log)
    "st_lum": r"$L_*$ [L$_\odot$]",
    "st_teff": r"$T_{\rm eff}$ [K]",
    
    # For CDFs and hists (logged)
    "st_logg": r"$\log{g} \ [\rm dex]$",
    "log_st_mass": r"$\log{M_*} \ [M_{\odot}]$",
    "log_st_teff": r"$\log{T_{\rm eff}} \ [\rm K]$",
    "log_st_lum": r"$\log{L_*} \ [L_{\odot}]$",
    "st_mh": "[M/H]",
    "st_feh": "[Fe/H]",
    #"NEA_st_feh": r"$[Fe/H]$ \, [\rm dex]",
    "log_distance": r"$\log d \ [\rm pc]$",

    # For planet population plots (non-log)
    'NEA_pl_period': r'Period [days]',
    'NEA_pl_masse': r'Mass [M$_\oplus$]',
    'NEA_pl_rade': r'Radius [R$_\oplus$]',
    'NEA_pl_insol': r'Insolation [S$_\oplus$]',
    'NEA_pl_sma': r'Semi-major axis [AU]',

    # For CDFs and histograms (logged)
    "log_NEA_pl_masse": r"$\log m_{\rm p} \ [M_{\oplus}]$",
    "log_NEA_pl_rade": r"$\log r_{\rm p} \ [R_{\oplus}]$",
    "log_NEA_pl_sma": r"$\log a_{\rm p} \ [\rm AU]$",
    "log_NEA_pl_period": r"$\log P \ [\rm days]$",
    "NEA_pl_e": r"$e$",
    "log_NEA_pl_i": r"$\log i_{\rm p} \ [\rm deg]$",
    "NEA_pl_i": r"$i_{\rm p} \, [\rm deg]$",
    "NEA_pl_ratror": r"$r_{\rm p}/R_*$",
    "log_NEA_pl_trueobliq": r"$\log \theta_{\rm p} \, [\rm deg]$",
    "NEA_pl_trueobliq": r"$\theta_{\rm p} \, [\rm deg]$",
    "log_NEA_pl_insol": r"$\log S_{\rm p} \, [\rm erg \, s^{-1} \, cm^{-2}]$",
    "log_NEA_pl_teq": r"$\log T_{\rm eq} \, [\rm K]$",
    "log_NEA_pl_dens": r"$\log \rho_{\rm p} \, [\rm g cm^{-3}]$",
    "frac": "HJ fraction",
    }


solar_system = {
    # Name: {period [days], sma [AU], mass [M_E], radius [R_E], ha, va},
    # volumetric mean mass, volumetric mean radius
    #'Mercury': [(88, 0.055), 'center'],
    'Venus': {'period': 225, 'sma': 0.723, 'mass': 0.815, 'radius': 0.959, 'ha': 'right', 'va': 'top'},
    'Earth': {'period': 365, 'sma': 1, 'mass': 1, 'radius': 1, 'ha':'left', 'va':'bottom'},
    'Mars': {'period': 687, 'sma': 1.524, 'mass':0.107, 'radius': 0.532, 'ha':'left', 'va':'bottom'},
    'Jupiter': {'period': 4333, 'sma': 5.204, 'mass':317.8, 'radius': 10.973, 'ha':'left', 'va': 'bottom'},
    'Saturn': {'period': 10759, 'sma': 9.573, 'mass':95.2, 'radius': 9.140, 'ha':'left', 'va': 'top'},
    }

# solar_system_extended as solar_system but add Mercury, Uranus, and Neptune
solar_system_extended = dict(solar_system, 
    Mercury={'period': 88, 'sma': 0.055, 'mass':0.055, 'radius':0.38, 'ha': 'left', 'va': 'bottom'},
    Uranus={'period':30687, 'sma':19.19, 'mass':14.54, 'radius':4.007, 'ha':'right', 'va': 'top'},
    Neptune={'period': 60190, 'sma':30.07, 'mass':17.15, 'radius':3.883, 'ha':'left', 'va': 'bottom'} )

# I have edited the planet definition smas to correspond to the period limit on the period vs sma plot [06/11/2025]
planet_definitions = { # mass [M_Earth], radius [R_Earth], period [days], sma [AU; corresponding to period-sma plot]
    'Rocky': {'mass': [0, 10], 'radius': [0, 3]}, # mass or radius within these bounds
    #'Radius Valley': {'radius': [1.5, 2]}, # Fulton+2017
    'Neptune': {'mass': [10, 50], 'radius': [3.2, 8]}, # mass or radius within these bounds
    'Hot Neptune': {'mass': [10, 50], 'radius': [3.2, 8], 'period': [0, 10], 'sma': [0, 0.08]},
    'Warm Neptune': {'mass': [10, 50], 'radius': [3.2, 8], 'period': [10, 200], 'sma': [0.08, 0.7]}, # original
    
    'Gas Giant': {'mass': [90, 20000], 'radius': [9, 42]}, 
    'Hot Jupiter': {'mass': [90, 20000], 'radius': [9, 42], 'period': [0, 10], 'sma': [0, 0.08]}, 
    'Warm Jupiter': {'mass': [90, 20000], 'radius': [9, 42], 'period': [10, 200], 'sma': [0.08, 0.7]}, # 10 - 200 days, Mireles+2024
    'Cold Jupiter': {'mass': [90, 20000], 'radius': [9, 42], 'period': [200, 200000], 'sma':[0.7, 500]},

    'HJ W20': {'mass': [50, 20000], 'radius':[8, 42], 'period': [0, 30], 'sma': [0, 0.2]}, # hot Jupiter definition from Winter et al. (2020)

    'Warm Giant': {'mass': [10, 20000], 'radius': [3.2, 42], 'period': [10, 200], 'sma':[0.08, 0.7]} 
    #'Warm Giant': {'mass': [60, 20000], 'radius': [6, 42], 'period': [20, 200], 'sma':[0.1, 0.7]} # based on rp vs period plot excess in high PSD
}