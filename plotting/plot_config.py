# Palette
def get_palette(inc_amb):
    return ['#dc267f', '#ffb000', '#648fff'] if inc_amb else ['#dc267f', '#648fff']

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
}

xlabels_non_log = {
    'NEA_pl_masse': r'$m_p [M_\oplus]$',
    'NEA_pl_rade': r'$r_p [R_\oplus]$',
    "NEA_pl_sma": r"$a_p \, [\rm AU]$",
    'NEA_pl_period': r'P [\rm days]',
    "NEA_pl_e": r"$e$",
    "NEA_pl_i": "Inclination [deg]",
    "NEA_pl_ratror": "Planet radius / Stellar radius",
    "NEA_pl_trueobliq": "Obliquity [deg]",
    'NEA_pl_insol': r'Insolation [S_\oplus]',
    "NEA_pl_teq": "Equilibrium temperature [K]",
    "NEA_pl_dens": r"Density [g/cm$^{3}$]",
}

xlabels_log10 = {
    'NEA_pl_masse': r'$\log m_p [M_\oplus]$',
    'NEA_pl_rade': r'$\log r_p [R_\oplus]$',
    "NEA_pl_sma": r"$\log a_p [{\rm AU}]$",
    'NEA_pl_period': r'$\log P [{\rm days}]$',
    "NEA_pl_e": r"$e$",
    "NEA_pl_i": "Inclination [deg]",
    "NEA_pl_ratror": "Planet radius / Stellar radius",
    "NEA_pl_trueobliq": "Obliquity [deg]",
    'NEA_pl_insol': r'Insolation [S_\oplus]',
    "NEA_pl_teq": "Equilibrium temperature [K]",
    "NEA_pl_dens": r"Density [g/cm$^{3}$]",
}
