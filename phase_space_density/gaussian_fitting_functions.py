import numpy as np
#from scipy import stats
from scipy.stats import norm
from lmfit import Model

# Define my own normalised Gaussian model:
def gaussian(x, amplitude, center, sigma):
    """
    Gaussian model function.
    :x: array of values
    :amplitude: amplitude of the Gaussian component
    :center: center of the Gaussian component
    :sigma: standard deviation of the Gaussian component

    :return: array of Gaussian values
    """
    return amplitude * np.exp(-(x-center)**2 / (2*sigma**2))


def two_gauss_weights(fit, g_comb, g1, g2, data, verbose=False): # g1_fit, g2_fit,
    """
    Calculate the weights of two Gaussian components in a double Gaussian fit.
    :fit: lmfit.model.ModelResult object
    :g1: lmfit.model.ModelResult object for Gaussian 1
    :g2: lmfit.model.ModelResult object for Gaussian 2
    :data: array of observed values (counts)

    :return: weight_g1, weight_g2, weights_sum
    """
    expectations_fit = g_comb.eval(fit.params, x=data) # total model, total fit, data
    expectations_g1 = g1.eval(fit.params, x=data)
    expectations_g2 = g2.eval(fit.params, x=data)

    # Weights:
    weight_g1 = sum(np.divide(expectations_g1, expectations_fit)) / len(data)
    weight_g2 = sum(np.divide(expectations_g2, expectations_fit)) / len(data)

    # Calculate the sum of the weights (it should be near 1):
    weights_sum = weight_g1 + weight_g2

    # TODO: I wanted to calualate the uncertainties and compare the sum of the weights to 1 within 3 sigma of the errors.
    #weights_sum_err = np.sqrt(weight_g1_err**2 + weight_g2_err**2)
    #print("Sum of weights error:", weights_sum_err)

    # Verify that the sum of the weights is within 3 sigma of 1:
    #if abs(weights_sum - 1) < 3*weights_sum_err:
    #    print("Sum of weights is within 3 sigma of 1.")
    #else:
    #    print("Sum of weights is not within 3 sigma of 1.")
        
    # Verify that the sum of the weights is around 1:
    if abs(weights_sum - 1) < 0.03:
        if verbose:
            print("Sum of weights is close to 1.")
    else:
        print("Sum of weights is not close to 1.") # I guess this happens when the fit is poor or fails (nan)
        print("Sum of weights:", weights_sum)

    return weight_g1, weight_g2, weights_sum


# Gaussian PDF
def gaussian_pdf(x, weight, center, sigma):
    """
    Calculate the Gaussian probability density function.
    :x: array of values
    :weight: weight of the Gaussian component
    :center: center of the Gaussian component
    :sigma: standard deviation of the Gaussian component
    
    :return: array of Gaussian PDF values
    """
    return weight / (sigma * np.sqrt(2*np.pi)) * np.exp(-(x-center)**2 / (2*sigma**2)) 

def gauss_cdf(x, weight, center, sigma):
    """
    Calculate the CDF of a Gaussian fit at the given x values.
    :x: array of x values
    :weight: Amplitude or weight of the Gaussian component
    :center: centre of the Gaussian
    :sigma: standard deviation of the Gaussian

    :return: array of CDF values
    """

    # CDF values:
    cdf_values = weight * norm.cdf(x, loc=center, scale=sigma)
    # stats.norm info: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html

    return cdf_values

# Used in the KS test for the two-component Gaussian fit
def two_gauss_cdf(x, fit, weight_g1, weight_g2):
    """
    Calculate the CDF of a two-component Gaussian fit at the given x values.
    :x: array of x values
    :fit: lmfit.model.ModelResult object

    :return: array of CDF values
    """

    # CDF values:
    cdf_values = gauss_cdf(x, weight_g1, fit.params['g1_center'].value, fit.params['g1_sigma'].value) + gauss_cdf(x, weight_g2, fit.params['g2_center'].value, fit.params['g2_sigma'].value)

    return cdf_values


def fit_single_gauss(model, data, bin_centers, counts, verbose=True):
    """
    Fit a single Gaussian to the data.
    :model: lmfit.model.Model object, or a custom model function
    :data: array of observed values
    :bin_centers: array of bin centres
    :counts: array of counts
    :verbose: print the fit report

    :return: fit, start_params. The fit is the lmfit.model.ModelResult object and start_params is the initial parameters for the fit.
    """
    # Define single Gaussian model:
    single_gauss_model = Model(model)

    # Initial parameters for the single Gaussian model:
    start_params = single_gauss_model.make_params()
    start_params['amplitude'].set(value=0.5, min=0., max=1.)
    start_params['center'].set(value=np.mean(data), min=min(data), max=max(data))
    start_params['sigma'].set(value=np.std(data), min=0., max=(data.max() - data.min()))

    # Fit the single Gaussian model to the data:
    single_gauss_fit = single_gauss_model.fit(counts, start_params, x=bin_centers)

    if verbose:
        print(single_gauss_fit.fit_report())

    return single_gauss_fit, start_params


def fit_two_gauss(model, data, bin_centers, counts, centers="v1", verbose=False):
    """
    Fit a double Gaussian to the data.
    :model: lmfit.model.Model object, or a custom model function
    :data: array of observed values
    :bin_centers: array of bin centres
    :counts: array of counts
    :centers: str, "v1" for mean and mean + sdev, or "v2" for mean - sdev/2 and mean + sdev/2
    :verbose: print the fit report

    :return: fit, start_params. The fit is the lmfit.model.ModelResult object and start_params is the initial parameters for the fit.
    """

    # Define double Gaussian model:
    g1_model = Model(model, prefix='g1_')
    g2_model = Model(model, prefix='g2_')

    # Double Gaussian model:
    two_gauss_model = g2_model + g1_model

    # Initial parameters for the double Gaussian model:
    start_params = two_gauss_model.make_params()

    #start_params['g1_amplitude'].set(value=0.4, min=0., max=1.) # changed on 06/09/2025
    #start_params['g2_amplitude'].set(value=0.8, min=0., max=1.) # changed on 06/09/2025
    #start_params['g1_sigma'].set(value=np.std(data), min=0., max=( (data.max() - data.min()) )) # changed on 06/09/2025
    #start_params['g2_sigma'].set(value=np.std(data)*0.5, min=0., max=( (data.max() - data.min()) )) # changed on 06/09/2025
    start_params['g1_amplitude'].set(value=0.5, min=0., max=1.)
    start_params['g2_amplitude'].set(value=0.5, min=0., max=1.)
    start_params['g1_sigma'].set(value=np.std(data), min=0., max=(data.max() - data.min()))
    start_params['g2_sigma'].set(value=np.std(data), min=0., max=(data.max() - data.min()))
    
    if centers == "v1":
        start_params['g1_center'].set(value=(np.mean(data)), min=min(data), max=max(data))
        start_params['g2_center'].set(value=(np.mean(data) + np.std(data)), min=min(data), max=max(data))
    elif centers == "v2":
        start_params['g1_center'].set(value=(np.mean(data) - np.std(data)/2), min=min(data), max=max(data))
        start_params['g2_center'].set(value=(np.mean(data) + np.std(data)/2), min=min(data), max=max(data))
    else: 
        raise ValueError("Invalid value for 'centers' parameter. Use 'v1' or 'v2'.")    

    # Fit the double Gaussian model to the data:
    two_gauss_fit = two_gauss_model.fit(counts, start_params, x=bin_centers)

    # Extract individual Gaussian components:
    g1_fit = g1_model.eval(two_gauss_fit.params, x=bin_centers)
    g2_fit = g2_model.eval(two_gauss_fit.params, x=bin_centers)

    if verbose:
        print(two_gauss_fit.fit_report())

    return g1_model, g2_model, two_gauss_model, g1_fit, g2_fit, two_gauss_fit, start_params



def plow_phigh(fit, g1, g2, target_psd, locate=True, evaluate=False, verbose=False, expand_p=True):
    """
    Calculate the probabilities of the target PSD being low or high.
    :fit: lmfit.model.ModelResult object
    :g1: lmfit.model.ModelResult object for Gaussian 1
    :g2: lmfit.model.ModelResult object for Gaussian 2
    :target_psd: target PSD value
    :evaluate: evaluate whether the target PSD is within 3 sigma of the fit
    :verbose: print the probabilities

    :return: plow, phigh. The normalised probabilities of the target PSD being the low and high PSD components.
    """

    if evaluate:
        # Evaluate whether the target lies within 3 sigma of either end of the fit:
        if not three_sigma_check(fit, target_psd, level=3):
            if verbose:
                print("The target PSD is not within 3 sigma of the fit.")
            return np.nan, np.nan

    # Note: expectation value = the PDF of the Gaussian component, X, given the value (the host-star PSD), and the parameters of the fit
    # The expectation value is a relative probability

    # Make g_low the lower Gaussian component, and g_high the upper Gaussian component (to verify):
    if fit.params['g1_center'].value < fit.params['g2_center'].value:
        glow = g1
        ghigh = g2
    else:
        glow = g2
        ghigh = g1

    # Find where the target PSD lies in the fit:
    #location_flag = locate_psd(fit, target_psd, verbose=verbose)
    # int location. 0 for below low PSD mean, 1 for between, 2 for above high PSD mean

    # Calculate the probabilities of the target PSD being low or high:
    plow = glow.eval(fit.params, x=target_psd) / fit.eval(fit.params, x=target_psd)
    phigh = ghigh.eval(fit.params, x=target_psd) / fit.eval(fit.params, x=target_psd)

    # Make plow and phigh single floats:
    if expand_p:
        plow = plow[0]
        phigh = phigh[0]

    if verbose:
        print(f"P_low: {plow:.4f}")
        print(f"P_high: {phigh:.4f}")

    return plow, phigh


def locate_psd(fit, target_psd, verbose=False):
    """
    Find where the target PSD lies in the fit. Below the low PSD mean, above the high PSD mean, or in between.
    :fit: lmfit.model.ModelResult object
    :g1: lmfit.model.ModelResult object for Gaussian 1
    :g2: lmfit.model.ModelResult object for Gaussian 2
    :target_psd: target PSD value
    :verbose: print the location

    :return: int location. 0 for below low PSD mean, 1 for between, 2 for above high PSD mean
    """

    # Make g1 the lower Gaussian component, and g2 the upper Gaussian component (to verify):
    if fit.params['g1_center'].value < fit.params['g2_center'].value:
        glow_alias = "g1"
        ghigh_alias = "g2"
    else:
        glow_alias = "g2"
        ghigh_alias = "g1"

    # Find where the target PSD lies in the fit:
    if target_psd < fit.params[f'{glow_alias}_center'].value:
        location = 0
        if verbose:
            print("Location: 0. The target PSD is below the low PSD mean.")
    elif target_psd > fit.params[f"{ghigh_alias}_center"].value:
        location = 2
        if verbose:
            print("Location: 1. The target PSD is above the high PSD mean.")
    else:
        location = 1
        if verbose:
            print("Location 2: The target PSD is between the low and high PSD means.")

    return location

def classification_flag(plow, phigh, verbose=False):
    """
    Classify the PSD as low, high, or ambiguous.
    :plow: probability of being low PSD
    :phigh: probability of being high PSD
    :verbose: print the classification flag

    :return: int. Classification flag. 0 for low, 1 for ambiguous, 2 for high
    """
    if plow >= 0.84:
        class_flag = 0 # Low psd
        if verbose:
            print(f"Classification flag is {class_flag}: Low PSD") 
        
    elif phigh >= 0.84:
        class_flag = 2 # High psd
        if verbose:
            print(f"Classification flag is {class_flag}: High PSD")
        
    else:
        class_flag = 1 # Ambiguous psd
        if verbose:
            print(f"Classification flag is {class_flag}: Ambiguous PSD")
 
    return class_flag


def combined_class_flag(class_flag, location_flag, verbose=False):
    """
    Combine the location and classification flags.
    :class_flag: int classification flag. 0 for low, 1 for ambiguous, 2 for high
    :loc_flag: int location flag. 0 for below low PSD mean, 1 for between, 2 for above high PSD mean
    :verbose: print the combined classification flag

    :return: int 0-4. Combined classification flag. 0 for low, 1 for ambiguous-low, 2 for (fully) ambiguous, 3 for ambiguous-high, 4 for high
    """

    # If below u1 and p_low, maintain the low classification:
    if location_flag == 0 and class_flag == 0:
        combined_flag = 0
        if verbose:
            print("Combined classification flag is 0: Low-low PSD")
    
    # If below u1 and ambiguous p, flag as ambiguous-low, 1:
    elif location_flag == 0 and class_flag == 1:
        combined_flag = 1
        if verbose:
            print("Combined classification flag is 1: Low-middle PSD")

    # If below u1 and p_high, flag as ambiguous, 2:
    elif location_flag == 0 and class_flag == 2:
        combined_flag = 2
        if verbose:
            print("Combined classification flag is 2: Low-high PSD")
    
    # If between u1 and u1, and p is low, flag as ambiguous-low, 1:
    elif location_flag == 1 and class_flag == 0:
        #combined_flag = 2
        combined_flag = 1 # changed on [05/06/2025]
        if verbose:
            print("Combined classification flag is 1: Middle-low PSD")
            # There was a mistake here. The flag was set as 2 but should have been 1 (middle-low / ambiguous-low) [05/06/2025]

    # If between u1 and u2, and ambiguous p, flag as ambiguous, 2:
    elif location_flag == 1 and class_flag == 1:
        combined_flag = 2
        if verbose:
            print("Combined classification flag is 2: Middle-ambiguous PSD")

    # If between u1 and u2, and p_high, flag as ambiguous-high, 3:
    elif location_flag == 1 and class_flag == 2:
        combined_flag = 3
        if verbose:
            print("Combined classification flag is 2: Middle-high PSD")

    # If above u2 and p_low, flag as ambiguous, 2:
    elif location_flag == 2 and class_flag == 0:
        combined_flag = 2
        if verbose:
            print("Combined classification flag is 2: High-low PSD")
    
    # If above u2 and p is ambiguous, flag as ambiguous-high, 3:
    elif location_flag == 2 and class_flag == 1:
        combined_flag = 3
        if verbose:
            print("Combined classification flag is 3: High-middle PSD")

    # If above u2 and p_high, flag as high-high, 4:
    elif location_flag == 2 and ((class_flag == 2) or (class_flag == 4)):
        combined_flag = 4
        if verbose:
            print("Combined classification flag is 4: High-high PSD")

    return combined_flag


def three_sigma_check(fit, target_psd, level=3):
    """
    Check if the target PSD is within 3 sigma of either end of a 2 Gaussian component fit.
    :fit: lmfit.model.ModelResult object
    :target_psd: target PSD value
    :level: number of sigma to check against

    :return: True if the target PSD is within "level" sigma of the fit, False otherwise
    """
    # Check if the target PSD is within 3 sigma of the fit:
    if target_psd < fit.params['g1_center'].value - level*fit.params['g1_sigma'].value or target_psd > fit.params['g2_center'].value + level*fit.params['g2_sigma'].value:
        return False
    else:
        return True


# Comparing fits

def d_r_squared(fit1, fit2):
    """
    Calculate the difference in R^2 between two fits.
    :param fit1: ModelResult
    :param fit2: ModelResult
    :return: delta_R^2
    """

    # Calculate the difference in R^2:
    delta_r_squared = fit2.rsquared - fit1.rsquared
    # This will be +ve if fit2 is better than fit1, 
    # and -ve if fit1 is better than fit2

    return delta_r_squared


def flag_r_squared(delta_r_squared, verbose=False):
    """
    Flag the difference in R^2 between two fits.
    :param delta_r_squared: float
    :return: flag
    """

    # Verify that the delta_R^2 is a number:
    if delta_r_squared == np.nan:
        raise ValueError("delta_R^2 is NaN")
    
    # Classify the difference in R^2:
    if delta_r_squared > 0:
        if delta_r_squared < 0.1:
            flag = 0 #"Inconclusive" # No evidence that model 1 is better than model 2
        else:
            flag = 2 # m2 is better than m1

    if delta_r_squared < 0.:
        if delta_r_squared > -0.1:
            flag = 0
        else:
            flag = 1 # m1 is better than m2

    if verbose:
        print(f"Delta R^2: {delta_r_squared}, Flag: {flag}")
        if flag == 0:
            print("Inconclusive difference in R-squared values.")
        else:
            print(f"Model {flag} is best according to R-squared values.")

    return flag



def d_aic(fit1, fit2):
    """
    Calculate the difference in AIC between two fits.
    :param fit1: ModelResult
    :param fit2: ModelResult
    :return: delta_AIC, m1, m2
    """

    # Find the larger of the two AIC values. That will be AIC1:
    if fit1.aic > fit2.aic:
        aic1 = fit1.aic
        aic2 = fit2.aic
        #m1 = fit1.model
        m2 = fit2.model # The "winning" model
    else:
        aic1 = fit2.aic
        aic2 = fit1.aic
        #m1 = fit2.model
        m2 = fit1.model # The "winning" model
    
    # Calculate the difference in AIC:
    delta_aic = abs(aic1 - aic2)

    return delta_aic, m2 # TODO: you need to ue this m2 to determine the winning model


def flag_aic(delta_aic):
    """
    Flag the difference in AIC between two fits.
    :param delta_aic: float
    :return: flag
    """

    # Verify that the delta_AIC is positive:
    if delta_aic < 0:
        raise ValueError("delta_AIC must be positive")
    
    # Classify the difference in AIC:
    if delta_aic < 2:
        flag = 1 #"Inconclusive" # No evidence that model 1 is better than model 2
    elif 2 <= delta_aic < 4:
        flag = 2 #"Mild" # Weak evidence that model 1 is better than model 2
    elif 4 <= delta_aic < 7:
        flag = 3 #"Considerable" # Moderate evidence that model 1 is better than model 2
    elif 7 <= delta_aic < 10:
        flag = 4 #"Strong" # Strong evidence that model 1 is better than model 2
    else:
        flag = 5 #"Decisive"

    return flag


def d_bic(fit1, fit2):
    """
    Calculate the difference in BIC between two fits.
    :param fit1: ModelResult
    :param fit2: ModelResult
    :return: delta_BIC
    """
    # Find the larger of the two BIC values. That will be BIC1:
    if fit1.bic > fit2.bic:
        bic1 = fit1.bic
        bic2 = fit2.bic
        m2 = fit2.model # The "winning" model
    else:
        bic1 = fit2.bic
        bic2 = fit1.bic
        m2 = fit1.model
    
    # Calculate the difference in BIC:
    delta_bic = abs(bic1 - bic2)

    return delta_bic, m2


def flag_bic(delta_bic):
    """
    Flag the difference in BIC between two fits.
    :param delta_bic: float
    :return: flag
    """

    # Verify that the delta_BIC is positive:
    if delta_bic < 0:
        raise ValueError("delta_BIC must be positive")
    
    # Classify the difference in BIC:
    if delta_bic < 2:
        flag = 1 #"Inconclusive"
    elif 2 <= delta_bic < 6:
        flag = 2 #"Mild"
    elif 6 <= delta_bic < 10:
        flag = 4 #"Strong"
    else:
        flag = 5 #"Decisive"

    return flag


def winning_model(fit1, fit2, winning_fit, flag, verbose=False):
    """
    Determine the winning model based on the which model name is listed as "winning_fit" and the flag.
    :param fit1: ModelResult
    :param fit2: ModelResult
    :param winning_fit: ModelResult (m2)
    :param flag: int, the flag from the AIC or BIC comparison. 0 if no winning model.
    :return: winner_no, the number of the winning model. 0 for no winning model, 1 for model 1 (single Gaussian), 2 for  model 2 (double Gaussian)
    """

    if flag > 1:
        if winning_fit == fit1.model:
            winner_no = 1
        if winning_fit == fit2.model:   
            winner_no = 2
        else:
            winner_no = 0
            if verbose:
                print("No winning model.")
    else:
        winner_no = 0
        if verbose:
            print("No winning model.")
    
    return winner_no


# Calculate the area under g1 and g2 that overlaps:
def overlap_area(fit, data, x_synth, verbose=False): #g1_model, g2_model, comb_model
    """
    Calculate the area under the curve of the overlapping region of a two Gaussian component fit.
    :fit: lmfit.model.ModelResult object [array]
    :model: lmfit.model.Model object
    :g1: lmfit.model.ModelResult object for Gaussian 1
    :g2: lmfit.model.ModelResult object for Gaussian 2
    :verbose: print the area

    :return: area
    """

    # Define the two Gaussian model components:
    g1_model = Model(gaussian, prefix='g1_')
    g2_model = Model(gaussian, prefix='g2_')

    # Double Gaussian model:
    comb_model = g1_model + g2_model

    # Calculate component weights:
    weight_g1, weight_g2, _ = two_gauss_weights(fit, comb_model, g1_model, g2_model, data)

    # PDFs:
    g1_pdf = gaussian_pdf(x_synth, weight_g1, fit.params['g1_center'].value, fit.params['g1_sigma'].value)
    g2_pdf = gaussian_pdf(x_synth, weight_g2, fit.params['g2_center'].value, fit.params['g2_sigma'].value)

    # Array of y values (probability density) where the Gaussian components overlap:
    overlap = np.minimum(g1_pdf, g2_pdf)

    # Area under the curve of the overlapping region:
    area = np.trapz(overlap, x=x_synth)

    if verbose:
        print(f"Overlap area: {area:.4f}")

    return area


def gauss_fit(data, Nmin=2, Nmax=2):
	N = np.arange(Nmin, Nmax+1)
	models = [None for i in range(len(N))]

	for i in range(len(N)):
		models[i] = GaussianMixture(N[i]).fit(data.reshape(-1,1))

	# compute the AIC and the BIC
	AIC = [m.aic(data.reshape(-1,1)) for m in models]
	BIC = [m.bic(data.reshape(-1,1)) for m in models]
	mod_h = models[np.argmin(AIC)]

	ms_h = mod_h.means_[:,0]
	covs_h = mod_h.covariances_[:,0,0]
	weights_h = mod_h.weights_[:]
	covs_h=  covs_h[np.argsort(ms_h)]
	ms_h = ms_h[np.argsort(ms_h)]
	weights_h = weights_h[np.argsort(ms_h)]
	
	return mod_h, AIC, BIC, ms_h, covs_h, weights_h, np.argsort(ms_h)


#### Functions for GMM fitting
#def fit_two_gauss_gmm(data)
# Data is psds