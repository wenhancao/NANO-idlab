import autograd.numpy as np
import warnings

def is_positive_semidefinite(matrix):
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Matrix is not square')
    
    eigenvalues = np.linalg.eigvals(matrix)
    # print('Eigenvalues: ', eigenvalues)
    
    if np.any(eigenvalues < 0):
        print('Eigenvalues: ', eigenvalues)
        warnings.warn('Matrix is not positive semidefinite')
        
            
def cal_mean(func, mean, var, points, type='mean'):
    '''
    type : 'mean'  'cov'
    '''
    sigmas = points.sigma_points(mean, var)
    first_eval = func(sigmas[0])
    
    if isinstance(first_eval, np.ndarray):
        sigmas_func = np.zeros((sigmas.shape[0], *first_eval.shape))
    else:
        sigmas_func = np.zeros(sigmas.shape[0])
    
    for i, s in enumerate(sigmas):
        sigmas_func[i] = func(s)
    
    if type == 'mean':
        mean_func = np.tensordot(points.Wm, sigmas_func, axes=([0], [0]))
    else:
        mean_func = np.tensordot(points.Wc, sigmas_func, axes=([0], [0]))
    return mean_func

def cal_mean_mc(func, mean, var, num_samples=10):
    samples = np.random.multivariate_normal(mean, var, num_samples)
    # Compute the function value for each sample
    sample_values = np.apply_along_axis(func, 1, samples)
    # print('1:', sample_values.shape)
    # Compute the mean of the sample values
    expectation = np.mean(sample_values, axis=0)
    # print('2:', expectation.shape)
    return expectation

def kl_divergence(mean0, cov0, mean1, cov1):
    # Compute the dimensionality
    k = mean0.shape[0]
    
    # Compute the inverse covariance matrix
    cov1_inv = np.linalg.inv(cov1)
    
    # Compute the difference between the two distribution means
    mean_diff = mean1 - mean0
    
    # Compute each term in the formula
    term1 = np.trace(np.dot(cov1_inv, cov0))
    term2 = np.dot(np.dot(mean_diff.T, cov1_inv), mean_diff)
    term3 = np.log(np.linalg.det(cov1) / np.linalg.det(cov0))
    
    # Compute the KL divergence
    kl_div = 0.5 * (term1 + term2 - k + term3)
    
    return kl_div
