import numpy as np

class Model:

    def __init__(self):
        return None

    
    def f(self, x, u=None):
        raise NotImplementedError

    def h(self, x):
        raise NotImplementedError

    def jac_f(self, x, u=None):
        epsilon=5e-5
        """
        Compute the Jacobian matrix of a vector-valued function using finite differences.

        :param x: Input vector
        :param epsilon: Finite difference step size
        :return: Jacobian matrix (m x n)
        """
        n = len(x)  # Dimension of the input vector
        f = self.f  # Assume the function returns a vector
        m = len(f(x, u))  # Dimension of the output vector
        jacobian = np.zeros((m, n))  # Initialize the Jacobian matrix (m x n)
        
        fx = f(x, u)  # Compute the original function value
        
        for i in range(n):
            x_i = x.copy()
            x_i[i] += epsilon  # Perturb the i-th element by epsilon
            fx_i = f(x_i, u)  # Compute the perturbed output
            
            # Compute each column of the Jacobian matrix
            for j in range(m):
                jacobian[j, i] = (fx_i[j] - fx[j]) / epsilon
        
        return jacobian

    def jac_h(self, x):
        epsilon=5e-5
        """
        Compute the Jacobian matrix of a vector-valued function using finite differences.

        :param x: Input vector
        :param epsilon: Finite difference step size
        :return: Jacobian matrix (m x n)
        """
        n = len(x)  # Dimension of the input vector
        f = self.h  # Assume the function returns a vector
        m = len(f(x))  # Dimension of the output vector
        jacobian = np.zeros((m, n))  # Initialize the Jacobian matrix (m x n)
        
        fx = f(x)  # Compute the original function value
        
        for i in range(n):
            x_i = x.copy()
            x_i[i] += epsilon  # Perturb the i-th element by epsilon
            fx_i = f(x_i)  # Compute the perturbed output
            
            # Compute each column of the Jacobian matrix
            for j in range(m):
                jacobian[j, i] = (fx_i[j] - fx[j]) / epsilon
        
        return jacobian

    def f_withnoise(self, x, u=None):
        raise NotImplementedError

    def h_withnoise(self, x):
        raise NotImplementedError
    
    
