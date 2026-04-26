import numpy as np
from numpy import sin, cos
from .model import Model


class SequenceForcasting(Model):

    dt : float = 1.0

    def __init__(self):
        super().__init__()
        self.dim_x = 2
        self.dim_y = 2
        self.P0 = 25 * np.eye(self.dim_x)
        self.m0 = np.zeros(self.dim_x)
        self.x0 = np.random.multivariate_normal(mean=self.m0, cov=self.P0)
        
        self.Q = 2**2 * np.eye(self.dim_x)
        self.R = 1 * np.eye(self.dim_y)

    def f(self, x, u=None):
        # Parameters
        k1 = 0.1
        k2 = 0.1
        F = np.eye(self.dim_x) + k1 * np.array([[-1,0],[0.1,-1]])
        x_ = F @ x + k2 * cos(x)
        return x_

    def h(self, x):
        y = x + sin(x)
        return y
    
    def f_withnoise(self, x, u=None):
        return self.f(x, u) + np.random.multivariate_normal(
            mean=np.zeros(self.dim_x),
            cov=self.Q,
        )
    
    def h_withnoise(self, x):
        return self.h(x) + np.random.multivariate_normal(
            mean=np.zeros(self.dim_y),
            cov=self.R,
        )
    
    def jac_h(self, x_hat):
        return np.array([
            [1 + cos(x_hat[0]), 0],
            [0, 1 + cos(x_hat[1])]
        ])
