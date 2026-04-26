import numpy as np
from .model import Model


class Oscillator(Model):

    dt : float = 0.1
    def __init__(self):
        super().__init__()
        self.F = np.eye(2) + self.dt*np.array([[-0.1, 2],
                                        [-2, -0.1]])
        self.H = np.array([[1, 1],
                           [-0.5, 1]])

        self.dim_x = self.F.shape[0]
        self.dim_y = self.H.shape[0]
        
        self.m0 = np.array([2.5, -5.])
        self.P0 = np.eye(self.dim_x)
        self.x0 = np.random.multivariate_normal(mean=self.m0, cov=self.P0)

        self.Q = 0.5 * np.eye(self.dim_x)
        self.R = np.eye(self.dim_y)

    def f(self, x, u=None):
        return self.F @ x

    def h(self, x):
        return self.H @ x

    def jac_f(self, x, u=None):
        return self.F

    def jac_h(self, x):
        return self.H
    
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
