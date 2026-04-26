import numpy as np
from numpy import sin, cos
from .model import Model


class Localization(Model):

    dt : float = 0.1

    def __init__(self):
        super().__init__()
        
        self.dim_x = 3 
        self.dim_y = 6 
        self.P0 = np.eye(self.dim_x)
        self.m0 = np.zeros(self.dim_x)
        self.x0 = np.random.multivariate_normal(mean=self.m0, cov=self.P0)

        self.Q = 0.01 * np.eye(self.dim_x) 
        self.R = 0.01 * np.eye(self.dim_y)

    def f(self, x, u=None):
        dt = self.dt
        px, py, phi = x
        if u is None:
            px = px + dt
            py = py + dt
        else:
            v, omega = u
            px = px + v * cos(phi) * dt
            py = py + v * sin(phi) * dt
            phi = phi + omega * dt
        return np.array([px, py, phi])

    def h(self, x):
        # landmarks = np.array([[-1, 2], [-1, 10], [5, 1], [5, 10]])
        landmarks = np.array([[-1, 10], [5, 1], [5, 10]])
        px, py, phi = x
        pos = np.array([px, py])
        # print(phi)
        rot = np.array([
            [np.cos(phi), -np.sin(phi)],
            [np.sin(phi), np.cos(phi)]
        ])
        hx = []
        for i in range(len(landmarks)):
            hx.append(rot.T @ (pos - landmarks[i]))
        y = np.array(hx)
        return y.flatten()
        
    def jac_f(self, x, u=None):
        if u is None:
            return np.eye(3)
        else:
            px, py, phi = x
            v, w = u
            dt = self.dt
            return np.array([
                [1, 0, -v*sin(phi)*dt],
                [0, 1, v*cos(phi)*dt],
                [0, 0, 1]
            ])
    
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
