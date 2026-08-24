import numpy as np


class DiffusionSim(object):

    def __init__(
            self,
            n_balls=5,
            box_size=5.,
            loc_std=0.5,
            vel_norm=0.5,
            edge_prob=0.5,
            diffusion_rate=0.1,
            sigma=0.2,
            alpha=0.05,
            dt=0.1,
            burn_in=500):

        self.n_balls = n_balls
        self.box_size = box_size

        self.loc_std = loc_std
        self.vel_norm = vel_norm

        self.edge_prob = edge_prob

        self.beta = diffusion_rate
        self.alpha = alpha

        self.sigma = sigma

        self.dt = dt
        self.burn_in = burn_in

    ##############################################################

    def sample_graph(self):

        edges = np.zeros((self.n_balls, self.n_balls), dtype=np.float32)

        for i in range(self.n_balls):
            for j in range(i + 1, self.n_balls):
                if np.random.rand() < self.edge_prob:

                    edges[i, j] = 1.
                    edges[j, i] = 1.

        return edges

    ##############################################################

    def normalized_laplacian(self, adjacency):

        degree = adjacency.sum(axis=1)

        D_inv_sqrt = np.diag(1.0 / np.sqrt(degree + 1e-8))

        L = (
            np.eye(self.n_balls)
            - D_inv_sqrt @ adjacency @ D_inv_sqrt
        )

        return L.astype(np.float32)

    ##############################################################

    def drift(self, state, laplacian):

        return (
            -self.beta * (laplacian @ state)
            -self.alpha * state
        )

    ##############################################################

    def sample_trajectory(
            self,
            T=5000,
            sample_freq=100):

        adjacency = self.sample_graph()
        laplacian = self.normalized_laplacian(adjacency)

        steps = max(2, int(T / sample_freq))

        loc = np.zeros((steps, self.n_balls, 2), dtype=np.float32)
        vel = np.zeros_like(loc)

        ##########################################################

        state = (np.random.randn(self.n_balls, 2).astype(np.float32) * self.loc_std)

        ##########################################################
        # Burn in
        ##########################################################

        sigma = self.sigma

        for _ in range(self.burn_in):
            drift = self.drift(state, laplacian)
            noise = (sigma * np.sqrt(self.dt) * np.random.randn(self.n_balls, 2).astype(np.float32))
            state = (state + drift * self.dt + noise)

        ##########################################################

        loc[0] = state
        save_idx = 1

        ##########################################################

        for step in range(1, T):

            drift = self.drift(state, laplacian)

            noise = (sigma * np.sqrt(self.dt) * np.random.randn(self.n_balls, 2).astype(np.float32))
            velocity = drift
            state = (state + drift * self.dt + noise)

            state = np.clip(state,-self.box_size,self.box_size)

            if (
                step % sample_freq == 0
                and save_idx < steps
            ):

                loc[save_idx] = state
                vel[save_idx] = velocity

                save_idx += 1

        return loc, vel, adjacency