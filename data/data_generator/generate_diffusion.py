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
            noise_var=0.00):

        self.n_balls = n_balls
        self.box_size = box_size
        self.loc_std = loc_std
        self.vel_norm = vel_norm

        self.edge_prob = edge_prob
        self.diffusion_rate = diffusion_rate
        self.noise_var = noise_var

    ###############################################################

    def sample_graph(self):

        edges = np.zeros((self.n_balls, self.n_balls), dtype=np.float32)

        for i in range(self.n_balls):
            for j in range(i + 1, self.n_balls):

                if np.random.rand() < self.edge_prob:
                    edges[i, j] = 1.
                    edges[j, i] = 1.

        return edges

    ###############################################################

    def sample_trajectory(self,
                          T=5000,
                          sample_freq=100):

        adjacency = self.sample_graph()

        steps = max(2, int(T / sample_freq))

        loc = np.zeros((steps, self.n_balls, 2), dtype=np.float32)
        vel = np.zeros_like(loc)

        current_loc = np.random.randn(
            self.n_balls, 2).astype(np.float32) * self.loc_std

        current_vel = np.random.randn(
            self.n_balls, 2).astype(np.float32)

        velocity_norm = np.sqrt(
            (current_vel ** 2).sum(axis=1)).mean()

        current_vel *= self.vel_norm / velocity_norm

        loc[0] = current_loc
        vel[0] = current_vel

        dt = 0.1
        save_idx = 1

        for step in range(1, T):

            interaction = np.zeros_like(current_loc)

            for i in range(self.n_balls):

                neighbors = np.where(adjacency[i] > 0)[0]

                if len(neighbors) > 0:

                    interaction[i] = (
                        current_loc[neighbors] -
                        current_loc[i]
                    ).mean(axis=0)

            current_vel = self.diffusion_rate * interaction

            current_loc = current_loc + dt * current_vel

            current_loc = np.clip(
                current_loc,
                -self.box_size,
                self.box_size)

            if step % sample_freq == 0 and save_idx < steps:

                loc[save_idx] = current_loc
                vel[save_idx] = current_vel
                save_idx += 1

        return loc, vel, adjacency