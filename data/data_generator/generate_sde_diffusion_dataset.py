import os
import time
import argparse
import numpy as np

from generate_sde_diffusion import DiffusionSim


parser = argparse.ArgumentParser(
    'Generate amortized diffusion dataset for RIVA'
)

parser.add_argument('--num-train', type=int, default=50000)
parser.add_argument('--num-valid', type=int, default=10000)
parser.add_argument('--num-test', type=int, default=10000)

parser.add_argument('--length', type=int, default=15000) #50 #15000
parser.add_argument('--length-test', type=int, default=15000) #50 #15000

parser.add_argument('--sample-freq', type=int, default=100) #100

parser.add_argument('--n-balls', type=int, default=5)

parser.add_argument('--loc-std', type=float, default=0.5)
parser.add_argument('--vel-norm', type=float, default=0.5)

parser.add_argument('--edge-prob', type=float, default=0.5)

parser.add_argument('--diffusion-rate', type=float, default=0.1)
parser.add_argument('--sigma', type=float, default=0.2)

#sde
parser.add_argument("--alpha", type=float, default=0.05)
parser.add_argument("--dt", type=float, default=0.1)
parser.add_argument("--burn-in", type=int, default=500)

parser.add_argument('--savefolder',
                    type=str,
                    default='diffusion10')


args = parser.parse_args()


save_path = os.path.join(
    './data',
    args.savefolder
)

os.makedirs(save_path, exist_ok=True)


sim = DiffusionSim(
    n_balls=args.n_balls,
    loc_std=args.loc_std,
    vel_norm=args.vel_norm,
    edge_prob=args.edge_prob,
    diffusion_rate=args.diffusion_rate,
    sigma=args.sigma,
    alpha=args.alpha,
    dt=args.dt,
    burn_in=args.burn_in,
)


def generate_dataset(num_sims, length, sample_freq):

    loc_all = []
    vel_all = []
    edges_all = []

    for i in range(num_sims):

        t = time.time()

        loc, vel, adj = sim.sample_trajectory(
            T=length,
            sample_freq=sample_freq
        )

        loc_all.append(loc)
        vel_all.append(vel)
        edges_all.append(adj)


        if i % 100 == 0:
            print(
                f"Simulation {i}/{num_sims}, "
                f"time {time.time()-t:.3f}s"
            )


    return (
        np.stack(loc_all).astype(np.float32),
        np.stack(vel_all).astype(np.float32),
        np.stack(edges_all).astype(np.float32)
    )



print("Generating train")
loc_train, vel_train, edge_train = generate_dataset(
    args.num_train,
    args.length,
    args.sample_freq
)

loc_train = np.transpose(loc_train, (0, 1, 3, 2))
vel_train = np.transpose(vel_train, (0, 1, 3, 2))

np.save(
    os.path.join(save_path, "loc_train.npy"),
    loc_train
)

np.save(
    os.path.join(save_path, "vel_train.npy"),
    vel_train
)

np.save(
    os.path.join(save_path, "edges_train.npy"),
    edge_train
)



print("Generating validation")

loc_valid, vel_valid, edge_valid = generate_dataset(
    args.num_valid,
    args.length,
    args.sample_freq
)

loc_valid = np.transpose(loc_valid, (0, 1, 3, 2))
vel_valid = np.transpose(vel_valid, (0, 1, 3, 2))

np.save(
    os.path.join(save_path, "loc_valid.npy"),
    loc_valid
)

np.save(
    os.path.join(save_path, "vel_valid.npy"),
    vel_valid
)

np.save(
    os.path.join(save_path, "edges_valid.npy"),
    edge_valid
)



print("Generating test")

loc_test, vel_test, edge_test = generate_dataset(
    args.num_test,
    args.length_test,
    args.sample_freq
)

loc_test = np.transpose(loc_test, (0, 1, 3, 2))
vel_test = np.transpose(vel_test, (0, 1, 3, 2))

np.save(
    os.path.join(save_path, "loc_test.npy"),
    loc_test
)

np.save(
    os.path.join(save_path, "vel_test.npy"),
    vel_test
)

np.save(
    os.path.join(save_path, "edges_test.npy"),
    edge_test
)


print("Dataset saved to:")
print(save_path)