import numpy as np
import networkx as nx
import argparse
import pickle


def beta_schedule(t, T, beta_start, beta_end):
    """linear diffusion schedule"""
    return beta_start + (beta_end - beta_start) * (t / T)


def field(x, t, L, T, beta_start, beta_end):
    beta = beta_schedule(t, T, beta_start, beta_end)
    return beta * (L @ x)


def simulate(L, n, t_grid, beta_start, beta_end):
    from scipy.integrate import odeint

    def ode(x, t):
        return field(x, t, L, t_grid[-1], beta_start, beta_end)

    x0 = np.random.randn(n)
    x = odeint(ode, x0, t_grid)
    return np.expand_dims(x, -1)


def build_graph(args):
    n = args.num_nodes

    seed = np.random.randint(0, 1000000)

    #rng = np.random.RandomState(args.seed)

    if args.graph == "ER":
        G = nx.erdos_renyi_graph(
            n,
            args.p,
            seed=seed
        )
    
    elif args.graph == "BA":
        G = nx.barabasi_albert_graph(
            n,
            args.k,
            seed=seed
        )

    A = nx.to_numpy_array(G)

    D = A.sum(axis=1) + 1e-6
    D = np.diag(1.0 / np.sqrt(D))

    L = -D @ A @ D
    return G, A, L


def generate_trajectory(args):
    # New graph every trajectory
    G, A, L = build_graph(args)

    t = np.linspace(
        0,
        (args.diffusion_steps - 1) * args.step_size,
        args.diffusion_steps
    )

    x = simulate(
        L,
        args.num_nodes,
        t,
        args.beta_start,
        args.beta_end
    )

    return x, A


def main(args):

    # ---------------- TRAIN ----------------
    x_tr = []
    A_tr = []
    
    for i in range(args.tr_num):
        print(f"train traj {i}")
    
        x, A = generate_trajectory(args)
    
        x_tr.append(x)
        A_tr.append(A)

    # ---------------- VALID ----------------
    x_va = []
    A_va = []


    #print("STARTING VALIDATION GENERATION") #debug
    #print("tr_num:", args.tr_num)
    #print("va_num:", args.va_num)
    #print("te_num:", args.te_num)
    for i in range(args.va_num):
        print(f"valid traj {i}")
    
        x, A = generate_trajectory(args)
    
        x_va.append(x)
        A_va.append(A)

    # ---------------- TEST ----------------
    x_te = []
    A_te = []
    
    for i in range(args.te_num):
        print(f"test traj {i}")
    
        x, A = generate_trajectory(args)
    
        x_te.append(x)
        A_te.append(A)

    result = [
        np.array(x_tr).astype(np.float16),
        np.array(x_va).astype(np.float16),
        np.array(x_te).astype(np.float16),
    
        np.array(A_tr).astype(np.float32),
        np.array(A_va).astype(np.float32),
        np.array(A_te).astype(np.float32)
    ]

    with open(f"DF_AMORTIZED_{args.graph}_{args.num_nodes}.pickle", "wb") as f:
        pickle.dump(result, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--graph", type=str, default="ER")
    parser.add_argument("--num_nodes", type=int, default=50) #50

    parser.add_argument("--p", type=float, default=0.5) #0.1
    parser.add_argument("--k", type=int, default=2)

    parser.add_argument("--tr_num", type=int, default=5000) #100/30/30
    parser.add_argument("--va_num", type=int, default=1000)
    parser.add_argument("--te_num", type=int, default=1000)

    parser.add_argument("--diffusion_steps", type=int, default=100)
    parser.add_argument("--step_size", type=float, default=0.1) 

    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=0.02)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    main(args)