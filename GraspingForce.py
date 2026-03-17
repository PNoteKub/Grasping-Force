
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time

# Global configuration
T = 1.0  # final simulation time (seconds)
GAMMA =  2000000.0  # dynamics gain


# ============================================================
#  PART 1 — CCCVI SOLVER (same as benchmark, no edits required)
# ============================================================
class BenchmarkCCCVI:
    """
    EXACT CCCVI model for grasping-force optimization.
    """

    def __init__(self):
        self.m_fingers = 3
        self.n = 9   # 3 forces × 3 fingers
        self.p = 3   # 3 cone constraints
        self.dim_f = self.n
        self.dim_u = self.p
        self.dim_y = self.dim_f + self.dim_u

        # Friction
        self.mu = 0.6
        self.theta = np.arctan(self.mu)

        # Physical parameters
        self.M = 0.1
        self.r = 0.2
        self.v = 0.4 * np.pi   # tangential speed so that (v/r) t = 2π t
        self.g = 9.8

        # Grasp matrix A (G matrix, 6x9)
        self.A = np.array([
            [0,   1,  0, 0,   0,   -1,  1,  0,  0],
            [0,  0,  -1,  0,   -1,  0,  0,  0,  1],
            [-1,  0,  0,  -1,  0,   0,  0,  -1, 0],
            [-1,  0,  0,  -0.5, 0,  0,  0,  1,  0],
            [0,   0,  0,  1,   0,   0,  0,  0,  0],
            [0,   -1, 0, 0,  -1,  0.5,  1,  0,  0]
        ], dtype=float)

        # Build projection matrices
        AAt_inv = np.linalg.inv(self.A @ self.A.T)
        self.P = self.A.T @ AAt_inv @ self.A
        self.Q = self.A.T @ AAt_inv
        self.I_minus_P = np.eye(self.n) - self.P

        self.epsilon = 1e-4

        print("CCCVI solver initialized.")
        self.eval_count = 0

    def objective(self, f):
        """Grasping-force objective: minimize 0.5 * ||f||^2."""
        return 0.5 * float(f @ f)

    # ---------- external wrench ----------
    def f_ext(self, t):
        fc = self.M * self.v**2 / self.r
        theta_t = (self.v / self.r) * t  # = 2π t for v = 0.4π, r = 0.2

        return np.array([
            0,
            fc * np.sin(theta_t),
            fc * np.cos(theta_t) - self.M * self.g,
            0, 0, 0
        ])

    # ---------- cone constraint ----------
    def g_theta(self, f):
        g = []
        for i in range(3):
            idx = 3*i
            ft_sq = f[idx]**2 + f[idx+1]**2
            fz = f[idx+2]
            g.append(np.sqrt(ft_sq + self.epsilon) - np.tan(self.theta)*fz)
        return np.array(g)

    def nabla_g_theta(self, f):
        J = np.zeros((self.dim_u, self.dim_f))
        for i in range(self.dim_u):
            idx = 3*i
            denom = np.sqrt(f[idx]**2 + f[idx+1]**2 + self.epsilon)
            J[i, idx]   = f[idx] / denom
            J[i, idx+1] = f[idx+1] / denom
            J[i, idx+2] = -np.tan(self.theta)
        return J

    # ---------- FB function ----------
    def phi_FB(self, u, g):
        return u - g - np.sqrt(u**2 + g**2 + self.epsilon)

    # ---------- residual ----------
    def residual(self, f, u, t):
        grad_f = f
        Jg = self.nabla_g_theta(f)
        eq_res = self.A @ f + self.f_ext(t)
        r_f = self.I_minus_P @ (grad_f + Jg.T @ u) + self.Q @ eq_res
        g_val = self.g_theta(f)
        r_u = self.phi_FB(u, g_val)
        return np.concatenate([r_f, r_u])

    def jacobian_analytical(self, f, u, t):
        dim_f, dim_u = self.dim_f, self.dim_u
        J = np.zeros((self.dim_y, self.dim_y))
        
        # --- ส่วนที่ 1: Derivative ของ r_f (9x12) ---
        # dr_f / df = (I - P) * H* + P  (เมื่อ H* = Identity เพราะ objective คือ 0.5||f||^2)
        # Note: QA = P ในกรณีที่ A เป็น Full row rank
        J[:dim_f, :dim_f] = self.I_minus_P + self.P 
        
        # dr_f / du = (I - P) * nabla_g_theta(f)^T
        Jg = self.nabla_g_theta(f)
        J[:dim_f, dim_f:] = self.I_minus_P @ Jg.T
        
        # --- ส่วนที่ 2: Derivative ของ r_u (3x12) ---
        g_val = self.g_theta(f)
        # alpha_i = d_phi / d_u ,  eta_i = d_phi / d_g
        # phi = u - g - sqrt(u^2 + g^2 + eps)
        denom_phi = np.sqrt(u**2 + g_val**2 + self.epsilon)
        alpha = 1.0 - (u / denom_phi)
        eta   = -1.0 - (g_val / denom_phi) # d_phi/dg * dg/df
        
        # dr_u / du = diag(alpha)
        J[dim_f:, dim_f:] = np.diag(alpha)
        
        # dr_u / df = diag(eta) * nabla_g_theta(f)
        J[dim_f:, :dim_f] = np.diag(eta) @ Jg
        
        return J

    def dynamics(self, t, y, gamma=GAMMA):
        self.eval_count += 1
        if self.eval_count % 5000 == 0:
            print(f"Progress: dynamics evaluations = {self.eval_count}, t = {t:.4f}")

        f = y[:self.dim_f]
        u = y[self.dim_f:]
        R = self.residual(f, u, t) 
        
        J = self.jacobian_analytical(f, u, t)

        grad_E = J.T @ R
        return -gamma * grad_E


    # ---------- solve ----------
    def solve(self, T=1.0):
        self.eval_count = 0
        y0 = np.concatenate([np.zeros(self.dim_f), np.zeros(self.dim_u)])
        t_eval = np.linspace(0, T, 300)

        sol = solve_ivp(
            lambda t, y: self.dynamics(t, y, GAMMA),
            [0, T], y0, t_eval=t_eval,
            rtol=1e-6, atol=1e-8
        )

        self.t = sol.t
        self.trajectory = sol.y[:self.dim_f, :]
        self.u_traj = sol.y[self.dim_f:, :]
        self.f_final = self.trajectory[:, -1]

        print("Solve finished.")
        return self.f_final


# ============================================================
#  PART 2 — FIG.7-STYLE VISUALIZATION
# ============================================================
def plot_fig7_style(solver):
    """
    Create a Fig.7-style plot:
    All 9 force components f_11 ... f_33 with colored trajectories and legend.
    """
    t = solver.t
    traj = solver.trajectory  # shape (9, N)

    labels = [
        r"$f_{11}$", r"$f_{12}$", r"$f_{13}$",
        r"$f_{21}$", r"$f_{22}$", r"$f_{23}$",
        r"$f_{31}$", r"$f_{32}$", r"$f_{33}$",
    ]

    plt.figure(figsize=(10, 6))

    for i in range(9):
        plt.plot(t, traj[i, :], linewidth=2, label=labels[i])

    plt.xlabel("Time (sec)", fontsize=12)
    plt.ylabel("Grasping force (N)", fontsize=12)
    plt.xlim(0.0,T)
    plt.ylim(-1.0,2.0)
    plt.title("Grasping force trajectories (CCCVI)", fontsize=14)
    plt.tick_params(direction="in", top=True, right=True)
    plt.grid(True, alpha=0.5)
    plt.legend(loc="best", fontsize=10)
    plt.tight_layout()
    plt.savefig("GraspingForce.png", dpi=300)
    plt.show()
    print("Saved GraspingForce.png")


# ============================================================
#  MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    start_time = time.time()
    solver = BenchmarkCCCVI()
    f_star = solver.solve(T=T)
    obj_val = solver.objective(f_star)
    print(f"Final grasping-force objective 0.5||f||^2 = {obj_val:.6e}")
    plot_fig7_style(solver)
    end_time = time.time()
    print(f"Total execution time: {end_time - start_time:.4f} seconds")
