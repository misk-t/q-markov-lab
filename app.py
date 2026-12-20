import matplotlib.pyplot as plt
import numpy as np
from metrics_utils import matrix_metrics, kl_divergence, generate_preset_matrix
import streamlit as st

st.set_page_config(page_title='Q-Markov Lab', layout='wide')
st.title('Q-Markov Lab')
st.caption('Quantum transition matrix estimation & Markov convergence (NumPy)')

with st.sidebar:
    n_states = st.slider('States (n_states)', 2, 6, 3)
    n_samples = st.slider('Samples (n_samples)', 50, 2000, 400, step=50)
    lr = st.select_slider('Learning rate', options=[0.01, 0.03, 0.05, 0.1], value=0.05)
    epochs = st.slider('Epochs', 50, 500, 200, step=50)
    run_btn = st.button('Գործարկել սիմուլյացիան', type='primary')

def generate_true_matrix(n, seed=42):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(n) * 2.0, size=n)

def softmax_rows(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

def fit_markov_inverse(emp_p, lr, epochs, return_history=False):
    n = emp_p.shape[0]
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 0.2, size=(n, n))
    kl_history = []
    for _ in range(epochs):
        _cur = softmax_rows(logits)
        _eps = 1e-12
        _p = np.clip(emp_p, _eps, 1.0)
        _q = np.clip(_cur, _eps, 1.0)
        kl_history.append(float(np.mean(np.sum(_p * np.log(_p / _q), axis=1))))
        pred = softmax_rows(logits)
        logits -= lr * ((pred - emp_p) / n)
    est_p = softmax_rows(logits)

    if return_history:

        return est_p, kl_history

    return est_p
if 'results' not in st.session_state or run_btn:
    preset = st.sidebar.selectbox("Matrix Preset", ["Random", "Sparse", "Metastable", "Cyclic"])
    if preset == "Random":
        true_p = generate_true_matrix(n_states)
    else:
        true_p = generate_preset_matrix(preset, n_states)
    rng = np.random.default_rng(123)
    sample_sizes = np.unique(np.linspace(20, n_samples, 8, dtype=int))
    errors = []
    est_p = np.eye(n_states)
    for m in sample_sizes:
        states = rng.integers(0, n_states, size=m)
        next_states = np.array([rng.choice(n_states, p=true_p[s]) for s in states])
        counts = np.zeros((n_states, n_states), dtype=np.float64)
        np.add.at(counts, (states, next_states), 1.0)
        row_sums = counts.sum(axis=1, keepdims=True)
        emp_p = np.divide(counts, row_sums, out=np.full_like(counts, 1.0 / n_states), where=row_sums > 0)
        kl_history = []

        try:

            _fit_out = fit_markov_inverse(emp_p, lr=lr, epochs=epochs, return_history=True)

            if isinstance(_fit_out, tuple) and len(_fit_out) == 2:

                est_p, _hist = _fit_out

                if isinstance(_hist, (list, tuple)) and len(_hist) > 0:

                    kl_history = [float(x) for x in _hist]

            else:

                est_p = _fit_out

        except TypeError:

            est_p = fit_markov_inverse(emp_p, lr=lr, epochs=epochs)

        if not kl_history:

            kl_history = [float(kl_divergence(true_p, est_p))]

        st.session_state["kl_history"] = kl_history
        errors.append(float(np.linalg.norm(est_p - true_p, ord='fro')))
    st.session_state.results = (true_p, est_p, sample_sizes, errors)

true_p, est_p, sample_sizes, errors = st.session_state.results
col1, col2 = st.columns(2)
with col1:
    st.subheader('True Transition Matrix')
    st.dataframe(np.round(true_p, 3))
with col2:
    st.subheader('Estimated Matrix (row-stochastic)')
    st.dataframe(np.round(est_p, 3))

m = matrix_metrics(true_p, est_p)
st.subheader("Metrics & Stationary Comparison")
c1, c2, c3, c4 = st.columns(4)
c1.metric("KL Divergence", f"{m['kl_divergence']:.4f}")
c2.metric("Frobenius Error", f"{m['frobenius_error']:.4f}")
c3.metric("TV(pi, pi_hat)", f"{m['tv_stationary']:.4f}")
c4.metric("Max Row-Sum Err", f"{m['max_row_sum_err']:.2e}")
st.caption(f"L1 Error: {m['l1_error']:.4f} | Min Entry: {m['min_entry']:.4f}")
st.write("Stationary pi (true vs est):", np.round(np.vstack([m["pi_true"], m["pi_hat"]]), 4))

st.subheader("KL Divergence Convergence")
kl_history = st.session_state.get("kl_history")
if kl_history:
    fig_kl, ax_kl = plt.subplots(figsize=(7, 3.2))
    ax_kl.plot(range(1, len(kl_history) + 1), kl_history, marker="o", markersize=3)
    ax_kl.set_xlabel("Epoch")
    ax_kl.set_ylabel("KL(P || P_hat)")
    ax_kl.set_title("KL Divergence Decay")
    ax_kl.grid(True, alpha=0.3)
    st.pyplot(fig_kl)

else:
    current_kl = kl_divergence(true_p, est_p)
    st.caption(f"Current KL(P || P_hat): {current_kl:.4f} (add per-epoch history in fit_markov_inverse for full curve)")



fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(sample_sizes, errors, marker='o')
ax.set_xlabel('Sample size')
ax.set_ylabel('Frobenius error')
ax.set_title('Convergence vs Sample Size')
ax.grid(True, alpha=0.3)
st.pyplot(fig)

st.subheader("Residual Matrix Heatmap (P_hat - P)")
diff = est_p - true_p
max_abs = float(np.max(np.abs(diff)))
bound = max_abs if max_abs > 1e-12 else 1e-6

fig_err, ax_err = plt.subplots(figsize=(6.2, 4.2))
im = ax_err.imshow(diff, cmap="coolwarm", vmin=-bound, vmax=bound, aspect="auto")
cbar = fig_err.colorbar(im, ax=ax_err)
cbar.set_label("P_hat - P")
ax_err.set_xlabel("To state")
ax_err.set_ylabel("From state")
ax_err.set_title(f"Residual Matrix (max |diff| = {max_abs:.4f})")

n_rows, n_cols = diff.shape
ax_err.set_xticks(range(n_cols))
ax_err.set_yticks(range(n_rows))
if n_rows <= 8 and n_cols <= 8:
    for i in range(n_rows):
        for j in range(n_cols):
            val = float(diff[i, j])
            txt_color = "white" if abs(val) > 0.65 * bound else "black"
            ax_err.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_color, fontsize=8)

st.pyplot(fig_err)

