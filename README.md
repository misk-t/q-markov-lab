# Q-Markov Lab

Interactive Streamlit laboratory for inverse Markov transition matrix estimation and convergence analysis using pure NumPy.

- **Live App:** [https://q-markov-lab-huausqdvckognlsgpws8tt.streamlit.app/](https://q-markov-lab-huausqdvckognlsgpws8tt.streamlit.app/)
- **Repository:** `misk-t/q-markov-lab`

## Mathematical Overview

Given a reference row-stochastic transition matrix $P$ and an estimated row-stochastic matrix $\hat{P}$, the lab optimizes $\hat{P}$ (via softmax/row-normalization parameterization) to minimize the row-wise Kullback-Leibler divergence:

$$D_{\mathrm{KL}}(P \,\|\, \hat{P}) = \sum_{i} \sum_{j} P_{ij} \log \frac{P_{ij}}{\hat{P}_{ij}}$$

and tracks convergence across sample sizes and optimization epochs.

## How to Run Locally

    pip install -r requirements.txt
    streamlit run app.py