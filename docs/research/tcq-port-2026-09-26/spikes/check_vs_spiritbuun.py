# Cross-check the C reference encoder (tcq_vectors.bin) against spiritbuun's own numpy Viterbi
# (training-scripts/tcq_train_vectorized.py from the HF dataset), same codebook, same rotated input.
import re, numpy as np
hdr = open('tcq_codebooks.h').read()
cb3 = np.array([float(v[:-1]) for v in re.findall(r'[+-]?\d+\.\d+(?:e[+-]?\d+)?f', hdr.split('TCQ2_CODEBOOK')[0])], dtype=np.float32)
assert cb3.size == 512, cb3.size
sg = open('ggml-turbo-wht-signs.h').read()
def _arr(name):
    body = re.search(name + r'\[128\]\s*=\s*\{(.*?)\}', sg, re.S).group(1)
    return np.array([float(v[:-1]) for v in re.findall(r'[+-]?1\.0f', body)], dtype=np.float32)
s1 = _arr('TURBO_WHT_SIGNS1'); s2 = _arr('TURBO_WHT_SIGNS2')
assert s1.size == 128 and s2.size == 128, (s1.size, s2.size)

def fwht128_f32(x):
    x = (x * s1).astype(np.float32)
    h = 1
    while h < 128:
        for i in range(0, 128, 2*h):
            a = x[i:i+h].copy(); b = x[i+h:i+2*h].copy()
            x[i:i+h] = a + b; x[i+h:i+2*h] = a - b
        h *= 2
    return (x * np.float32(0.08838834764831845) * s2).astype(np.float32)

def build_predecessor_table(k, L):   # verbatim structure from tcq_train_vectorized.py
    n_states = 1 << L; n_out = 1 << k; mask_lower = (1 << (L - k)) - 1
    ns_range = np.arange(n_states); p_range = np.arange(n_out)
    return ((ns_range[:, None] & mask_lower) << k) | p_range[None, :]

def viterbi_batch(X, codebook, predecessors, k, L):   # verbatim algorithm from tcq_train_vectorized.py
    n_samples, T = X.shape; n_states = 1 << L
    cost = np.zeros((n_samples, n_states), dtype=np.float32)
    bt_prev = np.zeros((n_samples, T, n_states), dtype=np.int16)
    for t in range(T):
        dist = (X[:, t:t+1] - codebook[None, :]) ** 2
        pred_costs = cost[:, predecessors]
        total = pred_costs + dist[:, :, None]
        best_p = total.argmin(axis=2); cost = total.min(axis=2)
        bt_prev[:, t, :] = predecessors[np.arange(n_states)[None, :], best_p]
    states = np.zeros((n_samples, T), dtype=np.int32)
    state = cost.argmin(axis=1).copy()
    for t in range(T - 1, -1, -1):
        states[:, t] = state; state = bt_prev[np.arange(n_samples), t, state]
    return states

REC = 512 + 49 + 2
N = 4096
M = 512   # subset (numpy Viterbi is slow: [B, 512, 8] per step)
raw = np.fromfile('tcq_vectors.bin', dtype=np.uint8, count=N * REC + 1)
if raw.size != N * REC:
    raise SystemExit(f"expected exactly {N} complete records in tcq_vectors.bin")
raw = raw.reshape(N, REC)[:M]
src = raw[:, :512].copy().view(np.float32); qs = raw[:, 512:561]
X = np.empty_like(src)
for n, x in enumerate(src):
    # Match the sequential fp32 sum and zero-group guard in tcq_encode_group.
    nrm = np.sqrt(np.cumsum(x * x, dtype=np.float32)[-1])
    inv = np.float32(1) / nrm if nrm > np.float32(1e-10) else np.float32(0)
    X[n] = fwht128_f32(x * inv)
# decode states from the C bitstream: 9-bit window at bit offset 3t
def states_from_qs(q):
    bits = np.unpackbits(q, bitorder='little'); out = np.zeros(128, dtype=np.int32)
    for t in range(128):
        w = bits[3*t:3*t+9]; out[t] = int(np.sum(w.astype(np.int32) << np.arange(9)))
    return out
pred = build_predecessor_table(3, 9)
py_states = viterbi_batch(X, cb3, pred, 3, 9)
c_states = np.stack([states_from_qs(qs[n]) for n in range(M)])
mism = np.sum(np.any(py_states != c_states, axis=1))
# cost-parity for mismatching groups (tie/rounding cases must have equal path cost)
worse = 0
for n in np.where(np.any(py_states != c_states, axis=1))[0]:
    cp = np.sum((X[n] - cb3[py_states[n]])**2); cc = np.sum((X[n] - cb3[c_states[n]])**2)
    if cc > cp * (1 + 1e-5): worse += 1
print(f"groups compared: {M}  state-sequence mismatches vs spiritbuun numpy Viterbi: {mism}  (of which C path strictly worse: {worse})")
if worse:
    raise SystemExit(1)
