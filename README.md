# Shuriken-96 Heisenberg state: log psi evaluator

A frozen variational state of the spin-1/2 Heisenberg antiferromagnet on the 96-site periodic shuriken
(square-kagome) cluster, QMBL instance `Heisenberg/shuriken_96_P`, implemented for the
[QMBL verifier](https://github.com/quantum-many-body-leaderboard/verifier) as a plain JAX function.

| file | content |
|---|---|
| `logpsi.py` | `build(instance)` returns `apply_fn(params, x) -> log psi` (verifier framework `jax`) |
| `checkpoint.npz` | parameters `F` (4, 96, 96), `J` (96, 96), `W` (96, 96), float64 |
| `configs.npz` | 64 configurations `x` with reference `logpsi` from an independent NumPy evaluation |
| `requirements.txt` | `numpy`, `jax`, `jaxlib` |

`checkpoint.npz` SHA-256: `8a05852131d9b97ff1c4ebb5717066eb99bc08e151713136256daa74b1b4d517`

## The state

    psi(s) = (-1)^(sum of up-site labels) * sum_{k=1..4} det F_k[up, down] * exp(s.J.s / 2) * prod_h cosh((W s)_h)

`up` and `down` are the ascending internal labels of the up and down spins. Each `F_k` is symmetric with zero
diagonal, so each determinant is a singlet pair product; `J` is a symmetric Jastrow matrix with zero diagonal and
`W` is a bias-free RBM layer with 96 hidden units (32,016 real parameters). Amplitudes are real (`log psi`
has imaginary part 0 or pi) and satisfy `psi(-s) = psi(s)` with exact `S^z = 0`.

## Conventions

Following the verifier contract, `x` is `int8` of shape `(n_conf, 96)` with entries `+1` (up) / `-1` (down), total
`S^z = 0`, in the site order of `qrec_verify.hamiltonians.frustrated_cluster("shuriken", (4, 4))`; the output is
`complex128` of shape `(n_conf,)`. `logpsi.PERM[j]` maps internal site `j = (x * 4 + y) * 6 + b` to the verifier
index so that all 192 bonds (64 square, 128 triangle) coincide with the verifier's bond list.

Energies are reported in QMBL units: the Heisenberg Hamiltonian in Pauli matrices (`sum_<i,j> sigma_i . sigma_j`,
no sign rule), with per-site `S . S` energy `E_Pauli / (4 N) = E_Pauli / 384`.

## Verification

From a checkout of the verifier with `data/Heisenberg/shuriken_96_P.json`:

    python op_verify.py logpsi-check --instance-file shuriken_96_P.json \
        --state jax:logpsi.py:build --params checkpoint.npz --configs configs.npz

passes with `max |d log|psi|| = 2.1e-14` and `max |d phase| = 0` against an independent NumPy reference.

Full verifier measurement command:

    python op_verify.py score --instance-file shuriken_96_P.json --state jax:logpsi.py:build \
        --params checkpoint.npz --seed 1 --out score_1.json

## Energy

- Variational energy (two independent Metropolis runs, 32,320 samples):
  `e = -0.439222 +- 0.000043` per site (`E_Pauli = -168.6614 +- 0.0165`), **21.55 sigma** below QMBL's best
  variational benchmark `-0.43826(1)` (`E_Pauli = -168.2918(48)`).
- Independent replay with `logpsi.py` and the verifier's operator (128 chains, 32,000 samples, split R-hat `1.0002`):
  `e = -0.439215 +- 0.000038` per site (`E_Pauli = -168.6584 +- 0.0148`), agreeing to `0.13 sigma`.
- Exact singlet-projection upper bound (`<S^2> = 0.0199 +- 0.0022`, Anderson 22-site ED lower bound):
  `e(P_0 psi) <= -0.439084 +- 0.000049` per site (`E_Pauli <= -168.6083`, **16.43 sigma** below benchmark).
