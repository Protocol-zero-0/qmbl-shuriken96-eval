"""log psi of a frozen variational state for the spin-1/2 Heisenberg model on the 96-site
shuriken (square-kagome) cluster, QMBL instance Heisenberg/shuriken_96_P.

    python op_verify.py logpsi-check --instance-file shuriken_96_P.json \
        --state jax:logpsi.py:build --params checkpoint.npz --configs configs.npz

Input x: int8 of shape (n_conf, 96), entries +1 (up) / -1 (down), total S^z = 0, sites in the
verifier's order (qrec_verify.hamiltonians.frustrated_cluster("shuriken", (4, 4))).
Output: complex128 log psi of shape (n_conf,); imaginary part 0 or pi (real amplitudes).

The state, on spins s relabelled to the internal order j = (x * 4 + y) * 6 + b:

    psi(s) = (-1)^(sum of up-site labels) * sum_k det F_k[up, down]
             * exp(s.J.s / 2) * prod_h cosh((W s)_h)

up/down are the ascending internal labels of the up and down spins. Each F_k (k = 1..4) is symmetric
with zero diagonal, so each determinant is a singlet pair product; J is a symmetric Jastrow matrix
and W a 96 x 96 bias-free RBM layer. checkpoint.npz holds F (4, 96, 96), J (96, 96), W (96, 96).
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

L, N = 4, 96
# internal basis b: bottom-left, bottom-right, top-right, top-left corner of the cell's square, right
# apex, top apex -> (verifier basis t, cell offset dx, dy); the top apex is the bottom apex of cell y + 1
_B = ((0, 0, 0), (3, 0, 0), (2, 0, 0), (1, 0, 0), (5, 0, 0), (4, 0, 1))
PERM = np.array([(((x + dx) % L) * L + (y + dy) % L) * 6 + t
                 for x in range(L) for y in range(L) for t, dx, dy in _B])   # internal j -> verifier i


def build(instance=None):
    if instance is not None:
        assert instance["n_sites"] == N and instance["lattice"] == "shuriken", instance.get("instance_id")

    def one(p, s):                                    # s: float64 (96,), internal order
        up = jnp.nonzero(s > 0, size=N // 2)[0]
        dn = jnp.nonzero(s < 0, size=N // 2)[0]
        sgn_k, log_k = jnp.linalg.slogdet(p["F"][:, up[:, None], dn[None, :]])   # K determinants
        top = jnp.max(log_k)
        t = jnp.sum(sgn_k * jnp.exp(log_k - top))
        h = p["W"] @ s
        log_abs = top + jnp.log(jnp.abs(t)) + 0.5 * s @ p["J"] @ s \
            + jnp.sum(jnp.logaddexp(h, -h) - jnp.log(2.0))
        negative = (t < 0) ^ (jnp.sum(up) % 2 == 1)
        return log_abs + jnp.where(negative, 1j * jnp.pi, 0.0)

    def apply_fn(p, x):                               # x: int8 (n_conf, 96), verifier order
        s = jnp.asarray(x)[:, PERM].astype(jnp.float64)
        return jax.vmap(lambda si: one(p, si))(s)
    return apply_fn


def load(path="checkpoint.npz"):
    """The parameters as the verifier reads them (a flat .npz pytree)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: jnp.asarray(z[k]) for k in ("F", "J", "W")}
