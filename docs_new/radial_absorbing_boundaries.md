# Radial absorbing boundaries

`grid-lib` provides two radial complex absorbing potentials (CAPs) and a
cosine mask for attenuating outgoing waves near the radial box edge. A CAP
adds a diagonal term `V_CAP = -i W` to the physical Hamiltonian, with
`W >= 0`. A mask multiplies the propagated state after a step.

## Cubic complex absorbing potential

`CubicCAP(alpha, eta=1.0)` sets the onset at `r_a = alpha * r_max`.
The layer has width `L = r_max - r_a`. The CAP is

```math
V_{\mathrm{CAP}}(r) = -i W(r), \qquad
W(r) = \eta \max(r-r_a,0)^3.
```

The profile is zero through the onset. Use `0 <= alpha < 1` and `eta > 0`.
With radii in bohr and energies in hartree, `eta` has units of
hartree per bohr cubed.

The strength at the outer boundary is `W(r_max) = eta * L**3`. This
relationship matters when comparing different layer widths or using a
coefficient defined with a normalized displacement. Brown and Balint-Kurti
used a cubic CAP with a normalized displacement in a molecular
photodissociation calculation. Their `A_damp` is the outer-edge strength,
so the corresponding grid-lib coefficient is `eta = A_damp / L**3`.
[Brown and Balint-Kurti (2000), Eq. (10)](https://doi.org/10.1063/1.482075)

For example, `eta=1e-4` gives an edge strength of 0.8 hartree on a
20-bohr layer. For a given layer width, the balance between reflection and
transmission depends on the incident kinetic energy and absorber strength.
[Riss and Meyer (1996), Sec. II and Table II](https://doi.org/10.1063/1.472003)

## Manolopoulos complex absorbing potential

`ManolopoulosCAP(r0, particle_mass=1.0)` uses an absolute onset radius
`r0`. The profile rises from zero at the onset to an inverse-square pole
at the outer boundary. The pole
eliminates transmission in the continuum scattering problem.
[Manolopoulos (2002)](https://doi.org/10.1063/1.1517042)

The particle mass `m` is in electron masses. In atomic units the layer
width and design kinetic energy are

```math
L = r_{\max} - r_0, \qquad
k_{\min} = \frac{2\pi}{L}, \qquad
E_{\min} = \frac{k_{\min}^2}{2m}.
```

This choice makes the layer one de Broglie wavelength wide at the design
energy. For an electron and a layer of 20 bohr, `E_min` is approximately
0.04935 hartree. Manolopoulos reports continuum reflection probabilities
below 1% at `E_min`, below 0.1% at `2 E_min`, and below 0.01% for energies
at or above `3 E_min`. [Manolopoulos (2002)](https://doi.org/10.1063/1.1517042)

The CAP is zero through `r0`. Within the layer, the implementation uses the
rational approximation

```math
V_{\mathrm{CAP}}(r) = -i E_{\min} y(x), \qquad
x = c\frac{r-r_0}{L}, \qquad r_0 < r < r_{\max},
```

```math
y(x) = a x - b x^3 + \frac{4}{(c-x)^2} - \frac{4}{(c+x)^2},
\qquad
a = 1-\frac{16}{c^3}, \qquad
b = \frac{1-17/c^3}{c^2},
```

with `c = 2.6220575542921196`.
[Manolopoulos (2002)](https://doi.org/10.1063/1.1517042)
[Woźniak et al., Appendix Eq. A1](https://arxiv.org/pdf/2007.10375#page=14)

### Endpoint behavior in time propagation

The profile evaluates the pole term using the distance to the outer boundary
directly. This preserves precision at nodes very close to the boundary.
The continuum reflection figures characterize the analytic absorber.
Reflection on a discrete grid also depends on the radial resolution and
the time integrator. For example, a scalar Crank–Nicolson step for the
damping term alone has amplification factor

```math
g = \frac{1-\Delta t\,W/2}{1+\Delta t\,W/2}.
```

Its magnitude approaches one at large `dt * W`, so the largest values near
the pole can be weakly damped by a finite Crank–Nicolson time step.

## Radial cosine mask

`RadialCosineMask(r0, n=4.0)` uses an absolute onset radius `r0` and
the exponent `1/n`. Use `0 <= r0 < r_max` and `n > 0`.

```math
M(r)=
\begin{cases}
1, & 0\le r\le r_0,\\
\displaystyle
\left[\cos\!\left(\frac{\pi}{2}
\frac{r-r_0}{r_{\max}-r_0}\right)\right]^{1/n},
& r_0<r\le r_{\max}.
\end{cases}
```

The mask reaches zero at `r_max`. Multiplying a state by `M(r)` attenuates
its probability density by `M(r)**2`. Increasing `n` weakens the
attenuation per application at interior points in the layer.

Orimo, Sato, Scrinzi, and Ishikawa use this radial profile with exponent
`1/4` after each time step in their TD-CASSCF calculations.
[Orimo et al. (2018), Eq. (40)](https://doi.org/10.1103/PhysRevA.97.023423)

The DMTDHF paper gives the same cosine argument with exponent `1/8`,
which corresponds to `n=8`.
[Zhang, Yuan, and Zhao (2015), Eq. (42)](https://doi.org/10.1016/j.cpc.2015.04.008)

For one mask application per step, the equivalent local damping rate is
`-log(M) / dt` where `M > 0`. Halving `dt` and doubling `n` preserves
the accumulated local attenuation over the same elapsed time. The full
propagation can still depend on the step size and integrator.

## Python usage with FEM-DVR

Each profile is callable as `profile(radial_grid, r_max)` and provides the
equivalent `profile.values(radial_grid, r_max)` method. The input is a
one-dimensional array of finite real radial nodes. The two CAPs return
complex values and the mask returns real factors, with one value per node.

The cubic CAP and mask accept nodes in `[0, r_max]`. The Manolopoulos CAP
requires `[0, r_max)` because it has a pole at the outer endpoint. With
homogeneous Dirichlet conditions at both ends, use `grid.r[1:-1]` for all
three profiles and pass the actual box edge as `r_max`.

```python
import numpy as np

from grid_lib.pseudospectral_grids import FEMDVR, GaussLegendreLobatto, Linear_map
from grid_lib.spherical_coordinates import CubicCAP, ManolopoulosCAP, RadialCosineMask

r_onset = 23.0
element_edges = np.array([0.0, 8.0, 16.0, r_onset, 27.0, 31.0, 35.0, 39.0, 43.0])
points_per_element = np.full(len(element_edges) - 1, 11)
grid = FEMDVR(element_edges, points_per_element, Linear_map, GaussLegendreLobatto)

r_max = element_edges[-1]
active_nodes = grid.r[1:-1]
cubic = CubicCAP(alpha=r_onset / r_max, eta=1e-4)
manolopoulos = ManolopoulosCAP(r0=r_onset, particle_mass=1.0)
mask = RadialCosineMask(r0=r_onset, n=4.0)
cubic_values = cubic(active_nodes, r_max)
manolopoulos_values = manolopoulos(active_nodes, r_max)
mask_values = mask(active_nodes, r_max)
```

For a radial-first wavefunction array `u` of shape `(n_r, n_channels)`,
the diagonal action of the chosen CAP is `cap_values[:, None] * u`, where
`cap_values` is the corresponding sampled array. The mask update is
`mask_values[:, None] * u_after_step`. The function
`mask_function(r, r_max, r0, n=4)` evaluates the same mask directly.

## References

1. A. Brown and G. G. Balint-Kurti, “Spin–orbit branching in the
   photodissociation of HF and DF. I. A time-dependent wave packet study for
   excitation from v=0,” *J. Chem. Phys.* **113**, 1870–1878 (2000).
   [doi:10.1063/1.482075](https://doi.org/10.1063/1.482075)
2. U. V. Riss and H.-D. Meyer, “Investigation on the reflection and
   transmission properties of complex absorbing potentials,”
   *J. Chem. Phys.* **105**, 1409–1419 (1996).
   [doi:10.1063/1.472003](https://doi.org/10.1063/1.472003)
3. D. E. Manolopoulos, “Derivation and reflection properties of a
   transmission-free absorbing potential,” *J. Chem. Phys.* **117**,
   9552–9559 (2002). [doi:10.1063/1.1517042](https://doi.org/10.1063/1.1517042)
4. A. P. Woźniak et al., “A systematic construction of Gaussian basis sets
   for the description of laser field ionization and high-harmonic
   generation,” *J. Chem. Phys.* **154**, 094111 (2021).
   [doi:10.1063/5.0040879](https://doi.org/10.1063/5.0040879)
5. Y. Orimo, T. Sato, A. Scrinzi, and K. L. Ishikawa, “Implementation of
   infinite-range exterior complex scaling to the time-dependent
   complete-active-space self-consistent-field method,”
   *Phys. Rev. A* **97**, 023423 (2018).
   [doi:10.1103/PhysRevA.97.023423](https://doi.org/10.1103/PhysRevA.97.023423)
6. B. Zhang, J. Yuan, and Z. Zhao, “DMTDHF: A full dimensional
   time-dependent Hartree–Fock program for diatomic molecules in strong
   laser fields,” *Comput. Phys. Commun.* **194**, 84–96 (2015).
   [doi:10.1016/j.cpc.2015.04.008](https://doi.org/10.1016/j.cpc.2015.04.008)
