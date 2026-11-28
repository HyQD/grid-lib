# Manolopoulos complex absorbing potential

`ManolopoulosCAP` evaluates a purely imaginary radial potential that damps
outgoing waves near the edge of a finite grid. It adds a local term
`V_CAP = -i W` to the Hamiltonian, with `W >= 0`. The profile rises from
zero at the onset to an inverse-square pole at the outer boundary. The pole
eliminates transmission in the continuum scattering problem.
[Manolopoulos (2002)](https://doi.org/10.1063/1.1517042)

## Profile and parametrization

Let `r0` be the onset radius, `r_max` the outer boundary, and `particle_mass`
the mass in electron masses. In atomic units the layer width and design
kinetic energy are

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

## Example with FEM-DVR

Construct the profile with `ManolopoulosCAP(r0, particle_mass=1.0)` and
evaluate it with `cap(radial_grid, r_max)`. With homogeneous Dirichlet
conditions at both ends, use the active grid `grid.r[1:-1]` and pass the
actual box boundary as `r_max`. The profile accepts radii in
`[0, r_max)` because the outer endpoint is the pole.

```python
import numpy as np

from grid_lib.pseudospectral_grids import FEMDVR, GaussLegendreLobatto, Linear_map
from grid_lib.spherical_coordinates import ManolopoulosCAP

element_edges = np.array([0.0, 8.0, 16.0, 23.0, 27.0, 31.0, 35.0, 39.0, 43.0])
points_per_element = np.full(len(element_edges) - 1, 11)
grid = FEMDVR(element_edges, points_per_element, Linear_map, GaussLegendreLobatto)

cap = ManolopoulosCAP(r0=23.0, particle_mass=1.0)
cap_values = cap(grid.r[1:-1], r_max=element_edges[-1])
```

The returned one-dimensional complex array has one value per active radial
node. In a radial-first spherical-harmonic coefficient array `u` of shape
`(n_r, n_channels)`, the diagonal potential action is `cap_values[:, None] * u`.
The alias `cap.values(radial_grid, r_max)` returns the same values.

## Endpoint behavior in time propagation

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

## References

1. D. E. Manolopoulos, “Derivation and reflection properties of a
   transmission-free absorbing potential,” *J. Chem. Phys.* **117**,
   9552–9559 (2002). [doi:10.1063/1.1517042](https://doi.org/10.1063/1.1517042)
2. A. P. Woźniak et al., “A systematic construction of Gaussian basis sets
   for the description of laser field ionization and high-harmonic
   generation,” *J. Chem. Phys.* **154**, 094111 (2021).
   [doi:10.1063/5.0040879](https://doi.org/10.1063/5.0040879)
