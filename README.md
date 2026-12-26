# Beat the slime mould — Queen of Nerds entry

`entry.py` designs a railway from population data only: `python entry.py city.json network.json`.

Recipe: internal targets for people-near, detour and cut-off adapt to the
city's population shape (size, peak cell density, concentration, spread),
because complete European-style networks and radial, incomplete networks on
other continents need very different amounts of track to beat. Small
low-rise cities whose population hugs the centre get targets that follow
the share already within 10 km (their real networks are usually weak);
dense, uniformly high-rise, polycentric cities get a raise-only guard
(people-near 0.74, cut-off 0.045) against complete East-Asian-style metros.
Population hubs plus the peaks become terminals; candidate links come from
Delaunay triangulation and k-nearest neighbours. Several hub spacings are
built, links are added greedily by exact gain in people-near, detour and
cut-off per km until the internal targets are met, then pruned and improved
by add-one/prune-many swap local search (12 rounds, top 90). Finally
non-peak nodes are polished toward neighbour/population centroids whenever
the move shortens track while every target still holds. Deterministic, no
stored networks, no internet.

Practice score (kit scorer, 5 cities): 63.1, real railway beaten in 5 of 5
cities (Berlin 43.3, Madrid 59.3, Seoul 70.0, Vienna 58.3, Warsaw 84.8).
Also checked on self-made cities from other continents with the kit's
`city.py`: Osaka 78.7 (real people-near 0.722 / cut-off 0.054 — the guard
city), Toronto 89.5, Chicago 58.9, Buenos Aires 86.3, each beating the
real railway on all three tests.
