# Beat the slime mould — Queen of Nerds entry

`entry.py` designs a railway from population data only: `python entry.py city.json network.json`.

Recipe: internal targets for people-near, detour and cut-off adapt to the
city's population shape (size, peak cell density, concentration, spread),
because complete European-style networks and radial, incomplete networks on
other continents need very different amounts of track to beat. Population
hubs plus the peaks become terminals; candidate links come from Delaunay
triangulation and k-nearest neighbours. Several hub spacings are built,
links are added greedily by exact gain in people-near, detour and cut-off
per km until the internal targets are met, then pruned and improved by
add-one/prune-many swap local search. Finally non-peak nodes are polished
toward neighbour/population centroids whenever the move shortens track
while every target still holds. Deterministic, no stored networks, no
internet.

Practice score (kit scorer, 5 cities): 66.2, real railway beaten in 5 of 5
cities (Berlin 43.6, Madrid 59.7, Seoul 71.5, Vienna 62.6, Warsaw 93.4).
Also checked on self-made cities from other continents with the kit's
`city.py`: Toronto 89.5, Chicago 58.9, Buenos Aires 86.3, each beating the
real railway on all three tests.
