# Beat the slime mould — Queen of Nerds entry

`entry.py` designs a railway from population data only: `python entry.py city.json network.json`.

Recipe: internal targets for people-near, detour and cut-off adapt to the
city's population shape (size, peak-cell density, concentration and spread),
because complete European-style networks and radial, incomplete networks on
other continents need very different amounts of track to beat. Small low-rise
cities get a people target that rises steeply with the share already living
within 10 km; concentrated but very top-heavy cities get a lower target than
concentrated metros; dense, uniformly high-rise, polycentric cities get a
raise-only guard (people-near 0.74, cut-off 0.045) against complete
East-Asian-style metros.

Population hubs plus the peaks become terminals. Candidate links come from
Delaunay triangulation and k-nearest neighbours, and links are added greedily
by exact gain in people-near, detour and cut-off per km until the internal
targets are met, then pruned. Two hub spacings are built (denser spacings for
large or dense cities) and each build goes through deterministic
post-optimisation: multi-trajectory add-one-prune-many swap search with wider
candidate neighbourhoods, pattern-search node polish, node deletion, add-two,
edge splitting and Steiner insertion, looped to a stall. Every operator is
monotone — it is accepted only if track shortens while all three internal
targets still hold — and people coverage is computed with the same track
sampling as the kit scorer. Deterministic, no stored networks, no internet.

Practice score (kit scorer, 5 cities): 57.9, real railway beaten in 5 of 5
cities (Berlin 39.0, Madrid 57.5, Seoul 61.2, Vienna 54.7, Warsaw 77.3).
Also checked on self-made cities from other continents with the kit's
`city.py`, each beating the real railway on all three tests: Osaka 66.5,
Taipei 102.1, Busan 123.3, Sydney 80.5, Toronto 81.1, Chicago 55.4 and
Buenos Aires 81.7.
