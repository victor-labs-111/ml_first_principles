# k-means notes

objective (distortion): $J = \sum_i \|x_i - c_{a(i)}\|^2$ where $a(i)$ is the cluster of point i

lloyds algorithm alternates
1. assign every point to the closest center (minimizes J for fixed centers)
2. move each center to the mean of its points (minimizes J for fixed assignments)

both steps can only decrease J and there are finitely many assignments, so it stops.
but only at a local minimum -> depends on the init.

## things that went wrong
- python loop over the points was super slow, broadcasting `X[:, None, :] - C[None, :, :]`
  gives all the distances at once (memory n*k*d but fine here)
- empty clusters: if no point is closest to a center, the mean of nothing = nan. now the
  empty center is moved to the point farthest from its current center (sklearn does
  something similiar)
- stopping on `np.allclose(new_centers, centers)` vs stopping when the labels dont change:
  labels is exact, so switched to that

## comparing with sklearn
- give both the same init array (`n_init=1`, `algorithm="full"` which is lloyd in 1.0)
- cluster numbers can differ (my cluster 0 can be sklearn's cluster 2), so compare the
  distortion and check that the labelings are the same partition up to renaming
