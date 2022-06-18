# ml-from-scratch

Implementing some ML algorithms from scratch with numpy to actualy understand how they work
(spring 2022, next to my intro ML class). Nothing here is meant to be fast or used for real
work, use scikit-learn for that :)

## What's in here

| file | what |
| --- | --- |
| `mlscratch/linear_model.py` | linear + logistic regression with gradient descent, stable sigmoid / log loss, l2 for logistic |
| `mlscratch/pca.py` | PCA with the SVD |
| `mlscratch/kmeans.py` | k-means (lloyd), handles empty clusters |
| `mlscratch/gradcheck.py` | centred finite difference gradient check |
| `mlscratch/preprocessing.py` | standard scaler (constant columns are ok) |
| `mlscratch/model_selection.py` | k-fold cross validation |
| `notes/` | my derivations |
| `examples/` | small demos |

## Setup

Python 3.9

```
pip install -r requirements.txt
```

## Tests

```
pytest
```

The tests check the gradients against centred differences, compare everything with
`np.linalg.lstsq` / scikit-learn (up to sign for PCA and up to relabeling for k-means) and
some edge cases (huge logits, constant columns, empty clusters, lr too big).

## Examples

```
python examples/linreg_demo.py
python examples/logreg_demo.py
python examples/logreg_cv.py
python examples/lr_sensitivity.py
python examples/pca_iris.py
python examples/kmeans_demo.py
```

All seeds are fixed in the scripts. Plots go to `figures/`.

What I got for the learning rate experiment (predicted the threshold first, then ran it):

```
$ python examples/lr_sensitivity.py
eigenvalues of H: [0.926 1.068 8.622]
predicted: converges for lr < 0.2320

      lr  predicted  iters  converged   final loss
  0.0100   converge   2004       True     0.005289
  0.0500   converge    394       True     0.005289
  0.1000   converge    193       True     0.005289
  0.2000   converge     92       True     0.005289
  0.2088   converge     94       True     0.005289
  0.2552    diverge   1927      False          inf
```

and gradient descent vs least squares:

```
$ python examples/linreg_demo.py
gradient descent: [4.22215102 2.96846757]
iterations: 1017 converged: True
lstsq:            [4.22215108 2.96846751]
max abs diff: 6.15e-08
```

## References

- Bishop, *Pattern Recognition and Machine Learning* (2006)
- Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning* (2009)
- the lecture notes from my ML class
