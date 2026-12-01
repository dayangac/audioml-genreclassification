# Evaluation, GTZAN fault-filtered split

train 442 / valid 197 / test 290 clips. Models fitted on train only.
Final model, highest validation accuracy: **AST + LDA + kNN**.
Test scores of the other models are for comparison only.
Intervals: 10000 bootstrap resamples of the clips. MLP rows average 3 seeds.

## All approaches

```
             approach  train acc  valid acc  test acc test acc 95% CI  precision  recall  macro F1 final minus this (95% CI)
Dummy (most frequent)      0.109      0.102     0.107  0.072 to 0.145      0.011   0.100     0.019 +0.748 (+0.697 to +0.797)
                  SVM      0.977      0.635     0.624  0.566 to 0.679      0.638   0.630     0.623 +0.231 (+0.176 to +0.290)
  Logistic regression      1.000      0.558     0.610  0.555 to 0.666      0.617   0.613     0.606 +0.245 (+0.186 to +0.303)
                  kNN      0.808      0.528     0.510  0.452 to 0.566      0.509   0.515     0.502 +0.345 (+0.283 to +0.407)
            LDA + kNN      1.000      0.650     0.586  0.528 to 0.641      0.572   0.594     0.572 +0.269 (+0.210 to +0.331)
                  MLP      1.000      0.607     0.620  0.564 to 0.674      0.629   0.624     0.614 +0.236 (+0.178 to +0.294)
            AST + kNN      0.912      0.766     0.803  0.755 to 0.848      0.801   0.810     0.795 +0.052 (+0.014 to +0.093)
      AST + LDA + kNN      0.998      0.802     0.855  0.814 to 0.893      0.868   0.856     0.858                         -
            AST + MLP      1.000      0.788     0.834  0.791 to 0.875      0.834   0.838     0.832 +0.021 (-0.009 to +0.051)
```

## Per genre on test, AST + LDA + kNN

```
           clips  precision  recall    f1
blues         31      0.929   0.839 0.881
classical     31      1.000   1.000 1.000
country       30      0.920   0.767 0.836
disco         29      0.750   0.931 0.831
hiphop        27      0.852   0.852 0.852
jazz          27      0.897   0.963 0.929
metal         27      0.893   0.926 0.909
pop           30      0.857   0.800 0.828
reggae        26      0.950   0.731 0.826
rock          32      0.632   0.750 0.686
```

42 wrong test clips are listed in `evaluation/test_mistakes.csv`.

## Clips outside GTZAN (95 FMA clips, reported separately)

```
             approach  outside acc outside acc 95% CI  precision  recall  macro F1
Dummy (most frequent)        0.105     0.042 to 0.168      0.011   0.100     0.019
      AST + LDA + kNN        0.568     0.463 to 0.663      0.556   0.559     0.546
```

### Per genre, AST + LDA + kNN

```
           clips  precision  recall    f1  GTZAN test recall
blues         10      0.364   0.400 0.381              0.839
classical     10      0.818   0.900 0.857              1.000
country        9      0.556   0.556 0.556              0.767
disco          6      0.286   0.333 0.308              0.931
hiphop        10      0.571   0.800 0.667              0.852
jazz          10      0.875   0.700 0.778              0.963
metal         10      0.538   0.700 0.609              0.926
pop           10      0.500   0.200 0.286              0.800
reggae        10      0.800   0.800 0.800              0.731
rock          10      0.250   0.200 0.222              0.750
```

