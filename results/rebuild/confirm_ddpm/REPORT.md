# Confirmatory TabDDPM experiments: report

Generated 2026-12-14 06:24 by `code/scripts/analyze_confirm_ddpm.py` from the saved predictions. Protocol: `experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md`. All intervals and tests condition on the fitted generators and models.

## Decisions (rules fixed in the protocol)

```
experiment                              verdict  rule_i_minority_f1  rule_ii_auprc  n_seeds                                        per_task_n250
         A                      Not established               False          False        3                                                  NaN
         B No scarcity advantage at these sizes               False          False        3 {"vigitel_obesity": false, "vigitel_smoking": false}
```

## Experiment A: contrasts (first arm minus second)

```
     family            task size    label               a             b  n_seeds  minority_diff  minority_ci_low  minority_ci_high  minority_p_group  minority_p_holm  auprc_diff  auprc_ci_low  auprc_ci_high  macro_diff
  A_primary covid_mortality full outer1-4   ddpm_sepaware          real        3          0.002           -0.041             0.048             0.923            0.923       0.001        -0.051          0.047       0.024
A_secondary covid_mortality full outer0-4   ddpm_sepaware          real        3          0.023           -0.018             0.063             0.261            0.523       0.013        -0.037          0.056       0.045
A_secondary covid_mortality full outer1-4   ddpm_standard          real        3         -0.059           -0.098            -0.023             0.008            0.031      -0.009        -0.046          0.020      -0.005
A_secondary covid_mortality full outer1-4 ddpm_confidence          real        3          0.007           -0.045             0.059             0.786            0.786      -0.044        -0.107          0.014      -0.022
A_secondary covid_mortality full outer1-4   ddpm_sepaware ddpm_standard        3          0.061            0.014             0.109             0.020            0.061       0.010        -0.034          0.058       0.030
```

## Experiment A: arms and benchmarks

```
           task size    folds             arm  n_seeds  minority_f1  auprc  macro_f1  sensitivity  precision  prevalence  all_positive_f1
covid_mortality full outer1-4            real        3        0.405  0.349     0.536        0.556      0.319       0.262            0.415
covid_mortality full outer1-4   ddpm_standard        3        0.346  0.339     0.531        0.410      0.306       0.262            0.415
covid_mortality full outer1-4   ddpm_sepaware        3        0.408  0.350     0.560        0.510      0.341       0.262            0.415
covid_mortality full outer1-4 ddpm_confidence        3        0.413  0.304     0.514        0.622      0.309       0.262            0.415
covid_mortality full outer0-4            real        3        0.382  0.325     0.518        0.553      0.292       0.249            0.398
covid_mortality full outer0-4   ddpm_standard        3        0.339  0.319     0.526        0.419      0.289       0.249            0.398
covid_mortality full outer0-4   ddpm_sepaware        3        0.405  0.338     0.563        0.521      0.332       0.249            0.398
covid_mortality full outer0-4 ddpm_confidence        3        0.402  0.296     0.499        0.652      0.291       0.249            0.398
```

## Experiment B: contrasts (first arm minus second)

```
     family            task size    label               a             b  n_seeds  minority_diff  minority_ci_low  minority_ci_high  minority_p_group  minority_p_holm  auprc_diff  auprc_ci_low  auprc_ci_high  macro_diff
  B_primary vigitel_obesity  250 outer0-4   ddpm_sepaware          real        3         -0.035           -0.052            -0.020             0.000            0.001      -0.010        -0.022          0.001      -0.004
  B_primary vigitel_obesity  500 outer0-4   ddpm_sepaware          real        3         -0.027           -0.041            -0.012             0.000            0.001       0.001        -0.011          0.013       0.006
  B_primary vigitel_obesity 1000 outer0-4   ddpm_sepaware          real        3         -0.042           -0.056            -0.029             0.000            0.001      -0.007        -0.019          0.005       0.000
  B_primary vigitel_smoking  250 outer0-4   ddpm_sepaware          real        3         -0.027           -0.043            -0.012             0.001            0.001      -0.027        -0.041         -0.015      -0.009
  B_primary vigitel_smoking  500 outer0-4   ddpm_sepaware          real        3         -0.072           -0.090            -0.053             0.000            0.001      -0.026        -0.040         -0.013      -0.015
  B_primary vigitel_smoking 1000 outer0-4   ddpm_sepaware          real        3         -0.031           -0.047            -0.016             0.000            0.001      -0.019        -0.032         -0.008      -0.004
B_secondary vigitel_obesity full outer0-4   ddpm_sepaware          real        3         -0.056           -0.069            -0.044             0.000            0.003      -0.030        -0.041         -0.020      -0.017
B_secondary vigitel_obesity  250 outer0-4   ddpm_standard          real        3         -0.058           -0.072            -0.045             0.000            0.003      -0.014        -0.023         -0.004      -0.009
B_secondary vigitel_obesity  250 outer0-4 ddpm_confidence          real        3          0.008           -0.008             0.024             0.316            1.000       0.005        -0.006          0.015       0.011
B_secondary vigitel_obesity  250 outer0-4   ddpm_sepaware ddpm_standard        3          0.023            0.008             0.039             0.005            0.060       0.003        -0.007          0.014       0.005
B_secondary vigitel_obesity  500 outer0-4   ddpm_standard          real        3         -0.026           -0.038            -0.015             0.000            0.003      -0.015        -0.024         -0.006      -0.016
B_secondary vigitel_obesity  500 outer0-4 ddpm_confidence          real        3          0.011           -0.003             0.025             0.127            0.928       0.004        -0.007          0.016       0.003
B_secondary vigitel_obesity  500 outer0-4   ddpm_sepaware ddpm_standard        3         -0.001           -0.015             0.013             0.932            1.000       0.015         0.006          0.026       0.022
B_secondary vigitel_obesity 1000 outer0-4   ddpm_standard          real        3         -0.056           -0.068            -0.044             0.000            0.003      -0.020        -0.031         -0.010      -0.010
B_secondary vigitel_obesity 1000 outer0-4 ddpm_confidence          real        3         -0.001           -0.012             0.010             0.821            1.000      -0.004        -0.017          0.009      -0.019
B_secondary vigitel_obesity 1000 outer0-4   ddpm_sepaware ddpm_standard        3          0.014           -0.000             0.027             0.047            0.420       0.013         0.001          0.026       0.011
B_secondary vigitel_obesity full outer0-4   ddpm_standard          real        3         -0.029           -0.039            -0.020             0.000            0.003      -0.019        -0.029         -0.009      -0.020
B_secondary vigitel_obesity full outer0-4 ddpm_confidence          real        3         -0.024           -0.036            -0.012             0.000            0.003      -0.014        -0.027         -0.002      -0.024
B_secondary vigitel_obesity full outer0-4   ddpm_sepaware ddpm_standard        3         -0.027           -0.039            -0.016             0.000            0.003      -0.011        -0.021         -0.001       0.002
B_secondary vigitel_smoking full outer0-4   ddpm_sepaware          real        3         -0.026           -0.041            -0.012             0.001            0.014      -0.022        -0.034         -0.010      -0.002
B_secondary vigitel_smoking  250 outer0-4   ddpm_standard          real        3         -0.074           -0.090            -0.058             0.000            0.003      -0.027        -0.039         -0.017      -0.019
B_secondary vigitel_smoking  250 outer0-4 ddpm_confidence          real        3         -0.030           -0.047            -0.012             0.001            0.012      -0.029        -0.043         -0.015      -0.037
B_secondary vigitel_smoking  250 outer0-4   ddpm_sepaware ddpm_standard        3          0.047            0.030             0.063             0.000            0.003       0.000        -0.011          0.011       0.009
B_secondary vigitel_smoking  500 outer0-4   ddpm_standard          real        3         -0.047           -0.062            -0.033             0.000            0.003      -0.023        -0.034         -0.013      -0.013
B_secondary vigitel_smoking  500 outer0-4 ddpm_confidence          real        3         -0.023           -0.038            -0.007             0.003            0.040      -0.023        -0.037         -0.010      -0.027
B_secondary vigitel_smoking  500 outer0-4   ddpm_sepaware ddpm_standard        3         -0.025           -0.042            -0.007             0.006            0.065      -0.003        -0.016          0.010      -0.002
B_secondary vigitel_smoking 1000 outer0-4   ddpm_standard          real        3         -0.036           -0.050            -0.022             0.000            0.003      -0.037        -0.050         -0.025      -0.016
B_secondary vigitel_smoking 1000 outer0-4 ddpm_confidence          real        3         -0.011           -0.026             0.003             0.116            0.928      -0.007        -0.021          0.007      -0.003
B_secondary vigitel_smoking 1000 outer0-4   ddpm_sepaware ddpm_standard        3          0.005           -0.009             0.018             0.499            1.000       0.018         0.008          0.029       0.012
B_secondary vigitel_smoking full outer0-4   ddpm_standard          real        3         -0.019           -0.031            -0.007             0.002            0.030      -0.033        -0.047         -0.019      -0.008
B_secondary vigitel_smoking full outer0-4 ddpm_confidence          real        3         -0.009           -0.021             0.003             0.129            0.928      -0.017        -0.030         -0.003      -0.005
B_secondary vigitel_smoking full outer0-4   ddpm_sepaware ddpm_standard        3         -0.007           -0.020             0.005             0.256            1.000       0.011         0.001          0.022       0.007
```

## Experiment B: arms and benchmarks

```
           task size    folds             arm  n_seeds  minority_f1  auprc  macro_f1  sensitivity  precision  prevalence  all_positive_f1
vigitel_obesity  250 outer0-4            real        3        0.304  0.239     0.550        0.402      0.245       0.170            0.291
vigitel_obesity  250 outer0-4   ddpm_standard        3        0.245  0.225     0.542        0.256      0.238       0.170            0.291
vigitel_obesity  250 outer0-4   ddpm_sepaware        3        0.268  0.228     0.546        0.308      0.239       0.170            0.291
vigitel_obesity  250 outer0-4 ddpm_confidence        3        0.312  0.243     0.561        0.397      0.258       0.170            0.291
vigitel_obesity  500 outer0-4            real        3        0.330  0.247     0.561        0.458      0.259       0.170            0.291
vigitel_obesity  500 outer0-4   ddpm_standard        3        0.303  0.232     0.545        0.418      0.241       0.170            0.291
vigitel_obesity  500 outer0-4   ddpm_sepaware        3        0.303  0.248     0.567        0.347      0.271       0.170            0.291
vigitel_obesity  500 outer0-4 ddpm_confidence        3        0.340  0.251     0.564        0.487      0.263       0.170            0.291
vigitel_obesity 1000 outer0-4            real        3        0.346  0.263     0.567        0.498      0.266       0.170            0.291
vigitel_obesity 1000 outer0-4   ddpm_standard        3        0.291  0.243     0.557        0.344      0.258       0.170            0.291
vigitel_obesity 1000 outer0-4   ddpm_sepaware        3        0.304  0.255     0.567        0.355      0.272       0.170            0.291
vigitel_obesity 1000 outer0-4 ddpm_confidence        3        0.345  0.259     0.548        0.558      0.250       0.170            0.291
vigitel_smoking  250 outer0-4            real        3        0.267  0.206     0.560        0.364      0.213       0.123            0.219
vigitel_smoking  250 outer0-4   ddpm_standard        3        0.193  0.179     0.541        0.195      0.197       0.123            0.219
vigitel_smoking  250 outer0-4   ddpm_sepaware        3        0.240  0.179     0.550        0.305      0.202       0.123            0.219
vigitel_smoking  250 outer0-4 ddpm_confidence        3        0.238  0.178     0.523        0.391      0.173       0.123            0.219
vigitel_smoking  500 outer0-4            real        3        0.296  0.229     0.577        0.404      0.234       0.123            0.219
vigitel_smoking  500 outer0-4   ddpm_standard        3        0.249  0.206     0.564        0.284      0.236       0.123            0.219
vigitel_smoking  500 outer0-4   ddpm_sepaware        3        0.224  0.203     0.562        0.213      0.248       0.123            0.219
vigitel_smoking  500 outer0-4 ddpm_confidence        3        0.273  0.207     0.549        0.427      0.206       0.123            0.219
vigitel_smoking 1000 outer0-4            real        3        0.312  0.247     0.583        0.443      0.241       0.123            0.219
vigitel_smoking 1000 outer0-4   ddpm_standard        3        0.276  0.210     0.567        0.366      0.225       0.123            0.219
vigitel_smoking 1000 outer0-4   ddpm_sepaware        3        0.281  0.228     0.579        0.332      0.248       0.123            0.219
vigitel_smoking 1000 outer0-4 ddpm_confidence        3        0.301  0.240     0.581        0.405      0.241       0.123            0.219
vigitel_obesity full outer0-4            real        3        0.375  0.284     0.587        0.536      0.288       0.170            0.291
vigitel_obesity full outer0-4   ddpm_standard        3        0.345  0.265     0.567        0.495      0.266       0.170            0.291
vigitel_obesity full outer0-4   ddpm_sepaware        3        0.318  0.253     0.569        0.389      0.271       0.170            0.291
vigitel_obesity full outer0-4 ddpm_confidence        3        0.351  0.270     0.562        0.533      0.263       0.170            0.291
vigitel_smoking full outer0-4            real        3        0.344  0.291     0.605        0.472      0.271       0.123            0.219
vigitel_smoking full outer0-4   ddpm_standard        3        0.325  0.259     0.597        0.431      0.262       0.123            0.219
vigitel_smoking full outer0-4   ddpm_sepaware        3        0.318  0.270     0.603        0.364      0.288       0.123            0.219
vigitel_smoking full outer0-4 ddpm_confidence        3        0.335  0.275     0.600        0.460      0.265       0.123            0.219
```

## Memorization diagnostics (mean over units)

```
           task size             arm  exact_match_fraction  dcr_median  mia_auc
covid_mortality full ddpm_confidence                 0.022       0.031    0.568
covid_mortality full   ddpm_sepaware                 0.023       0.010    0.700
covid_mortality full   ddpm_standard                 0.006       0.029    0.777
vigitel_obesity  250 ddpm_confidence                 0.000       3.006    0.522
vigitel_obesity  250   ddpm_sepaware                 0.000       2.676    0.539
vigitel_obesity  250   ddpm_standard                 0.000       3.203    0.559
vigitel_obesity  500 ddpm_confidence                 0.000       2.791    0.515
vigitel_obesity  500   ddpm_sepaware                 0.000       2.416    0.522
vigitel_obesity  500   ddpm_standard                 0.000       2.949    0.535
vigitel_obesity 1000 ddpm_confidence                 0.000       2.583    0.515
vigitel_obesity 1000   ddpm_sepaware                 0.000       2.213    0.515
vigitel_obesity 1000   ddpm_standard                 0.000       2.734    0.519
vigitel_obesity full ddpm_confidence                 0.000       2.236    0.502
vigitel_obesity full   ddpm_sepaware                 0.000       1.849    0.502
vigitel_obesity full   ddpm_standard                 0.000       2.366    0.503
vigitel_smoking  250 ddpm_confidence                 0.000       1.857    0.602
vigitel_smoking  250   ddpm_sepaware                 0.000       1.430    0.610
vigitel_smoking  250   ddpm_standard                 0.000       1.879    0.790
vigitel_smoking  500 ddpm_confidence                 0.000       1.931    0.606
vigitel_smoking  500   ddpm_sepaware                 0.000       1.761    0.606
vigitel_smoking  500   ddpm_standard                 0.000       1.904    0.770
vigitel_smoking 1000 ddpm_confidence                 0.000       2.316    0.604
vigitel_smoking 1000   ddpm_sepaware                 0.000       2.155    0.604
vigitel_smoking 1000   ddpm_standard                 0.000       2.399    0.676
vigitel_smoking full ddpm_confidence                 0.000       2.527    0.520
vigitel_smoking full   ddpm_sepaware                 0.000       2.359    0.519
vigitel_smoking full   ddpm_standard                 0.000       2.678    0.528
```

## Generator time per fit (seconds, mean)

```
           task size  fit_seconds  sample_seconds
covid_mortality full      844.070          32.979
vigitel_obesity  250      418.049          17.585
vigitel_obesity  500      704.875          34.827
vigitel_obesity 1000     1402.425          71.271
vigitel_obesity full     1563.948         307.840
vigitel_smoking  250      594.538          23.058
vigitel_smoking  500     1099.446          53.359
vigitel_smoking 1000     2111.453         104.489
vigitel_smoking full     2281.410         433.238
```

Devices: cpu

## Exclusions

None.
