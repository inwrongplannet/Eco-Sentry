# 03 Synthetic-only and Zero-shot

Generated: 2026-12-21 20:24:18

## Synthetic-only (seed 42)

- nonorm (Arm A style): test acc 100.00%, macroF1 100.00%
- norm (Arm B style, forced density): test acc 96.67%, macroF1 94.77%

## Zero-shot (synthetic-only nonorm model)

- EXP-1 (ESC-50, n=480): acc 15.62%, macroF1 14.38%
- EXP-3 (US8K, n=4732): acc 23.08%, macroF1 16.16%

### EXP-1 per-dataset/per-class
```json
{
  "gunshot": {
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "support": 0,
    "tp": 0,
    "fp": 196,
    "fn": 0
  },
  "chainsaw": {
    "precision": 0.08092485549132948,
    "recall": 0.35,
    "f1": 0.13145539906103287,
    "support": 40,
    "tp": 14,
    "fp": 159,
    "fn": 26
  },
  "vehicle": {
    "precision": 0.4696969696969697,
    "recall": 0.155,
    "f1": 0.23308270676691725,
    "support": 200,
    "tp": 31,
    "fp": 35,
    "fn": 169
  },
  "ambient": {
    "precision": 0.6666666666666666,
    "recall": 0.125,
    "f1": 0.21052631578947367,
    "support": 240,
    "tp": 30,
    "fp": 15,
    "fn": 210
  }
}
```

### EXP-3 per-dataset/per-class
```json
{
  "gunshot": {
    "precision": 0.14551333872271624,
    "recall": 0.9625668449197861,
    "f1": 0.25280898876404495,
    "support": 374,
    "tp": 360,
    "fp": 2114,
    "fn": 14
  },
  "chainsaw": {
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "support": 0,
    "tp": 0,
    "fp": 896,
    "fn": 0
  },
  "vehicle": {
    "precision": 0.538235294117647,
    "recall": 0.3104325699745547,
    "f1": 0.39376008606777835,
    "support": 2358,
    "tp": 732,
    "fp": 628,
    "fn": 1626
  },
  "ambient": {
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "support": 2000,
    "tp": 0,
    "fp": 2,
    "fn": 2000
  }
}
```

## Zero-shot (synthetic-only norm-trained model)

- EXP-1 (ESC-50): acc 16.88%, macroF1 13.50%
- EXP-3 (US8K): acc 16.40%, macroF1 11.86%
