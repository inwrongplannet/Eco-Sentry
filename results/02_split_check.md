# 02 Split Check

Generated: 2026-12-21 20:05:07

## FSC-22 handling
- No official fold column in FSC-22 metadata.
- Deterministic fold assignment: round-robin by recording_id within class, seed=42, n_folds=5.
- Recording IDs used as grouping key (no source recording crosses splits).

## US8K cap (EXP-4 cap=60/category)

Selected evenly across 10 folds (seed=42).

```json
{
  "gunshot": {
    "1": 6,
    "2": 6,
    "3": 6,
    "4": 6,
    "5": 6,
    "6": 6,
    "7": 6,
    "8": 6,
    "9": 6,
    "10": 6
  },
  "chainsaw": {
    "1": 0,
    "2": 0,
    "3": 0,
    "4": 0,
    "5": 0,
    "6": 0,
    "7": 0,
    "8": 0,
    "9": 0,
    "10": 0
  },
  "vehicle": {
    "1": 18,
    "2": 18,
    "3": 18,
    "4": 18,
    "5": 18,
    "6": 18,
    "7": 18,
    "8": 18,
    "9": 18,
    "10": 18
  },
  "ambient": {
    "1": 12,
    "2": 12,
    "3": 12,
    "4": 12,
    "5": 12,
    "6": 12,
    "7": 12,
    "8": 12,
    "9": 12,
    "10": 12
  }
}
```

## FSC-22 (EXP-4)

```json
{
  "n_raw": 150,
  "n_selected": 150,
  "raw_by_category": {
    "Chainsaw": 75,
    "Gunshot": 75
  },
  "skipped": 0,
  "cap_per_category": null,
  "cap_report": {
    "uncapped": true
  },
  "fold_assignment": "deterministic round-robin by recording_id within class, seed=42, n_folds=5",
  "folds_selected": {
    "1": 30,
    "2": 30,
    "3": 30,
    "4": 30,
    "5": 30
  },
  "folds_selected_by_class": {
    "gunshot": {
      "1": 15,
      "2": 15,
      "3": 15,
      "4": 15,
      "5": 15
    },
    "chainsaw": {
      "1": 15,
      "2": 15,
      "3": 15,
      "4": 15,
      "5": 15
    },
    "vehicle": {
      "1": 0,
      "2": 0,
      "3": 0,
      "4": 0,
      "5": 0
    },
    "ambient": {
      "1": 0,
      "2": 0,
      "3": 0,
      "4": 0,
      "5": 0
    }
  },
  "recording_id_unique_chainsaw": 75,
  "recording_id_unique_gunshot": 75
}
```

## ESC-50

```json
{
  "n": 480,
  "by_category": {
    "chirping_birds": 40,
    "thunderstorm": 40,
    "chainsaw": 40,
    "airplane": 40,
    "train": 40,
    "wind": 40,
    "car_horn": 40,
    "crackling_fire": 40,
    "helicopter": 40,
    "rain": 40,
    "engine": 40,
    "crickets": 40
  },
  "folds": {
    "1": 96,
    "2": 96,
    "3": 96,
    "4": 96,
    "5": 96
  }
}
```

## EXP-5 caps

US8K cap per category: 400

```json
{
  "gunshot": {
    "1": 35,
    "2": 35,
    "3": 36,
    "4": 38,
    "5": 40,
    "6": 46,
    "7": 51,
    "8": 30,
    "9": 31,
    "10": 32
  },
  "chainsaw": {
    "1": 0,
    "2": 0,
    "3": 0,
    "4": 0,
    "5": 0,
    "6": 0,
    "7": 0,
    "8": 0,
    "9": 0,
    "10": 0
  },
  "vehicle": {
    "1": 116,
    "2": 122,
    "3": 123,
    "4": 133,
    "5": 155,
    "6": 108,
    "7": 108,
    "8": 110,
    "9": 112,
    "10": 113
  },
  "ambient": {
    "1": 80,
    "2": 80,
    "3": 80,
    "4": 80,
    "5": 80,
    "6": 80,
    "7": 80,
    "8": 80,
    "9": 80,
    "10": 80
  }
}
```

```json
{
  "n_raw": 150,
  "n_selected": 150,
  "raw_by_category": {
    "Chainsaw": 75,
    "Gunshot": 75
  },
  "skipped": 0,
  "cap_per_category": null,
  "cap_report": {
    "uncapped": true
  },
  "fold_assignment": "deterministic round-robin by recording_id within class, seed=42, n_folds=5",
  "folds_selected": {
    "1": 30,
    "2": 30,
    "3": 30,
    "4": 30,
    "5": 30
  },
  "folds_selected_by_class": {
    "gunshot": {
      "1": 15,
      "2": 15,
      "3": 15,
      "4": 15,
      "5": 15
    },
    "chainsaw": {
      "1": 15,
      "2": 15,
      "3": 15,
      "4": 15,
      "5": 15
    },
    "vehicle": {
      "1": 0,
      "2": 0,
      "3": 0,
      "4": 0,
      "5": 0
    },
    "ambient": {
      "1": 0,
      "2": 0,
      "3": 0,
      "4": 0,
      "5": 0
    }
  },
  "recording_id_unique_chainsaw": 75,
  "recording_id_unique_gunshot": 75
}
```
