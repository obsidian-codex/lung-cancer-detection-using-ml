# Lung Nodule Screening System (LUNA16)

A 3D deep learning pipeline for detecting lung nodules from CT scans. Built as a learning project to understand medical imaging, volumetric CNNs, and the messy realities of building ML systems that actually run.

**What this is:** A research prototype. It finds suspicious regions in CT scans. That's it.

**What this isn't:** A diagnostic tool. Don't use this for anything clinical.

---

## Why I Built This

I wanted to work on something harder than the usual classification problems. Medical imaging seemed like a good challenge because:

- The data is 3D (can't just flatten everything)
- The targets are tiny (nodules are often <10mm)
- The imbalance is brutal (99.9% of the volume is healthy tissue)
- You can't fake your way through it

The LUNA16 dataset gave me real CT scans with radiologist annotations. I figured if I could get *anything* working on this, I'd actually learn something.

---

## What's Inside

```
ml/
├── train.py          # Training loop with early stopping
├── model.py          # 3D U-Net (nothing fancy, just works)
├── preprocessing.py  # HU windowing, normalization
├── dataset.py        # Patch extraction with augmentation
├── losses.py         # Dice + Focal (because class imbalance is real)
├── app.py            # Flask API for inference
└── outputs/
    └── checkpoints/  # Saved model weights

frontend/             # React dashboard for visualization
```

---

## The Model

It's a 3D U-Net. 4 levels, instance normalization, nothing exotic.

I went with U-Net because:
1. Skip connections help with small targets
2. It's proven in medical imaging
3. Simpler architectures are easier to debug when things break (and they will)

**Why Instance Norm instead of Batch Norm?**  
Because my batch size is 1-2 due to VRAM limits. BatchNorm statistics become garbage at that scale.

**Why Dice + Focal loss?**  
Dice handles the global overlap. Focal forces the model to pay attention to hard examples instead of just predicting "no nodule everywhere" and calling it a day.

---

## Running It

### Setup

```bash
# Create environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Training (if you have the data)

You'll need the LUNA16 dataset. Set the path:

```bash
# Windows
$env:LUNA16_DATASET_DIR = "D:\Path\To\LUNA16"

# Linux/Mac
export LUNA16_DATASET_DIR="/path/to/luna16"
```

Then:
```bash
python ml/prepare_cache.py  # Preprocess (takes a while)
python ml/train.py          # Train the model
```

### Inference

```bash
python ml/app.py  # Starts API on port 5000
```

Or just double-click `run_all.bat` on Windows — it starts both backend and frontend.

---

## Results?

Honestly, mixed. 

The model learns *something*. It finds regions that look suspicious. But:
- False positive rate is high (expected for a Stage-1 screener)
- I haven't done rigorous cross-validation
- The metrics I report are from a small validation set

The Dice score hovers around 0.5, which isn't great but isn't random either. For a first attempt at 3D medical imaging on consumer hardware, I'll take it.

---

## Known Issues

- **Slow inference.** Processing a full CT scan takes 20-30 seconds because of the sliding window approach. Could be optimized with better batching.
  
- **Memory hungry.** 3D convolutions eat VRAM. If you're on anything less than 6GB, you'll need to reduce patch sizes.

- **No real validation.** I haven't tested this on external datasets. Performance on non-LUNA16 scans is unknown.

- **Grad-CAM is qualitative.** The attention maps look nice but they're not calibrated. Don't read too much into them.

---

## What I Learned

1. **Medical imaging is its own world.** DICOM files, Hounsfield units, variable slice spacing — nothing from standard CV transferred directly.

2. **3D is expensive.** Memory management matters. You can't just throw bigger batches at the problem.

3. **Metrics lie.** 99% accuracy means nothing when 99.9% of pixels are background.

4. **Building the full stack is harder than the model.** The Flask API, file handling, and frontend took more time than the neural network.

---

## Disclaimer

This is a student project. It's not validated, not approved, and not suitable for clinical use.

The outputs are probability estimates from a neural network. They require interpretation by qualified professionals. If you're actually trying to detect lung cancer, go see a doctor.

---

## License

MIT. Do whatever you want with it.
