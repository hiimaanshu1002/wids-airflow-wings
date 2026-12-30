# Midterm Progress Report — Predicting Airflow around Airfoil using ML
 
**Metric:** Per-channel relative L2 error, evaluated in physical units on fluid pixels only. Lower is better.

## 1. Results

| Model | Pressure | Velocity x | Velocity y |
|---|---:|---:|---:|
| Mean-field baseline | 2.0656 | 0.6999 | 1.0935 |
| CNN (L1) | 0.6012 | 0.0686 | 0.1937 |
| U-Net | 0.5556 | 0.0479 | 0.1171 |
| FNO (32 modes, padding 0.125) | 0.5086 | 0.0393 | 0.0816 |
| FNO (32 modes, no padding) | **0.5067** | **0.0375** | **0.0799** |

The FNO with 32 modes and no padding has the lowest recorded validation error in all three channels. The prediction figure below was produced by the trained 32-mode FNO **with** padding (the model loaded in the Week 3 prediction cell); its validation errors are the padded row above. The no-padding run was marginally better numerically, but the notebook did not generate prediction plots for that checkpoint.

The Week 2 notebook also reports a U-Net without skip connections (0.5604, 0.0576, 0.1388), and a CNN trained with MSE (0.7601, 0.0712, 0.2161). These are omitted from the main comparison table because the requested table is baseline, CNN, U-Net and FNO.

## 2. Prediction vs truth vs absolute error

The following plots show three validation samples for the trained 32-mode FNO with padding. Each sample has rows for pressure, velocity x and velocity y, and columns for truth, prediction and absolute error.

![FNO validation predictions: truth, prediction and absolute error for three samples](midterm_assets/fno32_validation_predictions.png)

## 3. Progress note

### What I have done
- Loaded and inspected the airfoil-flow dataset. The inputs are free-stream velocity components and an airfoil mask; the targets are pressure and the two velocity components.
- Established the mean-field baseline and implemented the fluid-pixel-masked loss and per-channel relative L2 validation metric.
- Built and trained a CNN and a four-level U-Net. The U-Net skip connections improved the velocity-channel errors compared with the plain CNN.
- Implemented and tested an FNO with 8, 16 and 32 Fourier modes, then compared the 32-mode model with and without domain padding.
- Kept the comparison on the common validation split and training setup. The 32-mode FNO gave the best validation results among the reported models.

### What is not working / limitations so far
- Pressure remains the hardest channel: its relative L2 error is much larger than either velocity-channel error for every learned model.
- The 32-mode FNO without padding is only slightly better than the padded version. This small difference may not be meaningful without repeating runs across seeds.
- The Week 2 and Week 3 notebooks contain seed-0 results. The additional seed-1 and seed-2 runs are not shown as completed in the notebook outputs, so the current table is not a multi-seed comparison.
- The prediction plots available here are from the padded FNO checkpoint, not the numerically best no-padding checkpoint.

### What I still do not fully understand
- Why the pressure field is consistently much harder to predict accurately than the velocity components.
- How the UNO architecture combines a U-shaped multi-resolution structure with Fourier/neural-operator layers, and whether that combination will help capture both global flow patterns and local changes near the airfoil.
- Whether the small gain from removing FNO padding is repeatable across different random seeds.

## 4. Week 4 model proposal: U-shaped Neural Operator (UNO)

**Chosen model from the Week 4 list:** U-shaped neural operator (UNO).

I want to try UNO because it combines two useful ideas from the models already tested:

- The U-Net uses an encoder-decoder structure and skip connections to preserve spatial details at different resolutions.
- The FNO uses Fourier-space operations to capture global relationships in the flow field.

UNO uses FNO/neural-operator blocks inside a U-shaped, multi-resolution architecture. My expectation is that it may retain the U-Net's ability to recover local details around the airfoil while also learning the broader flow relationships that helped the FNO perform well. This is a hypothesis to test, not a result.

### Rough implementation plan
1. Use the same input and output format as the earlier models: three input channels (free-stream x, free-stream y and mask) and three output channels (pressure, velocity x and velocity y), on the same 128 × 128 grid.
2. Use the `UNO` implementation from the `neuraloperator` library if its installed version supports the required interface; otherwise implement a small U-shaped operator with Fourier layers.
3. Start with a moderate channel width and a few resolution levels to fit the same Kaggle T4 training budget.
4. Keep the same training/validation split, masked L1 loss, optimizer and training-time budget so the comparison with U-Net and FNO remains fair.
5. Train seed 0, inspect predictions and validation errors per channel, then change one architectural setting for a controlled variant.

The main question for Week 4 is whether adding the U-shaped multi-scale structure to an operator model improves the pressure and velocity predictions, especially near the airfoil, compared with the current FNO.
