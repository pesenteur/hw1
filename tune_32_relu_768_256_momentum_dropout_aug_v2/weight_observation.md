# Weight Visualization And Spatial Pattern Observation

## Model Summary

- Model: three-layer MLP trained only with `NumPy`
- Input size: `32 x 32 x 3`
- Hidden dimensions: `768 -> 256`
- Activation: `ReLU`
- Training tricks used: `SGD + momentum`, `L2 regularization`, `dropout`, light train-time augmentation
- Best validation accuracy: `0.6852` at epoch `19`
- Test accuracy of the saved best checkpoint: `0.6854`

Related files:

- `figures/loss_curve.png`
- `figures/val_accuracy_curve.png`
- `figures/first_layer_weights.png`

## What Was Visualized

The weight matrix of the first fully connected layer was reshaped back into image form. Because the input image size is `32 x 32 x 3`, each first-layer neuron can be viewed as a small RGB template of the same size. The final model contains `768` such first-layer neurons, so the visualization shows a much richer set of learned low-level patterns than the earlier baseline model.

## Main Observations

### 1. The first layer learns clear color-selective patterns

The first layer contains a large number of channel-biased filters:

- Red-dominant filters: `496`, `225`, `580`, `28`, `478`
- Green-dominant filters: `317`, `708`, `445`, `255`, `140`
- Blue-dominant filters: `88`, `741`, `226`, `591`, `706`

The distribution of dominant channels across all `768` filters is:

- Red-dominant: `248`
- Green-dominant: `219`
- Blue-dominant: `301`

This indicates that the model does not rely on only one color family. Instead, it learns balanced but slightly blue-favoring low-level features. That is reasonable for EuroSAT, because:

- green-sensitive filters are useful for `Forest`, `Pasture`, `AnnualCrop`, and `HerbaceousVegetation`
- blue-sensitive filters help for `River` and `SeaLake`
- red / brown sensitive filters help distinguish man-made or soil-like patterns such as `Industrial`, `Residential`, and some crop regions

### 2. The first layer strongly captures texture and boundary information

The strongest edge-like filters include neurons:

- `571`, `162`, `637`, `108`, `136`, `2`, `549`, `121`

These neurons have the highest horizontal and vertical difference energy, which suggests they respond to:

- sharp region boundaries
- stripe-like structures
- linear transitions
- repeated local texture

This is especially useful for difficult classes such as:

- `Highway`, where elongated line structures matter
- `River`, where narrow curved bands appear
- `Residential`, where repeated block-like textures appear

Compared with the older baseline, the edge-sensitive structures in this model are more numerous and more contrasted, which matches the improved validation and test accuracy.

### 3. Some filters capture center-versus-surround spatial contrast

The strongest center-contrast filters include:

- `270`, `199`, `721`, `106`, `400`, `384`, `332`, `767`

These filters appear to encode coarse spatial layout instead of only fine edges. In practice, this kind of pattern is helpful when the central region and its surrounding background have different land-cover composition, for example:

- a water region surrounded by land
- a dense residential patch in a broader mixed area
- a locally concentrated vegetation cluster in otherwise heterogeneous terrain

### 4. The richer first-layer dictionary likely explains the accuracy gain

The new best model uses `768` first-layer neurons instead of a smaller feature bank. Together with dropout and light augmentation, this creates a more diverse set of reusable low-level detectors. The visualization suggests that the model now has:

- more color-specialized filters
- more edge-sensitive filters
- more region-contrast filters

This richer first-layer representation is consistent with the improved results:

- previous best test accuracy: `0.6674`
- new best test accuracy: `0.6854`

## Interpretation For The Report

You can write the conclusion in the report like this:

> After reshaping the first-layer weights back to image size, the learned neurons mainly behave as low-level feature detectors. The visualization shows clear color-selective filters, especially green-sensitive filters for vegetation classes and blue-sensitive filters for water-related classes. At the same time, many neurons display obvious edge, stripe, and region-contrast structures, indicating that the model is also capturing spatial layout and local texture. Compared with the earlier baseline model, the improved model learns a richer first-layer feature dictionary, which is consistent with the increase in validation and test accuracy.

## Additional Notes From The Latest Test Result

The latest test results suggest that:

- `Industrial`, `Forest`, and `SeaLake` are relatively easier classes
- `Highway` and `HerbaceousVegetation` remain harder
- `Residential` recall is relatively strong, indicating that the model is better at finding built-up regions after the latest tuning

This means the current first-layer visualization is not only visually interpretable, but also aligned with the classifier's improved behavior on the test set.
