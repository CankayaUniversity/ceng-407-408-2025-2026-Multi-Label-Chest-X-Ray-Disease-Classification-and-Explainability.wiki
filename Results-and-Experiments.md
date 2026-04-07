*Results and Experiments*

**Model Structure Overview**
All models in this project share the same backbone and architecture, ensuring a consistent baseline for evaluation. 
- **Backbone Architecture:** DenseNet-121
- **Attention:** Convolutional Block Attention Module (CBAM)
- **Input Resolution:** 512×512 pixels (downscaled from 1024×1024)
- **Output Layer:** 14-class multi-label classification

**DenseNet-121 Backbone**
DenseNet-121 was chosen for its proven success in medical image classification.  Its dense connectivity passes outputs from each layer to all subsequent layers, reducing vanishing gradient issues. Pretrained ImageNet weights also allow faster and more stable training and the modular design of DenseNet makes it easy to add attention modules like CBAM.

**CBAM (Convolutional Block Attention Module)**
CBAM is an attention mechanism that refines feature maps along both channel and spatial dimensions.
-	**Channel Attention:** Determines which features are important by applying average and max pooling across the spatial dimensions, passing the results through a small MLP, and multiplying the resulting attention map with the original features.
-	**Spatial Attention:** Identifies important regions within the feature map by applying pooling across channels, concatenating the results, passing them through a convolution, and multiplying the resulting map with the original features.

By adding CBAM after each dense block, the models focus on important regions of the chest X-ray. This helps the model detect rare thoracic illnesses that might be missed by standard convolutional layers.


**Model 1: Baseline BCEWithLogitsLoss:**

At the beginning of the project, a baseline model was created utilizing the BCEWithLogitsLoss function. It is considered the industry standard for multi-label medical image classification. The main objective of this model was to understand the distribution of the dataset and set a benchmark for future improvements.

The baseline model was trained using the following core hyperparameters and configurations:

- **Backbone Architecture:** DenseNet-121 integrated with CBAM (Convolutional Block Attention Module)
- **Input Resolution:** 512×512 (Standardized and Raw Images)
- **Optimization:** Adam Optimizer, Learning Rate (LR) = 1e-4, Batch Size = 8
- **Decision Mechanism:** Sigmoid activation followed by a fixed threshold of 0.5 for all classes

The dataset was splitted into 80% Training, 10% Validation, and 10% Testing. The training pipeline was structured so that the validation set was evaluated at the end of every training epoch. This allowed for continious monitoring of the model's learning curve. Also it gave an opportunity for early detection of overfitting.


**Training and Validation Phase:**

During training, the model learned very fast. It focused on the "healthy" pixels and the most common disease labels. According to the training logs, the results for Training and Validation finally became stable at these levels:

| Metric     | Value   |
|------------|--------|
| Macro F1   | 0.2612 |

**Note:** Throughout the training process, it became clear that the BCEWithLogitsLoss unintentionally encouraged the model to predict "Negative" (the absence of disease). This was used as the primary mathematical strategy to minimize the overall loss


**Testing Phase and Performance Evaluation:**

The trained model was then evaluated on the unseen 10% Test set to assess its generalization capabilities. The resulting metrics clearly showed the missleading part of the accuracy concept in imbalanced medical datasets.


