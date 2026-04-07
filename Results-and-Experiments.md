# Results and Experiments

## Model Structure Overview
All models in this project share the same backbone and architecture, ensuring a consistent baseline for evaluation. 
- **Backbone Architecture:** DenseNet-121
- **Attention:** Convolutional Block Attention Module (CBAM)
- **Input Resolution:** 512×512 pixels (downscaled from 1024×1024)
- **Output Layer:** 14-class multi-label classification

### DenseNet-121 Backbone
DenseNet-121 was chosen for its proven success in medical image classification.  Its dense connectivity passes outputs from each layer to all subsequent layers, reducing vanishing gradient issues. Pretrained ImageNet weights also allow faster and more stable training and the modular design of DenseNet makes it easy to add attention modules like CBAM.

### CBAM (Convolutional Block Attention Module)
CBAM is an attention mechanism that refines feature maps along both channel and spatial dimensions.
-	**Channel Attention:** Determines which features are important by applying average and max pooling across the spatial dimensions, passing the results through a small MLP, and multiplying the resulting attention map with the original features.
-	**Spatial Attention:** Identifies important regions within the feature map by applying pooling across channels, concatenating the results, passing them through a convolution, and multiplying the resulting map with the original features.

By adding CBAM after each dense block, the models focus on important regions of the chest X-ray. This helps the model detect rare thoracic illnesses that might be missed by standard convolutional layers.


## Model 1: Baseline BCEWithLogitsLoss:

At the beginning of the project, a baseline model was created utilizing the BCEWithLogitsLoss function. It is considered the industry standard for multi-label medical image classification. The main objective of this model was to understand the distribution of the dataset and set a benchmark for future improvements.

The baseline model was trained using the following core hyperparameters and configurations:

- **Backbone Architecture:** DenseNet-121 integrated with CBAM (Convolutional Block Attention Module)
- **Input Resolution:** 512×512 (Standardized and Raw Images)
- **Optimization:** Adam Optimizer, Learning Rate (LR) = 1e-4, Batch Size = 8
- **Decision Mechanism:** Sigmoid activation followed by a fixed threshold of 0.5 for all classes

The dataset was splitted into 80% Training, 10% Validation, and 10% Testing. The training pipeline was structured so that the validation set was evaluated at the end of every training epoch. This allowed for continious monitoring of the model's learning curve. Also it gave an opportunity for early detection of overfitting.


### Training and Validation Phase:

During training, the model learned very fast. It focused on the "healthy" pixels and the most common disease labels. According to the training logs, the results for Training and Validation finally became stable at these levels:

| Metric     | Value   |
|------------|--------|
| Macro F1   | 0.2612 |

**Note:** Throughout the training process, it became clear that the BCEWithLogitsLoss unintentionally encouraged the model to predict "Negative" (the absence of disease). This was used as the primary mathematical strategy to minimize the overall loss


### Testing Phase and Performance Evaluation:

The trained model was then evaluated on the unseen 10% Test set to assess its generalization capabilities. The resulting metrics clearly showed the missleading part of the accuracy concept in imbalanced medical datasets.

| Disease               | AUC Score | F1 Score | Accuracy |
|-----------------------|-----------|----------|----------|
| Cardiomegaly          | 0.8259    | 0.3970   | 0.9039   |
| Consolidation         | 0.8955    | 0.3441   | 0.9637   |
| Edema                 | 0.8052    | 0.0930   | 0.9768   |
| Effusion              | 0.8153    | 0.1053   | 0.9949   |
| Emphysema             | 0.8811    | 0.5050   | 0.9051   |
| Fibrosis              | 0.8732    | 0.3838   | 0.9752   |
| Hernia                | 0.7650    | 0.1443   | 0.9753   |
| Infiltration          | 0.8997    | 0.4898   | 0.9963   |
| Mass                  | 0.6591    | 0.1556   | 0.8565   |
| Nodule                | 0.8570    | 0.4152   | 0.9427   |
| Pleural_Thickening    | 0.7935    | 0.3360   | 0.9378   |
| Pneumonia             | 0.7819    | 0.1567   | 0.9600   |
| Pneumothorax          | 0.6925    | 0.0312   | 0.9908   |
| **AVERAGE (MACRO)**   | **0.8111**| **0.2736**| **0.9522**|





### In-Depth Analysis and Findings:
A deeper analysis of the results reveals three basic limitations of the baseline approach:

1. **The Accuracy Paradox:** The model has a very high accuracy (95.22%), but the Macro F1 score is very low (0.2736). This happens because of class imbalance. The model stays accurate just by saying "Healthy" for almost every case. For example, in Pneumothorax, the accuracy is 99.08%, but the model’s real ability to find the disease (F1 Score) is almost zero (0.0312).

2. **The Fixed Threshold Problem:** The model uses a fixed 0.5 limit to decide if a disease exists. However, for rare diseases, the model only gives a probability between 0.10 and 0.30. Because 0.5 is too high, the model ignores these signals and misses many sick patients.

3. **Loss Function (BCE) Problem:** The standard BCE loss treats healthy samples and rare disease samples the same way. Since there are millions of "healthy" pixels, the model focuses on them and ignores the small, important details of rare diseases.

Conclusion for Model 1: The results prove that a fixed threshold and classical BCE loss are not suitable for medical diagnosis on imbalanced data. To overcome this bottleneck and improve diagnostic reliability, a strategic shift toward an Asymmetric Loss (ASL) architecture is required to force the network to focus on hard-to-detect, rare pathologies.


## Model 2: Asymmetric Loss (ASL) Implementation:
Following the evidence that the baseline BCEWithLogitsLoss was limited by the "Accuracy Paradox" and class imbalance, the architecture was upgraded to use Asymmetric Loss (ASL). The main goal of this model was to stop the large number of easy-negative (healthy) samples from dominating the training. This forces the network to focus on rare and hard-to-detect diseases instead.
The model retained the core DenseNet-121 + CBAM backbone and 512x512 input resolution, but the loss function was replaced with a custom ASL module configured with the following configurations:

- **Focusing Parameters:** γ_neg = 4 and γ_pos = 0. This setup heavily penalizes the network for missing real diseases while reducing the influence of easy negative samples.  
- **Asymmetric Clipping:** clip = 0.05. This feature removes the "background noise" from obvious healthy tissues. If the model is already very confident that a sample is healthy (p < 0.05), the negative loss is automatically set to zero.  
- **Decision Mechanism:** The threshold remained at 0.5 to compare with Model 1.  

Just like the baseline model, this version was trained with continuous monitoring of Training/Validation metrics to find the best possible checkpoint.


### Training and Validation Phase:
The training logs showed a much healthier learning curve compared to the baseline model. Instead of reaching a limit by simply predicting zeros(negative), the model steadily improved its ability to extract features. By Epoch 15, the model reached its highest validation score. After this point, the validation loss began to stabilize. It shows that the model had reached its maximum learning potential for this configuration.

| Metric     | Value   |
|------------|--------|
| Macro F1   | 0.3321 |


### Testing Phase and Performance Evaluation:
The optimal weights were applied to the unseen 10% Test set. The resulting metrics showed a dramatic shift in how the model makes predictions. This change effectively destroyed the accuracy illusion that was seen in Model 1.

| Disease               | AUC Score | F1 Score | Accuracy |
|-----------------------|-----------|----------|----------|
| Atelectasis           | 0.8360    | 0.4223   | 0.8598   |
| Cardiomegaly          | 0.9108    | 0.3646   | 0.9648   |
| Consolidation         | 0.7469    | 0.1973   | 0.9649   |
| Edema                 | 0.7446    | 0.1154   | 0.9932   |
| Effusion              | 0.9009    | 0.5448   | 0.8768   |
| Emphysema             | 0.9051    | 0.5272   | 0.9755   |
| Fibrosis              | 0.7782    | 0.2159   | 0.9633   |
| Hernia                | 0.8492    | 0.5128   | 0.9972   |
| Infiltration          | 0.6975    | 0.3283   | 0.5690   |
| Mass                  | 0.8797    | 0.4374   | 0.9266   |
| Nodule                | 0.7807    | 0.3790   | 0.9070   |
| Pleural_Thickening    | 0.8013    | 0.2649   | 0.9340   |
| Pneumonia             | 0.7176    | 0.0444   | 0.9872   |
| Pneumothorax          | 0.9043    | 0.4875   | 0.9269   |
| **AVERAGE (MACRO)**   | **0.8181**| **0.3458**| **0.9176**|


### In-Depth Analysis and Comparative Findings:
Comparing Model 2 against the BCE Baseline shows that changing the architecture is a crucial step for the model to evaluate the X-Ray images.

1.	**Breaking the Accuracy Paradox:** The most important change is the decrease in Average Accuracy from 95.22% (Model 1) to 91.76% (Model 2). In this project, this drop is actually a major success. It proves that the ASL implementation stopped the model from simply predicting negative to fake a high accuracy. The model is now making real disease predictions, which is shown by the significant jump in the Macro F1 score from 0.2736 to 0.3458.

2.	**Massive Gains in Rare Pathologies:** The power of ASL’s hard-negative mining is most visible in the rarest and most difficult diseases:
-  **Hernia:** F1 score rose from a very low 0.1443 (Baseline) to an impressive 0.5128.
-  **Pneumothorax:** Experienced a massive leap from 0.0312 to 0.4875.
-  **Effusion:** Improved drastically from 0.1053 to 0.5448. These leaps confirm that ignoring the gradients of easy negatives successfully allowed the network's attention layers (CBAM) to extract the faint visual signatures of severe, rare diseases.



3.	**The Remaining Bottleneck:** Despite the progress, some classes like Pneumonia still have low scores (F1: 0.0444). Although ASL increased the probability scores for sick patients, the code still uses a rigid 0.5 boundary to make decisions:

`
preds = (torch.sigmoid(outputs) > 0.5).float() 
`

Because diseases like Pneumonia are very hard to see on a 2D X-ray, their probability scores often stay below 0.5. As a result, the fixed threshold labels them as negative and that causes a wrong evaluation.








Conclusion for Model 2 (B2 Level)
The switch to Asymmetric Loss (ASL) successfully solved the gradient imbalance problem. This improved the Macro F1 score to 0.3458 and proved to be effective for rare diseases. However, the analysis shows that using a fixed 0.5 threshold prevents the model from reaching its full diagnostic potential. This result clearly points to the next step in the model's development: implementing an adaptive, class-specific threshold strategy to optimize the results for each disease.









## Model 3: ASL with Image Preprocessing (CLAHE + Gamma Correction):
In an effort to better detect subtle pathological features—such as faint lung patterns or small nodules—an image preprocessing pipeline was introduced for Model 3. The hypothesis was that by enhancing the contrast and standardizing the lighting of the X-rays, the hard-to-detect cases would become easier to identify.

This model utilized the same model (DenseNet-121 + CBAM) and optimization strategy (Asymmetric Loss with γ_neg = 4, clip = 0.05) as Model 2. However, the input dataset was completely preprocessed using Scenario 1: CLAHE (Contrast Limited Adaptive Histogram Equalization) combined with Gamma Correction.
Just like the previous models, we checked the results at the end of each training step (epoch) to see how well the model was learning.

##Training and Validation Phase:
During training, the validation loss curve for this model was not as good as the first model (the one with raw images). It was a bit unstable. The model reached its best performance at Epoch 15. After this point, the model started to overfit, which means it focused too much on the special details of the cleaned images and stopped learning useful information for new cases.


