# Load necessary libraries
library(e1071)  # SVM
library(raster)
library(terra)
library(sf)
library(dplyr)
library(ggplot2)
library(pROC)  # For ROC and AUC
library(caret)
library(Metrics)  # For RMSE and MAE
library(stars)
library(themis)
library(recipes)

# ---- 1️⃣ Load Target Data ----
target_data_path <- "D:/Local Disk/LANDSLIDES PROJECT/Data/Elgeyo Marakwet Data/Elgeyo_Landslides_Nonlandslides.csv"
target_data <- read.csv(target_data_path)

# Data Preprocessing
target_data$landslide_status <- as.factor(target_data$landslide_status)
target_data <- na.omit(target_data)

# ---- 2️⃣ Train-Test Split ----
set.seed(123)
train_index_target <- createDataPartition(target_data$landslide_status, p = 0.7, list = FALSE, times = 1)
training_data_target <- target_data[train_index_target, ]
testing_data_target <- target_data[-train_index_target, ]

# Define predictor variables
selected_vars_target <- setdiff(names(training_data_target), c("landslide_status", "point", "longitude", "latitude"))

# ---- 3️⃣ Handle Class Imbalance Using step_smote() ----
recipe <- recipe(landslide_status ~ ., data = training_data_target) %>%
  step_smote(landslide_status)
training_data_target_balanced <- prep(recipe) %>% juice()

# Ensure factor levels are correctly reset
training_data_target_balanced$landslide_status <- factor(training_data_target_balanced$landslide_status, levels = c("0", "1"))
training_data_target <- training_data_target_balanced

# ---- 4️⃣ Hyperparameter Tuning using Grid Search ----
tuned_params <- tune.svm(
  landslide_status ~ ., 
  data = training_data_target[, c(selected_vars_target, "landslide_status")], 
  kernel = "radial",
  cost = c(0.01, 0.1, 1, 10, 100, 1000),
  gamma = c(0.0001, 0.001, 0.01, 0.1, 1, 10)
)


####2

# Proper SVM tuning with controlled parameters
tuned_params <- tune.svm(
  landslide_status ~ ., 
  data = training_data_target[, c(selected_vars_target, "landslide_status")], 
  kernel = "radial",
  cost = c(0.1, 1, 10, 100),          # More reasonable C range
  gamma = c(0.001, 0.01, 0.1, 1),     # Focused gamma range
  tunecontrol = tune.control(
    sampling = "cross",                # Use cross-validation
    cross = 5                          # 5-fold CV
  )
)

# View proper results
print(tuned_params)
plot(tuned_params)

# Plot tuning results
ggplot(as.data.frame(tuned_params$performances), aes(x = cost, y = gamma, fill = error)) +
  geom_tile() +
  scale_fill_gradient(low = "blue", high = "red", name = "Error Rate") +
  scale_x_continuous(
    trans = "log10",
    breaks = c(0.01, 0.1, 1, 10, 100, 1000),
    labels = c("0.01", "0.1", "1", "10", "100", "1000")
  ) +
  scale_y_continuous(
    trans = "log10",
    breaks = c(0.0001, 0.001, 0.01, 0.1, 1, 10),
    labels = c("0.0001", "0.001", "0.01", "0.1", "1", "10")
  ) +
  labs(
    title = "Elgeyo Marakwet SVM Hyperparameter Tuning",
    x = "Cost (C)",
    y = "Gamma (γ)",
    fill = "Error Rate"
  ) +
  theme_minimal()

# Get best parameters
best_C <- tuned_params$best.parameters$cost
best_gamma <- tuned_params$best.parameters$gamma
cat("Best C:", best_C, "\n")
cat("Best Gamma:", best_gamma, "\n")

# ---- 5️⃣ Compute Class Weights ----
class_weights <- table(training_data_target$landslide_status)
class_weights <- max(class_weights) / class_weights  # Scale dynamically

# ---- 6️⃣ Train Final SVM Model with Best Hyperparameters ----
svm_model_finetuned <- svm(
  landslide_status ~ ., 
  data = training_data_target[, c(selected_vars_target, "landslide_status")], 
  kernel = "radial", 
  probability = TRUE,
  cost = best_C,
  gamma = best_gamma,
  class.weights = class_weights
)

# ---- 7️⃣ Model Prediction with Adjusted Threshold ----
probabilities <- attr(predict(svm_model_finetuned, newdata = testing_data_target, probability = TRUE), "probabilities")
optimal_threshold <- 0.5  # Adjust based on ROC analysis

predicted_target <- ifelse(probabilities[, "1"] > optimal_threshold, "1", "0")
predicted_target <- factor(predicted_target, levels = levels(testing_data_target$landslide_status))

# ---- 8️⃣ Evaluate Model Performance ----
conf_matrix_target <- confusionMatrix(predicted_target, testing_data_target$landslide_status)
print(conf_matrix_target)

precision_target <- conf_matrix_target$byClass["Precision"]
recall_target <- conf_matrix_target$byClass["Recall"]
f1_score_target <- 2 * (precision_target * recall_target) / (precision_target + recall_target)
accuracy_target <- conf_matrix_target$overall["Accuracy"] * 100

cat("Precision (Target):", round(precision_target, 4), "\n")
cat("Recall (Target):", round(recall_target, 4), "\n")
cat("F1 Score (Target):", round(f1_score_target, 4), "\n")
cat("Accuracy (Target):", round(accuracy_target, 2), "%\n")

# Calculate RMSE and MAE
actual_values <- as.numeric(as.character(testing_data_target$landslide_status))
predicted_probabilities <- probabilities[, "1"]

# RMSE
rmse_value <- sqrt(mean((actual_values - predicted_probabilities)^2))
cat("RMSE (Target):", round(rmse_value, 4), "\n")

# MAE
mae_value <- mean(abs(actual_values - predicted_probabilities))
cat("MAE (Target):", round(mae_value, 4), "\n")





# ---- 9️⃣ Generate and Save Susceptibility Map ----
# Load raster data
tiff_dir <- "D:/Local Disk/LANDSLIDES PROJECT/Data/Elgeyo Marakwet Data/EMarakwetTiff_Files"
tiff_files <- list.files(tiff_dir, pattern = "\\.tif$", full.names = TRUE)

# Load rasters into a list
raster_list <- lapply(tiff_files, rast)

# Use the first raster as a reference
reference_raster <- raster_list[[1]]

# Align all rasters to match the reference raster
raster_list <- lapply(raster_list, function(r) {
  if (!compareGeom(reference_raster, r, stopOnError = FALSE)) {
    r <- project(r, crs(reference_raster))
  }
  resample(r, reference_raster, method = "bilinear")
})

# Create a raster stack
env_stack <- rast(raster_list)

# Convert raster stack to dataframe
raster_data <- as.data.frame(env_stack, xy = TRUE, na.rm = TRUE)
colnames(raster_data) <- tolower(colnames(raster_data))

# Prepare data for prediction
predictors <- setdiff(names(training_data_target), c("landslide_status", "point", "longitude", "latitude"))
raster_input <- raster_data[, predictors, drop = FALSE]

# Predict susceptibility scores using SVM (in batches for memory efficiency)
batch_size <- 500000
num_rows <- nrow(raster_input)
predicted_probs <- numeric(num_rows)

for (start_idx in seq(1, num_rows, by = batch_size)) {
  end_idx <- min(start_idx + batch_size - 1, num_rows)
  batch <- raster_input[start_idx:end_idx, , drop = FALSE]
  batch_pred <- attr(predict(svm_model_finetuned, newdata = batch, probability = TRUE), "probabilities")[, "1"]
  predicted_probs[start_idx:end_idx] <- batch_pred
}

# Store predictions and create raster
raster_data$predicted_prob <- predicted_probs
susceptibility_raster <- rast(raster_data[, c("x", "y", "predicted_prob")], type = "xyz")

# Save the susceptibility map
writeRaster(susceptibility_raster, "D:/Local Disk/LANDSLIDES PROJECT/OutPuts/ElgeyoM_Landslide_Susceptibility_Map.tif", overwrite = TRUE)

# ---- 🔟 Visualization ----
custom_palette <- colorRampPalette(c("green", "yellow", "orange", "red"))(100)
par(mar = c(5, 5, 4, 8))

plot(susceptibility_raster, 
     main = "Elgeyo Marakwet Landslide Susceptibility Map", 
     col = custom_palette, 
     axes = TRUE,    
     frame.plot = FALSE)

legend("bottomright", 
       inset = c(-0.10, 0), 
       legend = c("Low", "Moderate", "High", "Very High"), 
       fill = c("green", "yellow", "orange", "red"), 
       title = "Susceptibility Levels", 
       bty = "n")

# Add North Arrow
raster_extent <- ext(susceptibility_raster)
arrows(x0 = raster_extent$xmax - 0.05 * diff(raster_extent[1:2]), 
       y0 = raster_extent$ymax - 0.1 * diff(raster_extent[3:4]), 
       x1 = raster_extent$xmax - 0.05 * diff(raster_extent[1:2]), 
       y1 = raster_extent$ymax - 0.03 * diff(raster_extent[3:4]), 
       length = 0.1, col = "black", lwd = 2)

par(xpd = FALSE)