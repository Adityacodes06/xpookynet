import sys
import numpy as np
import tensorflow as tf

# project imports
sys.path.insert(0, "/Users/vartikasrivastava/Documents/xpookynet")
from src.data.tensor_conversion import density_matrix_to_tensor
from src.quantum.noise import apply_noise
from src.evaluation.metrics import (
    compute_classification_metrics, 
    compute_regression_metrics, 
    compute_confusion_matrix
)

def evaluate_classifier(model, X_test: np.ndarray, y_test: np.ndarray, class_names: list = None) -> dict:
    """
    Evaluates a trained classifier on the test set.
    
    Args:
        model: Trained Keras classification model.
        X_test: Test features (tensors), shape (N, d, d, 2).
        y_test: Test labels (one-hot or integers), shape (N, num_classes) or (N,).
        class_names: Optional list of class names.
        
    Returns:
        dict: Evaluation metrics and predictions.
    """
    # Predict probabilities
    preds_prob = model.predict(X_test, batch_size=256, verbose=0)
    preds_label = np.argmax(preds_prob, axis=1)
    
    # Compute metrics
    metrics = compute_classification_metrics(y_test, preds_label)
    cm = compute_confusion_matrix(y_test, preds_label)
    
    metrics['confusion_matrix'] = cm.tolist()
    metrics['predictions_prob'] = preds_prob.tolist()
    metrics['predictions_label'] = preds_label.tolist()
    
    return metrics

def evaluate_regressor(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluates a trained regressor on the test set.
    
    Args:
        model: Trained Keras regression model.
        X_test: Test features (tensors), shape (N, d, d, 2).
        y_test: Test targets (EoF values), shape (N,) or (N, 1).
        
    Returns:
        dict: Regression metrics and predictions.
    """
    # Predict
    preds = model.predict(X_test, batch_size=256, verbose=0)
    preds = np.squeeze(preds)
    y_test = np.squeeze(y_test)
    
    # Compute metrics
    metrics = compute_regression_metrics(y_test, preds)
    metrics['predictions'] = preds.tolist()
    
    return metrics

def evaluate_noise_robustness(
    model, 
    rhos: np.ndarray, 
    labels: np.ndarray, 
    noise_type: str, 
    params: list
) -> dict:
    """
    Evaluates how the model's accuracy degrades under different levels of physical noise.
    
    Args:
        model: Trained Keras classification model.
        rhos: np.ndarray complex density matrices, shape (N, d, d).
        labels: np.ndarray integer labels, shape (N,).
        noise_type: String, 'depolarizing', 'amplitude_damping', or 'phase_damping'.
        params: List of noise parameters (e.g. gamma or p).
        
    Returns:
        dict: mapping parameter -> classification metrics.
    """
    results = {}
    
    # Convert labels to categorical if the model outputs multiclass
    num_classes = model.output_shape[-1]
    
    for param in params:
        # Apply noise to complex density matrices
        noisy_rhos = np.array([apply_noise(rho, noise_type, param) for rho in rhos])
        
        # Convert noisy density matrices to CNN tensor format
        noisy_tensors = np.array([density_matrix_to_tensor(rho) for rho in noisy_rhos])
        
        # Predict
        preds_prob = model.predict(noisy_tensors, batch_size=256, verbose=0)
        preds_label = np.argmax(preds_prob, axis=1)
        
        # Compute metrics
        metrics = compute_classification_metrics(labels, preds_label)
        results[param] = metrics
        
        print(f"Noise type: {noise_type}, Param: {param:.3f} -> Accuracy: {metrics['accuracy']:.4f}, MCC: {metrics['mcc']:.4f}")
        
    return results
