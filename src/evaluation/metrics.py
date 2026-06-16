import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    matthews_corrcoef, 
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes standard classification evaluation metrics.
    Handles both binary and multiclass settings.
    
    Args:
        y_true: np.ndarray of ground truth labels (integers or one-hot).
        y_pred: np.ndarray of predictions (predicted class labels or predicted probabilities).
        
    Returns:
        dict: containing accuracy, MCC, FNR, precision, recall, f1.
    """
    # Convert one-hot to integer labels if necessary
    if y_true.ndim > 1 and y_true.shape[-1] > 1:
        y_true = np.argmax(y_true, axis=1)
    if y_pred.ndim > 1 and y_pred.shape[-1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
        
    # Standard metrics
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # Precision, recall, f1
    # For binary, average='binary'. For multiclass, average='macro'
    is_binary = len(np.unique(y_true)) <= 2 and len(np.unique(y_pred)) <= 2
    avg_mode = 'binary' if is_binary else 'macro'
    
    prec = precision_score(y_true, y_pred, average=avg_mode, zero_division=0)
    rec = recall_score(y_true, y_pred, average=avg_mode, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=avg_mode, zero_division=0)
    
    # False Negative Rate (FNR)
    # FNR = FN / (TP + FN) = 1 - Recall (for binary classification, assuming class 1 is entangled)
    if is_binary:
        # Binary confusion matrix: TN, FP, FN, TP
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        TN, FP, FN, TP = cm.ravel()
        fnr = FN / (FN + TP) if (FN + TP) > 0 else 0.0
    else:
        # For multiclass, define average FNR as mean of class-wise FNRs
        cm = confusion_matrix(y_true, y_pred)
        fnr_list = []
        for i in range(cm.shape[0]):
            fn = np.sum(cm[i, :]) - cm[i, i]
            tp_fn = np.sum(cm[i, :])
            fnr_list.append(fn / tp_fn if tp_fn > 0 else 0.0)
        fnr = float(np.mean(fnr_list))
        
    return {
        'accuracy': float(acc),
        'mcc': float(mcc),
        'fnr': float(fnr),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1)
    }

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes standard regression metrics for EoF prediction.
    
    Args:
        y_true: np.ndarray of ground truth continuous values.
        y_pred: np.ndarray of predicted values.
        
    Returns:
        dict: containing MAE, MSE, R^2, max_error.
    """
    y_true = np.squeeze(y_true)
    y_pred = np.squeeze(y_pred)
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    max_err = np.max(np.abs(y_true - y_pred))
    
    return {
        'mae': float(mae),
        'mse': float(mse),
        'r2': float(r2),
        'max_error': float(max_err)
    }

def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Computes the confusion matrix.
    
    Args:
        y_true: np.ndarray integer labels.
        y_pred: np.ndarray integer labels or predicted probabilities.
        
    Returns:
        np.ndarray: confusion matrix.
    """
    if y_true.ndim > 1 and y_true.shape[-1] > 1:
        y_true = np.argmax(y_true, axis=1)
    if y_pred.ndim > 1 and y_pred.shape[-1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
        
    return confusion_matrix(y_true, y_pred)
