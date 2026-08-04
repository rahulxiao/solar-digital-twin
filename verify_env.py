# pyrefly: ignore [missing-import]
import torch, numpy, pandas, sklearn, xgboost, lightgbm, shap, matplotlib, scipy, joblib

print("=== Package Verification ===")
print(f"  PyTorch  : {torch.__version__}")
cuda_ok = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "N/A"
print(f"  CUDA     : {cuda_ok} | GPU: {gpu_name}")
print(f"  NumPy    : {numpy.__version__}")
print(f"  Pandas   : {pandas.__version__}")
print(f"  sklearn  : {sklearn.__version__}")
print(f"  XGBoost  : {xgboost.__version__}")
print(f"  LightGBM : {lightgbm.__version__}")
print(f"  SHAP     : {shap.__version__}")
print(f"  Matplotlib: {matplotlib.__version__}")
print("All packages OK!")
