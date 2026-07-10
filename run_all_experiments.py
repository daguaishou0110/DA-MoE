"""统一运行当前目录下所有实验脚本的总控脚本。

会按顺序依次运行：
- exp01_logistic_regression.py
- exp02_linear_svm.py
- exp03_rbf_svm.py
- exp04_knn.py
- exp05_random_forest.py
- exp06_gradient_boosting.py
- exp07_adaboost.py
- exp08_gaussian_nb.py
- exp09_mlp_pytorch_basic.py
- exp10_mlp_pytorch_deep.py
- exp11_multibranch_fusion_mlp.py
- exp12_residual_mlp.py
- exp13_transformer_fusion.py
- exp14_autoencoder_classifier.py
- exp15_multitask_mlp.py
- exp16_moe_descriptor_attention.py
- exp17_ablation_moe_attention.py
- exp18_param_analysis_moe.py

注意：这些实验整体运行时间可能较长，建议在有 GPU 且空闲时运行。
"""

import subprocess
import sys


EXPERIMENT_SCRIPTS = [
    "exp01_logistic_regression.py",
    "exp02_linear_svm.py",
    "exp03_rbf_svm.py",
    "exp04_knn.py",
    "exp05_random_forest.py",
    "exp06_gradient_boosting.py",
    "exp07_adaboost.py",
    "exp08_gaussian_nb.py",
    "exp09_mlp_pytorch_basic.py",
    "exp10_mlp_pytorch_deep.py",
    "exp11_multibranch_fusion_mlp.py",
    "exp12_residual_mlp.py",
    "exp13_transformer_fusion.py",
    "exp14_autoencoder_classifier.py",
    "exp15_multitask_mlp.py",
    "exp16_moe_descriptor_attention.py",
    "exp17_ablation_moe_attention.py",
    "exp18_param_analysis_moe.py",
]


def run_script(script: str) -> int:
    print("=" * 80)
    print(f"Running {script} ...")
    print("=" * 80)
    # 使用当前 Python 解释器
    cmd = [sys.executable, script]
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"[OK] {script} finished successfully.\n")
    else:
        print(f"[FAIL] {script} exited with code {result.returncode}.\n")
    return result.returncode


def main():
    failed = []
    for script in EXPERIMENT_SCRIPTS:
        ret = run_script(script)
        if ret != 0:
            failed.append((script, ret))

    print("\nAll experiments finished.")
    if failed:
        print("The following experiments failed:")
        for script, code in failed:
            print(f"- {script}: exit code {code}")
    else:
        print("All experiments succeeded.")


if __name__ == "__main__":
    main()
