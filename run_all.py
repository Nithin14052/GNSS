"""Run the whole GNSS pipeline in order:  python run_all.py
Skip finished stages with e.g.:           python run_all.py --from 4
"""
import subprocess, sys, time, os

STAGES = [
    (1,  ["step1_clean.py"],                      "Clean data onto 15-min grid"),
    (2,  ["step2_features.py"],                   "Feature engineering"),
    (3,  ["step3_baselines.py"],                  "Baselines + frozen exam"),
    (4,  ["train_pair.py"],                       "Train LSTM + GRU (all targets)"),
    (5,  ["eval_all.py"],                         "Exam LSTM + GRU"),
    (6,  ["train_transformer.py", "eval_transformer.py"], "Transformer"),
    (7,  ["train_gp.py", "eval_gp.py"],           "Gaussian Process"),
    (8,  ["train_gan.py", "eval_gan.py"],         "GAN"),
    (9,  ["step9_ensemble.py", "step9_calibrate.py"], "Ensemble, normality, calibration"),
    (10, ["step10_av.py"],                        "Autonomous-vehicle payoff"),
    (11, ["make_figures.py"],                     "All figures + final scoreboard"),
]

start = int(sys.argv[sys.argv.index("--from")+1]) if "--from" in sys.argv else 1
os.chdir(os.path.dirname(os.path.abspath(__file__)))
if start == 1 and not os.path.exists("GNSS_Dataset_Cleaned.csv"):
    sys.exit("Put GNSS_Dataset_Cleaned.csv in this folder first.")

t0 = time.time()
for n, scripts, desc in STAGES:
    if n < start: continue
    print(f"\n===== Stage {n}: {desc} =====", flush=True)
    for s in scripts:
        r = subprocess.run([sys.executable, s])
        if r.returncode != 0:
            sys.exit(f"\n[FAILED] {s}. Fix it, then resume with:  python run_all.py --from {n}")
print(f"\nAll done in {(time.time()-t0)/60:.1f} min. Results in this folder and in figures/.")
