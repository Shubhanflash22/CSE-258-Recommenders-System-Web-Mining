import sys
# Uses homework3.py if it exists, otherwise homework3_myanswers.py
try:
    import homework3
except ModuleNotFoundError:
    import homework3_myanswers as homework3

root = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y2Q1\CSE 258 - Recommender Systems\Homework\Dataset"
dataDir = root + r"\assignment1_2026"      # folder with tasks_1_2_train.csv, task_1_test.csv, ... (edit if yours differs)
outDir = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y2Q1\CSE 258 - Recommender Systems\Homework\HW3"                       # task_X_predictions.csv files are written here

# thresholds from the HW pdf: improve on them by 2%
thr = homework3.THRESHOLDS
lower_is_better = {"task1", "task3", "task6"}      # MSE, MSE, MAE
tasks = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 5, 6]

rows = []
for t in tasks:
    score = homework3.run_task(t, dataDir, outDir, validate=True)
    k = "task%d" % t
    if k in lower_is_better:
        need = thr[k] * 0.98; ok = score <= need
    else:
        need = thr[k] * 1.02; ok = score >= need
    rows.append((k, score, thr[k], need, ok))

print()
print("%-6s %14s %14s %14s  %s" % ("task", "my validation", "baseline", "needed (2%)", "pass"))
for k, s, b, n, ok in rows:
    print("%-6s %14.4f %14.4f %14.4f  %s" % (k, s, b, n, "YES" if ok else "no"))
print("Upload task_X_predictions.csv from", outDir)
