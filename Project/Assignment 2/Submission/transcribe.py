import glob, os
from faster_whisper import WhisperModel

root = os.getcwd()
model = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
prompt = ("Technical presentation for a recommender systems course. Terms: Formula 1, F1DB, grid, "
          "qualifying, DNF, pit lane, constructor, MAE, Spearman, AUC, bootstrap, CatBoost, LightGBM, "
          "XGBoost, LSTM, LambdaRank, latent factors, factorization machine, kNN, SVD.")

for mp4 in sorted(glob.glob(os.path.join(root, "*.mp4"))):
    out = os.path.splitext(mp4)[0] + "_transcript.txt"
    if os.path.exists(out):
        print("Skipping", os.path.basename(mp4), flush=True)
        continue
    print("Transcribing", os.path.basename(mp4), flush=True)
    segments, info = model.transcribe(mp4, language="en", beam_size=5, vad_filter=True,
                                      condition_on_previous_text=False, initial_prompt=prompt)
    with open(out + ".part", "w", encoding="utf-8") as f:
        for s in segments:
            m, sec = divmod(int(s.start), 60)
            f.write(f"[{m:02d}:{sec:02d}] {s.text.strip()}\n")
            f.flush()
    os.replace(out + ".part", out)
    print("Wrote", out, flush=True)
