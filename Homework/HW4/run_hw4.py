import gzip
import random
from collections import defaultdict

# Uses homework4.py if it exists, otherwise homework4_myanswers.py
try:
    import homework4
except ModuleNotFoundError:
    import homework4_myanswers as homework4

root = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y2Q1\CSE 258 - Recommender Systems\Homework\Dataset"


def MSE(predictions, y):
    diffs = [(a - b) ** 2 for (a, b) in zip(predictions, y)]
    return sum(diffs) / len(diffs)


# ---------------- Goodreads Young Adult data ----------------
dataset = []
with gzip.open(root + r"\young_adult_20000.json.gz", 'rt', encoding="utf8") as f:
    for l in f:
        dataset.append(eval(l))
        if len(dataset) >= 20000:
            break

# ---------------- Question 1 ----------------
dset = dataset[:5000]
mostCommonUnigrams, mostCommonBigrams, mostCommonBoth = homework4.counts(dset)

for which, wList in ("unigrams", mostCommonUnigrams), ("bigrams", mostCommonBigrams), ("both", mostCommonBoth):
    clf, theta, predictions, mse = homework4.fitModel(wList, which, dataset)
    print("Q1 " + which + " MSE = " + str(mse))

# ---------------- Question 2 ----------------
dset = dataset[:5000]
mostCommonUnigrams, _, _ = homework4.counts(dset)
wordSet = set(mostCommonUnigrams)
query = dataset[0]  # Query review
similarities = homework4.similarities(query, dset, wordSet)
print("Q2:", similarities[:10])

# ---------------- Question 3 ----------------
dset = dataset[:5000]
sentences = homework4.makeUserSentences(dset)

random.seed(0)
model10 = homework4.makeWVmodel(sentences)

scores = model10.wv.similar_by_word(dataset[0]['book_id'])
print("Q3:", scores)

# ---------------- Question 4 ----------------
dset = dataset[:1000]
sentences = homework4.makeUserSentences(dset)

random.seed(0)
model10 = homework4.makeWVmodel(sentences)

itemAverages = defaultdict(list)
ratingMean = []

for d in dset:
    itemAverages[d['book_id']].append(d['rating'])
    ratingMean.append(d['rating'])

for b in itemAverages:
    itemAverages[b] = sum(itemAverages[b]) / len(itemAverages[b])

ratingMean = sum(ratingMean) / len(ratingMean)

reviewsPerUser = defaultdict(list)
for d in dset:
    reviewsPerUser[d['user_id']].append(d)

dset = dset[:200]

alwaysPredictMean = [ratingMean for d in dset]
labels = [d['rating'] for d in dset]

simPredictions = \
    [homework4.predictRating(d['user_id'], d['book_id'], model10, ratingMean, itemAverages, reviewsPerUser) for d in dset]

betterPredictions = \
    [homework4.betterPredictRating(d['user_id'], d['book_id'], model10, ratingMean, itemAverages, reviewsPerUser) for d in dset]

print("Q4 MSE (always predict mean, 200 samples) = " + str(MSE(alwaysPredictMean, labels)))
print("Q4 MSE (your solution) = " + str(MSE(simPredictions, labels)))
print("Q4 MSE (better solution) = " + str(MSE(betterPredictions, labels)))
