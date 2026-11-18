import math
import random
import string
from collections import defaultdict

import numpy
from dateutil import parser
from gensim.models import Word2Vec
from sklearn import linear_model

punctuation = set(string.punctuation)


def MSE(predictions, y):
    diffs = [(a - b) ** 2 for (a, b) in zip(predictions, y)]
    return sum(diffs) / len(diffs)


def tokenize(text):
    # Lower-case, strip punctuation (no stemming, no stop-word removal)
    text = ''.join([c for c in text.lower() if c not in punctuation])
    return text.split()


def bigramsOf(words):
    return [words[k] + ' ' + words[k + 1] for k in range(len(words) - 1)]


### Question 1
def counts(dataset, N=1000):
    unigramCount = defaultdict(int)
    bigramCount = defaultdict(int)
    for d in dataset:
        words = tokenize(d['review_text'])
        for w in words:
            unigramCount[w] += 1
        for b in bigramsOf(words):
            bigramCount[b] += 1

    # Unigrams and bigrams can't collide (bigrams contain a space), so we can merge the two counts
    bothCount = dict(unigramCount)
    bothCount.update(bigramCount)

    def top(cnt):
        # Sort by count (descending), ties broken alphabetically so the result is deterministic
        ranked = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))
        return [w for w, _ in ranked[:N]]

    mostCommonUnigrams = top(unigramCount)
    mostCommonBigrams = top(bigramCount)
    mostCommonBoth = top(bothCount)
    return mostCommonUnigrams, mostCommonBigrams, mostCommonBoth


def feature(datum, wordId, wordSet, which):
    # "which" is one of "unigrams", "bigrams", or "both"
    feat = [0] * len(wordSet)
    words = tokenize(datum['review_text'])

    if which in ("unigrams", "both"):
        for w in words:
            if w in wordSet:
                feat[wordId[w]] += 1
    if which in ("bigrams", "both"):
        for b in bigramsOf(words):
            if b in wordSet:
                feat[wordId[b]] += 1

    # Do not include an offset term, it'll be done by the library
    return feat


def fitModel(wList, which, dataset):
    wordId = dict(zip(wList, range(len(wList))))
    wordSet = set(wList)

    X = numpy.array([feature(d, wordId, wordSet, which) for d in dataset], dtype=float)
    y = numpy.array([d['rating'] for d in dataset], dtype=float)

    # No train/test split (per the instructors): fit on all reviews passed in, and compute the
    # predictions and MSE on those same reviews
    clf = linear_model.Ridge(alpha=1.0, fit_intercept=True)
    clf.fit(X, y)

    theta = clf.coef_
    predictions = clf.predict(X)
    mse = MSE(predictions, y)

    return clf, theta, predictions, mse


### Question 2
def DF(dataset, wordSet):
    df = defaultdict(int)
    # Number of reviews containing each word (binary: a word counts once per review)
    for d in dataset:
        for w in set(tokenize(d['review_text'])):
            if w in wordSet:
                df[w] += 1
    return df


def TF(query, wordSet):
    tf = defaultdict(int)
    # Binary term frequency: 1 if the word is present in the review
    for w in set(tokenize(query['review_text'])):
        if w in wordSet:
            tf[w] = 1
    return tf


def TFIDF(query, df, dataset, wordSet):
    tf = TF(query, wordSet)
    tfidfQuery = [tf[w] * math.log2(len(dataset) / df[w]) for w in wordSet]
    return tfidfQuery


def Cosine(x1, x2):
    numer = 0
    norm1 = 0
    norm2 = 0
    for a1, a2 in zip(x1, x2):
        numer += a1 * a2
        norm1 += a1 ** 2
        norm2 += a2 ** 2
    if norm1 * norm2:
        return numer / math.sqrt(norm1 * norm2)
    return 0


def similarities(query, dataset, wordSet):
    similarities = []
    df = DF(dataset, wordSet)  # training set only
    tfidfQuery = TFIDF(query, df, dataset, wordSet)

    for d in dataset:
        # Skip the query review itself, if present
        if d is query or (d.get('review_id') is not None and d.get('review_id') == query.get('review_id')):
            continue
        tfidfD = TFIDF(d, df, dataset, wordSet)
        similarities.append((Cosine(tfidfQuery, tfidfD), d))

    # (cosine similarity, review) pairs, in the original dataset order
    return similarities


### Question 3
def makeUserSentences(dataset):
    # For every user, a "sentence" (list of book IDs) of their history ordered by time
    history = defaultdict(list)
    for d in dataset:
        history[d['user_id']].append((parser.parse(d['date_added']), d['book_id']))

    sentences = []
    for u in history:
        history[u].sort(key=lambda x: x[0])  # stable sort, so ties keep dataset order
        sentences.append([b for _, b in history[u]])
    return sentences


def makeWVmodel(sentences):
    random.seed(0)
    model10 = Word2Vec(sentences,
                       min_count=1,  # Words/items with fewer instances are discarded
                       vector_size=10,  # Model dimensionality
                       window=3,  # Window size
                       sg=1)  # Skip-gram model
    return model10


### Question 4
def cosineSim(a, b):
    na = numpy.linalg.norm(a)
    nb = numpy.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(numpy.dot(a, b) / (na * nb))


def predictRating(user, item, model10, ratingMean, itemAverages, reviewsPerUser):
    # reviewsPerUser maps a user ID to a list of their reviews
    # itemAverages contains the average rating for each item
    # ratingMean is the global average (all above provided by the runner)

    # Item we know nothing about -> global mean
    if item not in itemAverages:
        return ratingMean

    num, den = 0.0, 0.0
    for r in reviewsPerUser.get(user, []):
        j = r['book_id']
        if j == item or j not in itemAverages or j not in model10.wv:
            continue
        sim = cosineSim(model10.wv[item], model10.wv[j])
        num += (r['rating'] - itemAverages[j]) * sim
        den += sim

    if den == 0:
        return itemAverages[item]
    return itemAverages[item] + num / den


def betterPredictRating(user, item, model10, ratingMean, itemAverages, reviewsPerUser):
    # The original denominator sums *signed* cosine similarities, so positive and negative terms
    # cancel and den can be ~0, blowing up the correction. Fixes:
    #   1. ignore dissimilar items (negative cosine similarity) instead of letting them cancel,
    #   2. add a smoothing constant to the denominator (shrinks the correction when there is
    #      little similarity evidence),
    #   3. clip the final prediction to the valid rating range.
    if item not in itemAverages:
        return ratingMean

    lam = 1.0
    num, den = 0.0, 0.0
    for r in reviewsPerUser.get(user, []):
        j = r['book_id']
        if j == item or j not in itemAverages or j not in model10.wv:
            continue
        sim = max(0.0, cosineSim(model10.wv[item], model10.wv[j]))
        num += (r['rating'] - itemAverages[j]) * sim
        den += sim

    pred = itemAverages[item] + num / (den + lam)
    return float(min(5.0, max(1.0, pred)))
