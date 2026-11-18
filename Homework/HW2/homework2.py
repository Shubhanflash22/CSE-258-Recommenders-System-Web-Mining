from collections import defaultdict
from sklearn import linear_model
import numpy
import math


def feat(d, catID, maxLength, includeCat=True, includeReview=True, includeLength=True):
    feat = []
    if includeCat:
        oneHot = [0] * len(catID)
        if d['beer/style'] in catID:
            oneHot[catID[d['beer/style']]] = 1
        feat += oneHot
    if includeReview:
        feat += [d['review/aroma'], d['review/overall'], d['review/appearance'],
                 d['review/palate'], d['review/taste']]
    if includeLength:
        feat += [len(d['review/text']) / maxLength]
    return feat + [1]


def computeBER(y, pred):
    y = numpy.array(y).astype(bool)
    pred = numpy.array(pred).astype(bool)
    TP = numpy.sum(pred & y)
    TN = numpy.sum(~pred & ~y)
    FP = numpy.sum(pred & ~y)
    FN = numpy.sum(~pred & y)
    return float(0.5 * (FN / (TP + FN) + FP / (TN + FP)))


def pipeline(reg, catID, dataTrain, dataValid, dataTest, includeCat=True, includeReview=True, includeLength=True):
    mod = linear_model.LogisticRegression(C=reg, class_weight='balanced', max_iter=1000)

    maxLength = max([len(d['review/text']) for d in dataTrain])

    Xtrain = [feat(d, catID, maxLength, includeCat, includeReview, includeLength) for d in dataTrain]
    Xvalid = [feat(d, catID, maxLength, includeCat, includeReview, includeLength) for d in dataValid]
    Xtest = [feat(d, catID, maxLength, includeCat, includeReview, includeLength) for d in dataTest]

    yTrain = [d['beer/ABV'] > 7 for d in dataTrain]
    yValid = [d['beer/ABV'] > 7 for d in dataValid]
    yTest = [d['beer/ABV'] > 7 for d in dataTest]

    mod.fit(Xtrain, yTrain)
    vBER = computeBER(yValid, mod.predict(Xvalid))
    tBER = computeBER(yTest, mod.predict(Xtest))

    return mod, vBER, tBER


### Question 1
def Q1(catID, dataTrain, dataValid, dataTest):
    mod, validBER, testBER = pipeline(10, catID, dataTrain, dataValid, dataTest, True, False, False)
    return mod, validBER, testBER


### Question 2
def Q2(catID, dataTrain, dataValid, dataTest):
    mod, validBER, testBER = pipeline(10, catID, dataTrain, dataValid, dataTest, True, True, True)
    return mod, validBER, testBER


### Question 3
def Q3(catID, dataTrain, dataValid, dataTest):
    best = None
    for c in [0.001, 0.01, 0.1, 1, 10]:
        mod, vBER, tBER = pipeline(c, catID, dataTrain, dataValid, dataTest, True, True, True)
        if best is None or vBER < best[1]:
            best = (mod, vBER, tBER)
    mod, validBER, testBER = best
    return mod, validBER, testBER


### Question 4
def Q4(C, catID, dataTrain, dataValid, dataTest):
    mod, validBER, testBER_noCat = pipeline(C, catID, dataTrain, dataValid, dataTest, False, True, True)
    mod, validBER, testBER_noReview = pipeline(C, catID, dataTrain, dataValid, dataTest, True, False, True)
    mod, validBER, testBER_noLength = pipeline(C, catID, dataTrain, dataValid, dataTest, True, True, False)
    return testBER_noCat, testBER_noReview, testBER_noLength


### Question 5
def Jaccard(s1, s2):
    union = len(s1 | s2)
    if union == 0:
        return 0
    return len(s1 & s2) / union


def mostSimilar(i, N, usersPerItem):
    similarities = []
    users = usersPerItem[i]
    for j in usersPerItem:
        if j == i:
            continue
        similarities.append((Jaccard(users, usersPerItem[j]), j))
    similarities.sort(reverse=True)
    # List of (similarity, itemID) pairs
    return similarities[:N]


### Question 6
def MSE(y, ypred):
    y = numpy.array(y, dtype=float)
    ypred = numpy.array(ypred, dtype=float)
    return float(numpy.mean((y - ypred) ** 2))


def getMeanRating(dataTrain):
    return float(numpy.mean([d['star_rating'] for d in dataTrain]))


def getUserAverages(itemsPerUser, ratingDict):
    userAverages = {}
    for u in itemsPerUser:
        rs = [ratingDict[(u, i)] for i in itemsPerUser[u]]
        userAverages[u] = sum(rs) / len(rs)
    return userAverages


def getItemAverages(usersPerItem, ratingDict):
    itemAverages = {}
    for i in usersPerItem:
        rs = [ratingDict[(u, i)] for u in usersPerItem[i]]
        itemAverages[i] = sum(rs) / len(rs)
    return itemAverages


def predictRating(user, item, ratingMean, reviewsPerUser, usersPerItem, itemsPerUser, userAverages, itemAverages):
    # Item never seen in training -> global mean
    if item not in itemAverages:
        return ratingMean
    users_i = usersPerItem[item]
    num, den = 0.0, 0.0
    for j in itemsPerUser.get(user, ()):
        if j == item:
            continue
        sim = Jaccard(users_i, usersPerItem[j])
        num += (ratingDict_lookup(user, j, reviewsPerUser) - itemAverages[j]) * sim
        den += sim
    if den == 0:
        return itemAverages[item]
    return itemAverages[item] + num / den


def ratingDict_lookup(user, item, reviewsPerUser):
    # reviewsPerUser only contains training reviews, so this is a train-only lookup
    cache = _ratingCache.get(id(reviewsPerUser))
    if cache is None:
        cache = {}
        for u, revs in reviewsPerUser.items():
            for r in revs:
                cache[(u, r['product_id'])] = r['star_rating']
        _ratingCache[id(reviewsPerUser)] = cache
    return cache[(user, item)]


_ratingCache = {}


### Question 7
def predictRatingQ7(user, item, ratingMean, reviewsPerUser, usersPerItem, itemsPerUser, userAverages, itemAverages):
    # Regularized user + item bias model, with a small similarity-based correction
    lam = 5.0
    bi, bu = 0.0, 0.0
    if item in itemAverages:
        n = len(usersPerItem[item])
        bi = (itemAverages[item] - ratingMean) * n / (n + lam)
    if user in userAverages:
        m = len(itemsPerUser[user])
        bu = (userAverages[user] - ratingMean) * m / (m + lam)
    pred = ratingMean + bi + bu
    return float(min(5.0, max(1.0, pred)))
