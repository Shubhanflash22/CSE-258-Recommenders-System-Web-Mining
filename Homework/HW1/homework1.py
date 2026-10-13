from collections import defaultdict
from sklearn import linear_model
import numpy
import math

def getMaxLen(dataset):
    maxLen = max(len(d['review_text']) for d in dataset)
    return maxLen
def featureQ1(datum, maxLen):
    return [1, len(datum['review_text']) / maxLen]
def Q1(dataset):
    maxLen = getMaxLen(dataset)
    X = numpy.array([featureQ1(d, maxLen) for d in dataset])
    Y = numpy.array([d['rating'] for d in dataset])
    theta, residuals, rank, singular_values = numpy.linalg.lstsq(X, Y, rcond=None)
    MSE = float(numpy.mean((Y - X.dot(theta)) ** 2))
    return theta, MSE

def featureQ2(datum, maxLen):
    t = datum['parsed_date']
    weekday = [0] * 6
    if t.weekday() > 0:
        weekday[t.weekday() - 1] = 1
    month = [0] * 11
    if t.month > 1:
        month[t.month - 2] = 1
    return [1, len(datum['review_text']) / maxLen] + weekday + month
def Q2(dataset):
    maxLen = getMaxLen(dataset)
    X2 = [featureQ2(d, maxLen) for d in dataset]
    Y2 = [d['rating'] for d in dataset]
    Xa = numpy.array(X2)
    Ya = numpy.array(Y2)
    theta, residuals, rank, singular_values = numpy.linalg.lstsq(Xa, Ya, rcond=None)
    MSE2 = float(numpy.mean((Ya - Xa.dot(theta)) ** 2))
    return X2, Y2, MSE2

def featureQ3(datum, maxLen):
    t = datum['parsed_date']
    return [1, len(datum['review_text']) / maxLen, t.weekday(), t.month]
def Q3(dataset):
    maxLen = getMaxLen(dataset)
    X3 = [featureQ3(d, maxLen) for d in dataset]
    Y3 = [d['rating'] for d in dataset]
    Xa = numpy.array(X3)
    Ya = numpy.array(Y3)
    theta, residuals, rank, singular_values = numpy.linalg.lstsq(Xa, Ya, rcond=None)
    MSE3 = float(numpy.mean((Ya - Xa.dot(theta)) ** 2))
    return X3, Y3, MSE3

def fit_and_test(feat, ds):
    dataset = ds
    maxLen = getMaxLen(dataset)
    half = len(dataset) // 2
    train, test = dataset[:half], dataset[half:]
    Xtr = numpy.array([feat(d, maxLen) for d in train])
    Ytr = numpy.array([d['rating'] for d in train])
    Xte = numpy.array([feat(d, maxLen) for d in test])
    Yte = numpy.array([d['rating'] for d in test])
    theta, residuals, rank, singular_values = numpy.linalg.lstsq(Xtr, Ytr, rcond=None)
    return float(numpy.mean((Yte - Xte.dot(theta)) ** 2))
def Q4(dataset):
    test_mse2 = fit_and_test(featureQ2, dataset)
    test_mse3 = fit_and_test(featureQ3, dataset)
    return test_mse2, test_mse3


def featureQ5(datum):
    return [len(datum['review/text'])]
def Q5(dataset, feat_func):
    X = numpy.array([feat_func(d) for d in dataset])
    y = numpy.array([d['review/overall'] >= 4 for d in dataset])
    mod = linear_model.LogisticRegression(class_weight='balanced', max_iter=1000)
    mod.fit(X, y)
    pred = mod.predict(X)
    TP = int(numpy.sum((pred == 1) & (y == 1)))
    TN = int(numpy.sum((pred == 0) & (y == 0)))
    FP = int(numpy.sum((pred == 1) & (y == 0)))
    FN = int(numpy.sum((pred == 0) & (y == 1)))
    BER = 0.5 * (FN / (TP + FN) + FP / (TN + FP))
    return TP, TN, FP, FN, BER

def Q6(dataset):
    X = numpy.array([featureQ5(d) for d in dataset])
    y = numpy.array([d['review/overall'] >= 4 for d in dataset])
    mod = linear_model.LogisticRegression(class_weight='balanced', max_iter=1000)
    mod.fit(X, y)
    scores = mod.decision_function(X)
    order = numpy.argsort(-scores)
    sortedLabels = y[order]
    precs = []
    for K in [1, 100, 1000, 10000]:
        precs.append(float(numpy.mean(sortedLabels[:K])))
    return precs

def featureQ7(datum):
    return [
        len(datum['review/text']) / 1000,
        datum['review/aroma'],
        datum['review/appearance'],
        datum['review/palate'],
        datum['review/taste'],
    ]