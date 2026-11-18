import gzip
import random
from collections import defaultdict

# Uses homework2.py if it exists, otherwise homework2_myanswers.py
try:
    import homework2
except ModuleNotFoundError:
    import homework2_myanswers as homework2

root = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y2Q1\CSE 258 - Recommender Systems\Homework\Dataset"

# ---------------- Beer data (Q1-Q4) ----------------
data = []
with open(root + r"\beer_50000.json") as f:
    for l in f:
        data.append(eval(l))

random.seed(0)
random.shuffle(data)

dataTrain = data[:25000]
dataValid = data[25000:37500]
dataTest = data[37500:]

categoryCounts = defaultdict(int)
for d in data:
    categoryCounts[d['beer/style']] += 1
categories = [c for c in categoryCounts if categoryCounts[c] > 1000]
catID = dict(zip(list(categories), range(len(categories))))

# Question 1
mod, validBER, testBER = homework2.Q1(catID, dataTrain, dataValid, dataTest)
print("Q1 (validBER, testBER):", (validBER, testBER))

# Question 2
mod, validBER, testBER = homework2.Q2(catID, dataTrain, dataValid, dataTest)
print("Q2 (validBER, testBER):", (validBER, testBER))

# Question 3
mod, validBER, testBER = homework2.Q3(catID, dataTrain, dataValid, dataTest)
print("Q3 (validBER, testBER):", (validBER, testBER))

# Question 4
print("Q4 (noCat, noReview, noLength):",
      homework2.Q4(1, catID, dataTrain, dataValid, dataTest))

# ---------------- Amazon Musical Instruments (Q5-Q7) ----------------
path = root + r"\amazon_reviews_us_Musical_Instruments_v1_00.tsv.gz"
f = gzip.open(path, 'rt', encoding="utf8")
header = f.readline().strip().split('\t')

review_dataset = []
pairsSeen = set()
for line in f:
    fields = line.strip().split('\t')
    d = dict(zip(header, fields))
    ui = (d['customer_id'], d['product_id'])
    if ui in pairsSeen:
        print("Skipping duplicate user/item:", ui)
        continue
    pairsSeen.add(ui)
    d['star_rating'] = int(d['star_rating'])
    d['helpful_votes'] = int(d['helpful_votes'])
    d['total_votes'] = int(d['total_votes'])
    review_dataset.append(d)

reviewDataTrain = review_dataset[:int(len(review_dataset) * 0.9)]
reviewDataTest = review_dataset[int(len(review_dataset) * 0.9):]

usersPerItem = defaultdict(set)
itemsPerUser = defaultdict(set)
itemNames = {}
ratingDict = {}
reviewsPerUser = defaultdict(list)

for d in reviewDataTrain:
    user, item = d['customer_id'], d['product_id']
    usersPerItem[item].add(user)
    itemsPerUser[user].add(item)
    reviewsPerUser[user].append(d)

for d in review_dataset:
    user, item = d['customer_id'], d['product_id']
    ratingDict[(user, item)] = d['star_rating']
    itemNames[item] = d['product_title']

# Question 5
print("Q5:", homework2.mostSimilar("B00KCHRKD6", 10, usersPerItem))

# Question 6
ratingMean = homework2.getMeanRating(reviewDataTrain)
userAverages = homework2.getUserAverages(itemsPerUser, ratingDict)
itemAverages = homework2.getItemAverages(usersPerItem, ratingDict)

alwaysPredictMean = [ratingMean for d in reviewDataTest]
simPredictions = [homework2.predictRating(d['customer_id'], d['product_id'], ratingMean,
                                          reviewsPerUser, usersPerItem, itemsPerUser,
                                          userAverages, itemAverages) for d in reviewDataTest]
labels = [d['star_rating'] for d in reviewDataTest]
print("Q6 MSE (similarity model):", homework2.MSE(simPredictions, labels))
print("Q6 MSE (always mean):     ", homework2.MSE(alwaysPredictMean, labels))

# Question 7
q7Predictions = [homework2.predictRatingQ7(d['customer_id'], d['product_id'], ratingMean,
                                           reviewsPerUser, usersPerItem, itemsPerUser,
                                           userAverages, itemAverages) for d in reviewDataTest]
m1 = homework2.MSE(simPredictions, labels)
m2 = homework2.MSE(q7Predictions, labels)
m3 = homework2.MSE(alwaysPredictMean, labels)
print("Q7 MSE:", m2)
print("Q7 beats Q6 and naive:", 1.0 * ((m2 < m1) and (m2 < m3)))
