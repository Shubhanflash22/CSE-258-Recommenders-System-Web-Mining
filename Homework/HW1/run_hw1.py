import gzip
import json
import random
import dateutil.parser

# Uses homework1.py if it exists, otherwise homework1_myanswers.py
try:
    import homework1
except ModuleNotFoundError:
    import homework1_myanswers as homework1

root = r"C:\Users\shubh\Desktop\Hard disk\College(PG)\Academics at UCSD\Y2Q1\CSE 258 - Recommender Systems\Homework\Dataset"

# Book data (fantasy)
dataset = []
with gzip.open(root + r"\fantasy_10000.json.gz") as f:
    for l in f:
        dataset.append(json.loads(l))

for d in dataset:
    d['parsed_date'] = dateutil.parser.parse(d['date_added'])

dataset4 = dataset[:]
random.seed(0)
random.shuffle(dataset4)

# Beer data
datasetB = []
with open(root + r"\beer_50000.json") as f:
    for l in f:
        datasetB.append(eval(l))

# Question 1
theta1, MSE1 = homework1.Q1(dataset)
print("Q1 theta:", theta1)
print("Q1 MSE:", MSE1)

# Question 2
X, Y, MSE = homework1.Q2(dataset)
print("Q2:", (X[0], Y[0], MSE))

# Question 3
X, Y, MSE = homework1.Q3(dataset)
print("Q3:", (X[0], Y[0], MSE))

# Question 4
print("Q4:", homework1.Q4(dataset4))

# Question 5
print("Q5 (TP, TN, FP, FN, BER):", homework1.Q5(datasetB, homework1.featureQ5))

# Question 6
print("Q6:", homework1.Q6(datasetB))

# Question 7
_, _, _, _, BER5 = homework1.Q5(datasetB, homework1.featureQ5)
_, _, _, _, BER7 = homework1.Q5(datasetB, homework1.featureQ7)
print("Q7 (BER5, BER7):", (BER5, BER7))
