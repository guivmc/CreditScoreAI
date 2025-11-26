import pandas as pd
import matplotlib.pyplot as plt

# C:\MeuGit\PosIA\CreditScoreAI\Datasets\credit_risk_dataset.csv
dataset_train=pd.read_csv("Datasets/credit_risk_dataset.csv")
dataset_validation=pd.read_csv("Datasets/credit_risk_validation.csv")


dataset_train.plot(kind="scatter", x="person_age", y="person_income")
plt.show()
