import pandas as pd

import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering


#------------------------------------------------------
#   using agglomerative algorithm on data with outliers
#------------------------------------------------------


data=pd.read_csv('../data/interim/credit_card_feature_engineering.csv')


# n_clusters == 3

agglo_model=AgglomerativeClustering(n_clusters=3)

labels=agglo_model.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# n_clusters == 4

agglo_model=AgglomerativeClustering(n_clusters=4)

labels=agglo_model.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")


#---------------------
#   as a conclusion
#---------------------

"""
my conclusing on agglomerative algorithm using dataset while keeping outliers

the clusters are not well defined but at least if we set 3 or 4 clusters we can segmentize customer base

"""

########################################################################################################


#-------------------------------------------------------------
#   using agglomerative algorithm on data without outliers
#-------------------------------------------------------------


data=pd.read_csv('../data//processed/credit_card_zscore.csv')

# n_clusters == 3

agglo_model=AgglomerativeClustering(n_clusters=3)

labels=agglo_model.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")


#---------------------
#   as a conclusion
#---------------------

"""
my conclusing on agglomerative algorithm using dataset without outliers

the clusters are more clear when we set 3 clusters, it helps in the segmentatiion of customer base

"""


#----------------------------------------------------
#   using agglomerative algorithm on normalized data 
#----------------------------------------------------


data=pd.read_csv('../data//processed/credit_card_normalization.csv')

# n_clusters == 3

agglo_model=AgglomerativeClustering(n_clusters=3)

labels=agglo_model.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")


# n_clusters == 5

agglo_model=AgglomerativeClustering(n_clusters=5)

labels=agglo_model.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")


#---------------------
#   as a conclusion
#---------------------

"""
my conclusing on agglomerative algorithm using normalized data

the clusters are not well represented, even if we increase the number of clusters does not help in the segmentatiion of customer base

"""