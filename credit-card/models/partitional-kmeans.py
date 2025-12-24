import pandas as pd

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


#------------------------------------------------------
#   using agglomerative algorithm on data with outliers
#------------------------------------------------------


data=pd.read_csv('../data/interim/credit_card_feature_engineering.csv')


# n_clusters == 8

k_means=KMeans(n_clusters=8)

labels=k_means.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# 0.437
silhouette_score(data,labels)


###################

#----------------
# best k value
#----------------

sse_values=[]
k_values=range(2,11)

for k in k_values:
    kmeans=KMeans(n_clusters=k)
    kmeans.fit(data)
    #sum squared error
    sse_values.append(kmeans.inertia_) 

plt.plot(k_values,sse_values,marker='o')
plt.xlabel('k values')
plt.ylabel('sse')
plt.grid()
plt.show()

## model of best k value


k_means=KMeans(n_clusters=4)

labels=k_means.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# 0.42
silhouette_score(data,labels)


#---------------------
#   as a conclusion
#---------------------

"""
my conclusing on kmeans algorithm using dataset while keeping outliers

the clusters are well defined when we use the best k value which is a set of 4 clusters
even if the score is slightly less than the default n_cluster value

"""

########################################################################################################


#-------------------------------------------------------------
#   using agglomerative algorithm on data without outliers
#-------------------------------------------------------------


data=pd.read_csv('../data//processed/credit_card_zscore.csv')

# n_clusters == 8

k_means=KMeans(n_clusters=8)

labels=k_means.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# 0.382
silhouette_score(data,labels)


###################

#----------------
# best k value
#----------------

sse_values=[]
k_values=range(2,11)

for k in k_values:
    kmeans=KMeans(n_clusters=k)
    kmeans.fit(data)
    #sum squared error
    sse_values.append(kmeans.inertia_) 

plt.plot(k_values,sse_values,marker='o')
plt.xlabel('k values')
plt.ylabel('sse')
plt.grid()
plt.show()

## model of best k value


k_means=KMeans(n_clusters=3)

labels=k_means.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# k=3 -- 0.415
silhouette_score(data,labels)


#---------------------
#   as a conclusion
#---------------------

"""
my conclusing on kmeans algorithm using dataset without outliers
the clusters are well defined using the best k value which is a set of 3 clusters

"""


#----------------------------------------------------
#   using agglomerative algorithm on normalized data 
#----------------------------------------------------


data=pd.read_csv('../data//processed/credit_card_normalization.csv')

# n_clusters == 8

k_means=KMeans(n_clusters=8)

labels=k_means.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# 0.40
silhouette_score(data,labels)


###################

#----------------
# best k value
#----------------

sse_values=[]
k_values=range(2,11)

for k in k_values:
    kmeans=KMeans(n_clusters=k)
    kmeans.fit(data)
    #sum squared error
    sse_values.append(kmeans.inertia_) 

plt.plot(k_values,sse_values,marker='o')
plt.xlabel('k values')
plt.ylabel('sse')
plt.grid()
plt.show()

## model of best k value


k_means=KMeans(n_clusters=3)

labels=k_means.fit_predict(data)

plt.scatter(data["PURCHASES"],data["CREDIT_LIMIT"],c=labels)
plt.xlabel("PURCHASES VALUES")
plt.ylabel("CREDIT_LIMIT VALUES")

# 0.457
silhouette_score(data,labels)


#---------------------
#   as a conclusion
#---------------------

"""
my conclusing on kmeans algorithm using normalized data

the clusters are still not well defined when we use the best k value which is a set of 3 clusters
knowing that kmeans is sensitive to scaling, i particularly used StandardScaler (which has no fixed range and do not modify distribution)

"""