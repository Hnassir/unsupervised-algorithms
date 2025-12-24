import pandas as pd

from scipy import stats
import numpy as np

data=pd.read_csv('../data/interim/credit_card_feature_engineering.csv')


#-----------------------------------
#   removing outliers using Zscore
#-----------------------------------

numeric_df=data.select_dtypes(include=[np.number])


result=stats.zscore(numeric_df)

zscores_res=np.abs(result)

new_data=numeric_df[(zscores_res<=3).all(axis=1)]


new_data.to_csv('../data/processed/credit_card_zscore.csv',index_label=False)


#--------------------------------------------------------------
#   keeping outliers by normalizing dataset using standerscaler
#--------------------------------------------------------------

from sklearn.preprocessing import StandardScaler

normal_scaler=StandardScaler()

df=normal_scaler.fit_transform(data)

data_frame=pd.DataFrame(df,columns=data.columns)

data_frame.to_csv('../data/processed/credit_card_normalization.csv',index_label=False)