import pandas as pd

data=pd.read_csv('../data/raw/Credit_card_dataset.csv')

#--------------------------------------------
#    replace null values & removing ID column
#--------------------------------------------

data.fillna(data['CREDIT_LIMIT'].median(),inplace=True)

new_data=data.drop(columns='CUST_ID')

#----------------------
#    export data
#----------------------

new_data.to_csv('../data/interim/credit_card_feature_engineering.csv',index_label=False)