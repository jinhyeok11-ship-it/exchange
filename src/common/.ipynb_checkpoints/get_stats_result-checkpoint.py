# -*- coding: utf-8 -*-
#stats_test
import pandas as pd
import numpy as np
import ac_preprocess_util as ac
from statsmodels.tsa.stattools import adfuller,kpss
from scipy.cluster.hierarchy import linkage,fcluster

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def adf_test(timeseries):
    #print("Results of Dickey-Fuller Test:")
    #귀무가설: 단위근이 존재한다,시계열이 비정상적이다, 값의 확률분포가 시점에 따라 달라진다
    #https://rfriend.tistory.com/694
    dftest = adfuller(timeseries, autolag="AIC")
    dfoutput = pd.Series(
        dftest[0:4],
        index=[
            "Test Statistic",
            "p-value",
            "#Lags Used",
            "Number of Observations Used",
        ],
    )
    for key, value in dftest[4].items():
        dfoutput["Critical Value (%s)" % key] = value
    return dfoutput

def kpss_test(timeseries):
    #귀무가설: 시계열이 정상적이다, 값의 확률분포가 시점과 관계없이 같다
    kpsstest = kpss(timeseries, regression="c", nlags="auto")
    kpss_output = pd.Series(
        kpsstest[0:3], index=["Test Statistic", "p-value", "Lags Used"]
    )
    for key, value in kpsstest[3].items():
        kpss_output["Critical Value (%s)" % key] = value
    return kpss_output

def get_iqr_boundary(tmp_sr:pd.Series,c=1.5):
    '''
    Takes Series for an input, and provides iqr boundaries (upper and lower)
    '''
    q1 = tmp_sr.quantile(0.25)
    q3 = tmp_sr.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - c * iqr
    upper_bound = q3 + c * iqr
    return lower_bound,upper_bound

def replace_outlier_iqr(tmp_sr:pd.Series(),c=1.5):
    '''
    Takes Series for an input, and replaces all outliers to np.nan based on iqr (Same Length)
    '''
    lower_bound,upper_bound=get_iqr_boundary(tmp_sr,c=1.5)
    filtered_sr=pd.Series([i if (i >lower_bound)&(i <upper_bound) else np.nan for i in tmp_sr.values],index=tmp_sr.index)
    return filtered_sr

def remove_outliers_iqr(tmp_sr=pd.Series,c=1.5):
    '''
    Takes Series for an input, and removes all outliers based on iqr (Different Length)
    '''
    lower_bound,upper_bound=get_iqr_boundary(tmp_sr,c=1.5)
    
    filtered_sr=tmp_sr[(tmp_sr>=lower_bound) & (tmp_sr<=upper_bound)]
    return filtered_sr


def get_clusters(data,n_clusters=20):
    distance_matrix=data.corr()
    linkage_matrix=linkage(distance_matrix,method='complete')
    
    clusters=fcluster(linkage_matrix,t=n_clusters,criterion='maxclust')
    cluster_df=pd.DataFrame({'column_name':data.columns,'cluster':clusters})
    return cluster_df

def cluster_twice(market_preprocessed,vmt):
    #1차 Clustering
    cluster_df=get_clusters(market_preprocessed,n_clusters=40)
    cluster_df['org_name']=[ac.get_org_var_name(c) for c in cluster_df['column_name']]
    merged_cluster_df=cluster_df.merge(vmt[['VAR_NAME','VAR_DESC','CATEGORY_NAME','COUNTRY']],left_on='org_name',right_on='VAR_NAME')

#     #1차 Clustering 별로 중간값으로 다시 Grouping
#     def processInput(row):
#         tmp_row=market_preprocessed[list(row['column_name'])]
#         idx_standard=tmp_row.median(axis=1)
#         return pd.DataFrame(idx_standard).T

#     clustered_vectors=merged_cluster_df.groupby('cluster').apply(processInput).reset_index(drop=True).T
#     clustered_vectors.columns=['Cluster__'+str(idx+1) for idx in clustered_vectors.columns]

    #1차 Clustering 별로 다시 Grouping
    clustered_vectors=pd.DataFrame()
    for idx, row in merged_cluster_df.groupby('cluster'):
        tmp_row=market_preprocessed[list(row['column_name'])]
        idx_standard=tmp_row.median(axis=1)
        clustered_vectors['Cluster__'+str(idx)]=idx_standard

    #중간값으로 grouping 된 값으로 2차 Clustering
    cluster_df=get_clusters(clustered_vectors,n_clusters=20)
    cluster_df['original_cluster']=[int(i.split('__')[1]) for i in cluster_df['column_name']]
    cluster_df=cluster_df.set_index(cluster_df['original_cluster'])

    cluster_dict={k:cluster_df.loc[k]['cluster'] for k in cluster_df.index}

    new_merged_cluster_df=merged_cluster_df.copy(deep=True)
    new_merged_cluster_df['cluster']=new_merged_cluster_df['cluster'].replace(cluster_dict)
    new_merged_cluster_df=new_merged_cluster_df.drop('org_name',axis=1)
    
    return new_merged_cluster_df

def standardize_data(data):
    scaler=StandardScaler()
    std_data=pd.DataFrame(scaler.fit_transform(data),index=data.index,columns=data.columns)
    return std_data

def get_pca_transform_data(data):
    '''
    Gets the transformed dataframe and the pca_explained_ratio array of the given dataset
    '''
    pca=PCA(n_components=0.9) ###0.9 --> 0.7 로 변경 20231229 ###0.7 --> 0.9 로 변경 20240104 만들어지는 PC 수가 너무 적음
    pca_scaled_cluster_bulk_data_values=pca.fit_transform(data)
    pca_scaled_cluster_bulk_data=pd.DataFrame(pca_scaled_cluster_bulk_data_values,index=data.index)
    pca_scaled_cluster_bulk_data.columns=[f'PC{n}' for n in pca_scaled_cluster_bulk_data.columns]
    pca_explained_variance_ratio=pca.explained_variance_ratio_
    return pca_scaled_cluster_bulk_data , pca_explained_variance_ratio

def get_rsquared(X,y):
    '''
    Gets the rsquared value of X towards y in a LinearRegression Relationship.
    '''
    model=LinearRegression()
    model.fit(X,y)
    y_pred=model.predict(X)
    r_squared=r2_score(y,y_pred)
    return r_squared
