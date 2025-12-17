# -*- coding: utf-8 -*-
#stats_test
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller,kpss
from scipy.cluster.hierarchy import linkage,fcluster

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as ac

def adf_test(timeseries):
    '''
    adfuller test를 실행하는 함수
    
    Input
    timeseries : 시계열 데이터 정보가 들어있는 array
    
    Output
    시계열 검정결과가 포함된 pd.Series
    
    '''
    
    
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
    '''
    kpss test를 실행하는 함수
    
    Input
    timeseries : 시계열 데이터 정보가 들어있는 array
    
    Output
    시계열 검정결과가 포함된 pd.Series
    
    '''
    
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
    
    iqr 상한 및 하한값을 구하는 함수
    
    Input
    tmp_sr : pd.Series 데이터
    c : IQR 배수 설정값 (Default 1.5)
    
    Output
    lower_bound : IQR 하한값 (float)
    upper_bound : IQR 상한값 (float)
    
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
    
    iqr을 기반으로한 이상치들을 np.nan으로 변환하는 함수 --> 길이는 동일함
    
    Input
    tmp_sr : pd.Series 데이터
    c : IQR 배수 설정값 (Default 1.5)
    
    Output
    filtered_sr : 이상치가 np.nan값으로 변환된 pd.Series
    
    '''
    lower_bound,upper_bound=get_iqr_boundary(tmp_sr,c=1.5)
    filtered_sr=pd.Series([i if (i >lower_bound)&(i <upper_bound) else np.nan for i in tmp_sr.values],index=tmp_sr.index)
    return filtered_sr

def remove_outliers_iqr(tmp_sr=pd.Series,c=1.5):
    '''
    Takes Series for an input, and removes all outliers based on iqr (Different Length)
    
    iqr을 기반으로한 이상치들을 np.nan으로 변환하는 함수 --> 길이는 다름
    
    Input
    tmp_sr : pd.Series 데이터
    c : IQR 배수 설정값 (Default 1.5)
    
    Output
    filtered_sr : 이상치가 제거된 pd.Series
    
    '''
    lower_bound,upper_bound=get_iqr_boundary(tmp_sr,c=1.5)
    
    filtered_sr=tmp_sr[(tmp_sr>=lower_bound) & (tmp_sr<=upper_bound)]
    return filtered_sr


def get_clusters(data,n_clusters=20):
    '''
    주어진 데이터 테이블로 상관행렬을 구성하고, 상관성을 바탕으로 군집화를 하는 함수
    
    Input
    data : 데이터 테이블
    n_clusters : 군집 개수 (Default 20)
    
    Output
    cluster_df : data에 속한 column과 대응하는 군집이 포함된 pd.DataFrame
    
    '''
    
    distance_matrix=data.corr()
    linkage_matrix=linkage(distance_matrix,method='complete')
    
    clusters=fcluster(linkage_matrix,t=n_clusters,criterion='maxclust')
    cluster_df=pd.DataFrame({'column_name':data.columns,'cluster':clusters})
    return cluster_df

def cluster_twice(market_preprocessed,vmt):
    '''
    시장 정보를 요약하기 위해 군집화를 2회 수행하는 함수
    
    Input
    market_preprocessed : 전처리가 완료된 데이터 테이블
    vmt : Var-Meta
    
    Process
    1. 전처리가 완료된 데이터로 1차 군집화를 수행 (군집 개수 40개)
    2. 군집 데이터테이블에 Var-Meta를 join
    3. 군집별 중앙값으로 생성된 데이터 테이블을 생성 (Column 개수 40개)
    4. 생성된 데이터 테이블로 2차 군집화를 수행 (군집 개수 20개)
    5. 군집 데이터테이블에 군집 변수를 2차 군집화 결과로 업데이트
    
    Output
    new_merged_cluster_df : 변수와 변수 META, 최종 군집 정보가 포함된 pd.DataFrame
    
    '''
    
    #1차 Clustering
    cluster_df=get_clusters(market_preprocessed,n_clusters=40)
    cluster_df['org_name']=[ac.get_org_var_name(c) for c in cluster_df['column_name']]
    merged_cluster_df=cluster_df.merge(vmt[['VAR_NAME','VAR_DESC','CATEGORY_NAME','COUNTRY']],left_on='org_name',right_on='VAR_NAME')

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
    '''
    데이터를 표준화 하는 함수
    
    Input
    data : 데이터 테이블
    
    Output
    std_data : 표준화가 완료된 데이터 테이블
    '''
    
    scaler=StandardScaler()
    std_data=pd.DataFrame(scaler.fit_transform(data),index=data.index,columns=data.columns)
    return std_data

def get_pca_transform_data(data):
    '''
    Gets the transformed dataframe and the pca_explained_ratio array of the given dataset
    데이터를 표준화 하는 함수
    
    Input
    data : 데이터 테이블
    
    Output
    std_data : 표준화가 완료된 데이터 테이블
    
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
    
    X 변수들의 y에 대한 선형적 설명력을 알기 위해 R^2를 계산하는 함수
    
    Input
    X : 변수들로 구성된 pd.DataFrame()
    y : 설명할 대상이 되는 pd.DataFrame()
    
    Output
    r_squared : X의 y에 대한 R^2
    '''
    model=LinearRegression()
    model.fit(X,y)
    y_pred=model.predict(X)
    r_squared=r2_score(y,y_pred)
    return r_squared
