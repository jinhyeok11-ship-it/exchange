# -*- coding: utf-8 -*-
"""
Created on Tue Sep 28 08:52:22 2021

@author: turtlejsk
@editor : Jiyeong Moon, 21/10/27
 - Juhyung Kim, 23/12/26

"""

from math import ceil
import time

import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn import metrics
import matplotlib.pyplot as plt

#
import sklearn.feature_selection as fs
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

#
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import SelectPercentile
from sklearn.feature_selection import f_regression #for regression
from sklearn.feature_selection import mutual_info_regression
from sklearn.feature_selection import chi2 #for classification
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import mutual_info_classif

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression

from sklearn.metrics import r2_score,mean_absolute_error, mean_squared_error
#
import xgboost as xgb
import scipy.signal as ss

from pycaret.regression import *
from pycaret.regression import setup as setup_regres

# 
import math


def selectKBest(datetime, df, target):
    """
        input: datetime : pd.DataFrame
                df : pd.DataFrame
                target : pd.DataFrame
        output:selectkbest_result : pd.DataFrame
        description: 
    """
    target_name = list(target.columns)[1]
    merge_date = pd.merge(datetime, df, left_on='Date',right_on='Date', how='left')
    merge_target = pd.merge(merge_date, target, left_on='Date',right_on='Date', how='left')
    merge_target.drop(['Date'],axis=1, inplace = True)
    merge_target = merge_target.replace(r'\W+','', regex=True)
    merge_target.replace('.', np.nan, regex=False, inplace = True)
    merge_target = merge_target.apply(pd.to_numeric)
    merge_target.dtypes[merge_target.dtypes != np.float]
    X = merge_target[merge_target.columns.difference([target_name])]
    y = merge_target.loc[:,target_name]
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2, shuffle = False)
    selector = SelectKBest(score_func=f_regression, k='all')
    ## 학습데이터에 fit_transform 
    X_train_selected = selector.fit_transform(X_train, y_train)
    ## 테스트 데이터는 transform
    X_test_selected = selector.transform(X_test)
    #X_train_selected.shape, X_test_selected.shape
    all_names = list(merge_target.columns)
    scores = selector.scores_[selector.get_support()]
    names_scores = list(zip(all_names, scores))
    ns_df = pd.DataFrame(data = names_scores, columns=['Feat_names','F_Scores'])
    selectkbest_result = ns_df.sort_values(['F_Scores','Feat_names'], ascending =[False,True])
    return selectkbest_result


def selectKBest_without_shuffle(datetime, df, target):
    """
        input: datetime : pd.DataFrame
                df : pd.DataFrame
                target : pd.DataFrame
        output:selectkbest_result : pd.DataFrame
        description: 
    """
    target_name = list(target.columns)[1]
    merge_date = pd.merge(datetime, df, left_on='Date',right_on='Date', how='left')
    merge_target = pd.merge(merge_date, target, left_on='Date',right_on='Date', how='left')
    merge_target.drop(['Date'],axis=1, inplace = True)
    merge_target = merge_target.replace(r'\W+','', regex=True)
    merge_target.replace('.', np.nan, regex=False, inplace = True)
    merge_target = merge_target.apply(pd.to_numeric)
    merge_target.dtypes[merge_target.dtypes != np.float]
    X = merge_target[merge_target.columns.difference([target_name])]
    y = merge_target.loc[:,target_name]
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2, shuffle = False)
    selector = SelectKBest(score_func=f_regression, k='all')
    ## 학습데이터에 fit_transform 
    X_train_selected = selector.fit_transform(X_train, y_train)
    ## 테스트 데이터는 transform
    X_test_selected = selector.transform(X_test)
    #X_train_selected.shape, X_test_selected.shape
    all_names = list(merge_target.columns)
    scores = selector.scores_[selector.get_support()]
    names_scores = list(zip(all_names, scores))
    ns_df = pd.DataFrame(data = names_scores, columns=['Feat_names','F_Scores'])
    selectkbest_result = ns_df.sort_values(['F_Scores','Feat_names'], ascending =[False,True])
    return selectkbest_result

def selectKBest_without_shuffle_predfix(datetime, df, target, pred_size):
    """
        input: datetime : pd.DataFrame
                df : pd.DataFrame
                target : pd.DataFrame
        output:selectkbest_result : pd.DataFrame
        description: 
    """
    target_name = list(target.columns)[0]
    merge_date = pd.merge(datetime, df, left_on='Date',right_on='Date', how='left')
    merge_target = pd.merge(merge_date, target, left_on='Date',right_on='Date', how='left')
    merge_target.reset_index(drop = True, inplace = True)
    merge_target = merge_target.replace(r'\W+','', regex=True)
    merge_target.replace('.', np.nan, regex=False, inplace = True)
    merge_target = merge_target.apply(pd.to_numeric)
    merge_target.dtypes[merge_target.dtypes != np.float]
    X = merge_target[merge_target.columns.difference([target_name])]
    y = merge_target.loc[:,target_name]
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=len(X)-pred_size,  
                                                        test_size=pred_size, shuffle = False)
    selector = SelectKBest(score_func=f_regression, k='all')
    ## 학습데이터에 fit_transform 
    X_train_selected = selector.fit_transform(X_train, y_train)
    ## 테스트 데이터는 transform
    X_test_selected = selector.transform(X_test)
    #X_train_selected.shape, X_test_selected.shape
    all_names = list(merge_target.columns)
    scores = selector.scores_[selector.get_support()]
    names_scores = list(zip(all_names, scores))
    ns_df = pd.DataFrame(data = names_scores, columns=['Feat_names','F_Scores'])
    selectkbest_result = ns_df.sort_values(['F_Scores','Feat_names'], ascending =[False,True])
    return selectkbest_result


def selectKBest_threshold(selectkbest_result, threshold):
    """
        input: selectkbest_result : pd.DataFrame
        output:selectkbest_ranking : pd.DataFrame
        description: 
    """
    selectkbest_result['cum_sum'] = selectkbest_result['F_Scores'].cumsum()
    selectkbest_result['cum_perc'] = 100*selectkbest_result['cum_sum']/selectkbest_result['F_Scores'].sum()
    included = selectkbest_result['cum_perc'] <= threshold
    result = selectkbest_result.loc[included,:]
    return result


def feature_selction_merge(date,df1,df2,df3,df4,covid,bulk,mopj):
    """
        input: datetime : pd.DataFrame
                df1 : pd.DataFrame
                df2 : pd.DataFrame
                df3 : pd.DataFrame
                df4 : pd.DataFrame
                covid : pd.DataFrame
                bulk : pd.DataFrame
                mopj : pd.DataFrame
        output:merge3 : pd.DataFrame
        description: 
    """
    #fred daily 전처리
    
    bulk= bulk.interpolate(method='cubic')
    bulk=bulk.fillna(method='bfill')
    bulk=bulk.fillna(method='ffill')
    #전체 파일 merge
    #PATCH : mergeDataFrameDP
    m = pd.merge(date, df, left_on='Date',right_on='Date', how='left')
    m1 = pd.merge(m, df1, left_on='Date',right_on='Date', how='left')
    m2 = pd.merge(m1, df2, left_on='Date',right_on='Date', how='left')
    m3 = pd.merge(m2, df3, left_on='Date',right_on='Date', how='left')
    m4 = pd.merge(m3, df4, left_on='Date',right_on='Date', how='left')
    m41 = pd.merge(m4, covid, left_on='Date',right_on='Date', how='left')
    merge = pd.merge(m41, bulk, left_on='Date',right_on='Date', how='left')
    merge3 = pd.merge(merge, mopj, left_on='Date',right_on='Date', how='left')
    return merge3


def feature_selction_merge2(date,df,covid,bulk,mopj):
    """
        input: datetime : pd.DataFrame
                df1 : pd.DataFrame
                df2 : pd.DataFrame
                df3 : pd.DataFrame
                df4 : pd.DataFrame
                covid : pd.DataFrame
                bulk : pd.DataFrame
                mopj : pd.DataFrame
        output:merge3 : pd.DataFrame
        description: 
    """
    #fred daily 전처리
    
    bulk= bulk.interpolate(method='cubic')
    bulk=bulk.fillna(method='bfill')
    bulk=bulk.fillna(method='ffill')
    #전체 파일 merge
    #PATCH : mergeDataFrameDP
    m = pd.merge(date, df, left_on='Date',right_on='Date', how='left')
    m41 = pd.merge(m, covid, left_on='Date',right_on='Date', how='left')
    merge = pd.merge(m41, bulk, left_on='Date',right_on='Date', how='left')
    merge3 = pd.merge(merge, mopj, left_on='Date',right_on='Date', how='left')
    merge3.drop('Date', axis=1, inplace = True)
    return merge3


def feature_selction_merge_for_scaling(date,df,covid,mopj):
    """
        input: datetime : pd.DataFrame
                df1 : pd.DataFrame
                df2 : pd.DataFrame
                df3 : pd.DataFrame
                df4 : pd.DataFrame
                covid : pd.DataFrame
                bulk : pd.DataFrame
                mopj : pd.DataFrame
        output:merge3 : pd.DataFrame
        description: 
    """
    #fred daily 전처리
    
    #전체 파일 merge
    #PATCH : mergeDataFrameDP
    m = pd.merge(date, df, left_on='Date',right_on='Date', how='left')
    m41 = pd.merge(m, covid, left_on='Date',right_on='Date', how='left')
    merge = pd.merge(m41, bulk, left_on='Date',right_on='Date', how='left')
    merge3 = pd.merge(merge, mopj, left_on='Date',right_on='Date', how='left')
    merge3.drop('Date', axis=1, inplace = True)
    return merge3

def feature_selection_train_test_split(df):
    """
        input:  df : pd.DataFrame
        output: X_train : pd.DataFrame
                X_test : pd.DataFrame
                y_train : pd.DataFrame
                y_test : pd.DataFrame
        description: 
    """   
 #   del df['Naphtha MOPJ','MOPJ_M_ti_MA5','MOPJ_M_ti_MA10','MOPJ_M_ti_MA20','MOPJ_M_ti_EMA5','MOPJ_M_ti_EMA10','MOPJ_M_ti_DIFF5','MOPJ_M_ti_DIFF10','MOPJ_M_ti_pct_chg5','MOPJ_M_ti_pct_chg10','MOPJ_M_ti_MACD10','MOPJ_M_ti_MACD20','MOPJ_M_ti_StochRSI10','MOPJ_M_ti_StochRSI20','MOPJ_M_ti_BBU10','MOPJ_M_ti_BBL10','MOPJ_M_ti_BBU20','MOPJ_M_ti_BBL20','MOPJ_M_ti_EnvU10','MOPJ_M_ti_EnvL10','MOPJ_M_ti_EnvU20','MOPJ_M_ti_EnvL20','MOPJ_M','MOPJ_M+1','MOPJ_M+2']
    X = df[df.columns.difference(['MOPJ'])]
    y = df[['MOPJ']]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2, shuffle = False)
   
    return X_train, X_test, y_train, y_test

def feature_selection_train_test_split_predfix(df, pred_size, target_var='MOPJ'):
    """
        input:  df : pd.DataFrame
        output: X_train : pd.DataFrame
                X_test : pd.DataFrame
                y_train : pd.DataFrame
                y_test : pd.DataFrame
        description: 
    """   
 #   del df['Naphtha MOPJ','MOPJ_M_ti_MA5','MOPJ_M_ti_MA10','MOPJ_M_ti_MA20','MOPJ_M_ti_EMA5','MOPJ_M_ti_EMA10','MOPJ_M_ti_DIFF5','MOPJ_M_ti_DIFF10','MOPJ_M_ti_pct_chg5','MOPJ_M_ti_pct_chg10','MOPJ_M_ti_MACD10','MOPJ_M_ti_MACD20','MOPJ_M_ti_StochRSI10','MOPJ_M_ti_StochRSI20','MOPJ_M_ti_BBU10','MOPJ_M_ti_BBL10','MOPJ_M_ti_BBU20','MOPJ_M_ti_BBL20','MOPJ_M_ti_EnvU10','MOPJ_M_ti_EnvL10','MOPJ_M_ti_EnvU20','MOPJ_M_ti_EnvL20','MOPJ_M','MOPJ_M+1','MOPJ_M+2']
    X = df[df.columns.difference([target_var])]
    y = df[[target_var]]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=len(X)-pred_size,
                                                        test_size=pred_size, shuffle = False)
   
    return X_train, X_test, y_train, y_test

def xgboost(df,max_depth,eta,num_rounds, X_train, y_train, X_test, y_test):
    """
        input:  df : pd.DataFrame
                maxp_depth : int (20)
                eta : float (0.2)
        output:xgb_result : pd.DataFrame
        description: 
    """   
    #학습 데이터 세트와 테스트 데이터를 DMatrix로 변환
    dtrain = xgb.DMatrix(data=X_train, label = y_train)
    dtest = xgb.DMatrix(data=X_test, label=y_test)
    params = {'max_depth' : max_depth,
              'eta' : eta,
              'lambda' : 2.0,
              'alpha' : 1.0,                            
              'eval_metric' : 'rmse',
              'early_stopping':20 }
    
    num_rounds = num_rounds
    # train 데이터 세트는 'train', evaluation(test) 데이터 세트는 'eval' 로 명기
    wlist = [(dtrain, 'train'), (dtest,'eval')]
    # 하이퍼 파라미터와 early stopping 파라미터를 train() 함수의 파라미터로 전달
    xgb_model = xgb.train(params = params, dtrain=dtrain, num_boost_round=num_rounds, evals=wlist)
    
    pred_probs = xgb_model.predict(dtest)
    
    #xgb importancce score 산출
    xgb_importance=xgb_model.get_score(fmap='',importance_type='gain')
    xgb_result=pd.DataFrame(list(xgb_importance.items()),columns=['feature', 'xgb_score'])
    return xgb_result

def lasso(X_train,y_train,alpha):
    """
        input:  X_train : pd.DataFrame
                y_train : pd.DataFrame
                alpha : float (0.01)
        output:lasso_result : pd.DataFrame
        description: 
    """   
    lasso=Lasso(alpha=alpha)
    lasso.fit(X_train,y_train)
    lasso_features=list(X_train.columns.values)
    fieldList = np.array(lasso_features).reshape(-1,1)
    coeffs = np.reshape(np.round(lasso.coef_,5),(-1,1))
    coeffs=np.concatenate((fieldList,coeffs),axis=1)
    coef_df=pd.DataFrame(coeffs,columns=['Field','Coeff'])
    lasso_result=coef_df[coef_df.Coeff != 0 ]
    return lasso_result

def corr(df, target_var):
    """
        input:  df : pd.DataFrame
        output:corr_result: pd.DataFrame
        description: 
    """   
    df_corr_new= pd.DataFrame()
    for col in df.columns:
        df_corr_new[col] = [df[col].corr(df[target_var])]
    corr_result=df_corr_new.T
    return corr_result

def ranksum(xgb_result,lasso_result,corr_result):
    """
        input:  xgb_result : pd.DataFrame
                lasso_result : pd.DataFrame
                corr_result : pd.DataFrame
        output:ranksum : pd.DataFrame
        description: 
    """
    #알고리즘별 result merge
    m1 = pd.merge(lasso_result, xgb_result, left_on='Field',right_on='feature', how='left')
    ranksum = pd.merge(m1, corr_result, left_on='Field',right_on='feature', how='left')
    #알고리즘별 ranking
    ranksum['lasso_ranking']=ranksum['Coeff'].rank(method='dense', ascending=False, na_option='bottom')
    ranksum['xgb_ranking']=ranksum['xgb_score'].rank(method='dense', ascending=False, na_option='bottom')
    ranksum['corr_ranking']=ranksum['0'].rank(method='dense', ascending=False, na_option='bottom')
    #ranksum
    ranksum['ranksum']=ranksum['lasso_ranking']+ranksum['xgb_ranking']+ranksum['corr_ranking']
    return ranksum


def split_df_by_date(df, date):

    """
        input:  df : pd.DataFrame
        output: X_train : pd.DataFrame
                X_test : pd.DataFrame
                y_train : pd.DataFrame
                y_test : pd.DataFrame
        description: 
    """   
    
    df_train = m2.loc[m2.Date<=date,:]
    df_test= m2.loc[m2.Date>date,:]
    
    df_train.drop('Date', axis = 1 , inplace =True)
    df_test.drop('Date', axis = 1 , inplace =True)
    
    return df_train, df_test

# def split_train_test(df, train_ratio):
#     df_train = m2.loc[m2.Date<=date,:]
#     df_test= m2.loc[m2.Date>date,:]

#     df_train.drop('Date', axis = 1 , inplace =True)
#     df_test.drop('Date', axis = 1 , inplace =True)

#     return df_train, df_test

def get_ti_val(df_org, df_ti):
    df_ti_col = pd.DataFrame(df_ti.columns.to_list()[1:], columns = ['full_name'])
    df_ti_col['org_name']= list(df_ti_col['full_name'].apply(lambda x : x.split('^')[0]))
    result = df_ti_col[df_ti_col['org_name'].isin(df_org.columns)]
    target_cols = list(result['full_name'])
    return df_ti.loc[:,target_cols]





################################################################################################################
# 2023-11-10
# ###############################################################################################################

def GetWeightScore_V2(df_input):
    res_rslt = pd.DataFrame()

    for i in range(len(df_input)):
        df_tmp = df_input.iloc[i:i+1]        

        if df_tmp['TYPE_p1_강약'].item()=='강선행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='강선행')]
            choices = [(3+df_tmp['fw_corr_p1_abs'].item())]

        elif df_tmp['TYPE_p1_강약'].item()=='강선행우세':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='강선행우세')]
            choices = [(1+df_tmp['fw_corr_p1_abs'].item())]

        elif df_tmp['TYPE_p1_강약'].item()=='선행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='선행')]
            choices = [(2+df_tmp['fw_corr_p1_abs'].item())]       

        elif df_tmp['TYPE_p1_강약'].item()=='선행우세':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='선행우세')]
            choices = [(0.5+df_tmp['fw_corr_p1_abs'].item())]    

        elif df_tmp['TYPE_p1_강약'].item()=='약선행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='약선행')]
            choices = [(1+df_tmp['fw_corr_p1_abs'].item())] 

        elif df_tmp['TYPE_p1_강약'].item()=='약선행우세':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='약선행우세')]
            choices = [(0+df_tmp['fw_corr_p1_abs'].item())]     

        elif df_tmp['TYPE_p1_강약'].item()=='강동행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='강동행')]
            choices = [(0+df_tmp['fw_corr_p1_abs'].item())]   

        elif df_tmp['TYPE_p1_강약'].item()=='동행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='동행')]
            choices = [(-0.5+df_tmp['fw_corr_p1_abs'].item())]

        elif df_tmp['TYPE_p1_강약'].item()=='약동행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='약동행')]
            choices = [(-1+df_tmp['fw_corr_p1_abs'].item())]

        elif df_tmp['TYPE_p1_강약'].item()=='강후행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='강후행')]
            choices = [-2]

        elif df_tmp['TYPE_p1_강약'].item()=='강후행우세':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='강후행우세')]
            choices = [-1]        

        elif df_tmp['TYPE_p1_강약'].item()=='후행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='후행')]
            choices = [-1.5]

        elif df_tmp['TYPE_p1_강약'].item()=='후행우세':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='후행우세')]
            choices = [-0.75]

        elif df_tmp['TYPE_p1_강약'].item()=='약후행':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='약후행')]
            choices = [-1]

        elif df_tmp['TYPE_p1_강약'].item()=='약후행우세':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='약후행우세')]
            choices = [-0.5]   

        elif df_tmp['TYPE_p1_강약'].item()=='유의하지않음':
            conditions = [(df_tmp['TYPE_p1_강약'].item()=='유의하지않음')]
            choices = [-2]

        df_tmp['TYPE_WEIGHT_p2'] = np.select(conditions, choices, default=0) 
        res_rslt = pd.concat([res_rslt, df_tmp], axis = 0)
    return res_rslt



##########################################################
# #### Pearson 함수 사용값에 대한 새로운 가중치 (신규)######
# 예측 시점과 선행 정도가 근접할 수록 높은 가중치가 부여됨 #
# 선행 정도와 예측 시점 일수(20, 80)의 차이를 정규분포에 ###
# 따라 가중치로 변환                                     ##
# #########################################################


def normpdf(x, mu, sigma):
    u = (x-mu)/abs(sigma)
    y = (1/(math.sqrt(2*np.pi)*abs(sigma)))*np.exp(-u*u/2)
    return y

def normcdf(x, mu, sigma):
    t = x-mu;
    y = 0.5*np.erfcc(-t/(sigma*math.sqrt(2.0)));
    if y>1.0:
        y = 1.0;
    return y

def normdist(x, mu, sigma, f=False):
    if f:
        y = normcdf(x,mu,sigma)
    else:
        y = normpdf(x,mu,sigma)
    return y


def GetScoreResult_V2(df_input, lead_w=1, coin_w=1, lag_w=1, lead_sub_w=0.3, shift=0):
    res_rslt = pd.DataFrame()

    for i in range(len(df_input)):
        df_tmp = df_input.iloc[i:i+1]

        if df_tmp['TYPE_p1_강약'].item()=='강선행':
            value = lead_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))

        elif df_tmp['TYPE_p1_강약'].item()=='강선행우세':
            value = lead_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))

        elif df_tmp['TYPE_p1_강약'].item()=='선행':
            value = lead_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))      

        elif df_tmp['TYPE_p1_강약'].item()=='선행우세':
            value = lead_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))   

        elif df_tmp['TYPE_p1_강약'].item()=='약선행':
            value = lead_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))

        elif df_tmp['TYPE_p1_강약'].item()=='약선행우세':
            value = lead_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))

        elif df_tmp['TYPE_p1_강약'].item()=='강동행':
            value = coin_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))  

        elif df_tmp['TYPE_p1_강약'].item()=='동행':
            value = coin_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))

        elif df_tmp['TYPE_p1_강약'].item()=='약동행':
            value = coin_w*(lead_sub_w+normdist(df_tmp['fw_lag_p1'].item(), shift,10))

        elif df_tmp['TYPE_p1_강약'].item()=='강후행':
            value = lag_w

        elif df_tmp['TYPE_p1_강약'].item()=='강후행우세':
            value = lag_w       

        elif df_tmp['TYPE_p1_강약'].item()=='후행':
            value = lag_w

        elif df_tmp['TYPE_p1_강약'].item()=='후행우세':
            value = lag_w

        elif df_tmp['TYPE_p1_강약'].item()=='약후행':
            value = lag_w

        elif df_tmp['TYPE_p1_강약'].item()=='약후행우세':
            value = lag_w   

        elif df_tmp['TYPE_p1_강약'].item()=='유의하지않음':
            value = lag_w

        df_tmp['TYPE_RSLT_p2'] = value*df_tmp['TYPE_WEIGHT_p2'].item()
        res_rslt = pd.concat([res_rslt, df_tmp], axis = 0)

    return res_rslt







def get_automl_ranksum(automl_df):
    
    temp_cal = automl_df.copy()

    ## Get value's Column name
    group_by_var = [x for x in temp_cal.columns if ('Coef' in x ) | ('Importance' in x)]
    rank_columns = [x.split('_')[0] + '_RANK' for x in group_by_var]

    ## Summarise automl result
    temp_cal = temp_cal.groupby('VAR_NAME')[group_by_var].mean().reset_index().copy()

    ## Get weight
    df_zero = (temp_cal == 0).mean().loc[group_by_var].reset_index()
    df_zero['Weight'] =(1-df_zero[0])/(1-df_zero[0]).sum()
    df_zero.columns = ['MODEL_TYPE', 'ZERO_RATE', 'WEIGHT']
    weight = df_zero.set_index('MODEL_TYPE').loc[group_by_var,'WEIGHT'].values

    ## remove zero
    #temp_cal = temp_cal.iloc[np.where((temp_cal[group_by_var] == 0).sum(axis =1) != 3)].reset_index(drop=True) ## 모두 0인애들 제거
    weight_rank_df = temp_cal[group_by_var].rank(ascending = True, method = 'min').copy()
    weight_rank_df.columns = rank_columns
    weight_rank_df['WT_RANKSUM'] = np.dot(weight_rank_df, weight)

    return_df = pd.concat([temp_cal, weight_rank_df], axis = 1)
    #drop_var_lst = automl_df[~automl_df['VAR_NAME'].isin(temp_cal['VAR_NAME'])]['VAR_NAME'].tolist()
    
    #return return_df, df_zero, drop_var_lst
    return return_df, df_zero



def calc_feature_importance(df, model_name, target_name, shift, today, path_save, train_rate, metric = 'MAPE', fold = 5):
    
    temp_df = df.copy()
    temp_df = temp_df.apply(lambda x: x.astype(float))
    
    # setup_regres
    setup_rslt = setup_regres(data = temp_df, target = target_name, fold_strategy = 'timeseries', n_jobs = None, data_split_shuffle = False, remove_perfect_collinearity = False, verbose = False, silent = True, train_size = train_rate, session_id = 1000)
    
    # col set
    col_wo_target = list(temp_df.columns)
    col_wo_target.remove(target_name)
    
    print('create '+model_name)
    mdl = create_model(model_name, fold=fold, verbose = False)
    print('tune '+model_name)
    tuned_mdl = tune_model(mdl, fold = fold, optimize = metric, verbose = False)
    
    if model_name == 'lasso':
        fi_name = 'Coef'
        fi = abs(tuned_mdl.coef_)

    elif model_name == 'et':
        fi_name = 'Importance'
        fi = tuned_mdl.feature_importances_
        fi = abs(fi)
        
    elif model_name == 'lightgbm':        
        fi_name = 'Importance'
        fi = tuned_mdl.booster_.feature_importance(importance_type='gain')
        fi = abs(fi)
    else:
        print('model name error')
   
    # Cal Feature_importance
    feature_importance = pd.DataFrame(np.array(col_wo_target),fi).reset_index().sort_values('index', ascending = False)
    feature_importance.reset_index(inplace = True, drop = True)
    feature_importance.columns = [model_name+'_'+fi_name, 'VAR_NAME']
    feature_importance = feature_importance.loc[:,['VAR_NAME', model_name+'_'+fi_name]]
    feature_importance[model_name+'_RANK'] = list(range(1, len(df.columns)))
    
    ## to_csv
    pd.DataFrame(np.array(col_wo_target)).to_csv(path_save+'columns_backup_'+model_name+'_'+str(shift)+'_'+today+'.csv')
    pd.DataFrame(fi).to_csv(path_save+'fi_backup_'+model_name+'_'+str(shift)+'_'+today+'.csv')
    feature_importance.to_csv(path_save+model_name+'_'+str(shift)+'_'+today+'.csv')    
    
    return feature_importance


def permutation_importance(model, X_val, y_val, metric, n_iterations=100):
    baseline_score = metric(model.predict(X_val), y_val)
    scores = np.zeros(X_val.shape[1])
    
    for i in range(n_iterations):
        print(f"start {i+1}th iteration")
        for j in range(X_val.shape[1]):
            X_permuted = X_val.copy()
            X_permuted.iloc[:, j] = np.random.permutation(X_val.iloc[:, j])
            permuted_score = metric(model.predict(X_permuted), y_val)
            scores[j] += permuted_score - baseline_score
    
    scores /= n_iterations
    scores /= baseline_score
    
    return scores
