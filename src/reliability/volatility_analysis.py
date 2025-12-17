'''
2024-10-15 업데이트

1. 모델-시장 불일치 & 상/중상 시 보조지표 1점 부여를 아래와 같이 변경
    --> 모델-시장 불일치 & 상/중상 => 10점
    --> 모델-시장 불일치 & 하 => 4점
    --> 임시보류 시그널은 이제 없음
    --> VolatilityAnalysis -> signal_criteria

            (변경전)
            if (model_vol != in_model_market_vol) & (target_vol_rate in ['a_HIGH','b_MID-HIGH']):
                if (model_vol==1) & (in_model_market_vol==0) & (target_vol_rate=='b_MID-HIGH'): #임시 보류 시그널
                    return 0
                else:
                    return 1
            else:
                return 0

            (변경후) (임시보류 제거)
            if (model_vol != in_model_market_vol) & (target_vol_rate in ['a_HIGH']):
                return 10
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['b_MID-HIGH']):
                return 10
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['c_MID-LOW']):
                return 4
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['d_LOW']):
                return 4
            else:
                return 0

'''
'''
2024-12-02 업데이트

1. 보류 시그널 케이스 다시 추가
    --> 보류케이스 재생성, 모델 변동, 시장 비변동 시 환율변동이 중,하 일 경우
    
            (변경전)
            if (model_vol != in_model_market_vol) & (target_vol_rate in ['a_HIGH']):
                return 10
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['b_MID-HIGH']):
                return 10
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['c_MID-LOW']):
                return 4
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['d_LOW']):
                return 4
            else:
                return 0
                
            (변경후)
            if (model_vol != in_model_market_vol) & (target_vol_rate in ['a_HIGH']):
                return 10
            elif (model_vol ==1) & (in_model_market_vol==0) & (target_vol_rate != 'a_HIGH'):
                #보류 시그널
                return 0
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['b_MID-HIGH']):
                return 10
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['c_MID-LOW']):
                return 4
            elif (model_vol != in_model_market_vol) & (target_vol_rate in ['d_LOW']):
                return 4
            else:
                return 0
        
'''


# -*- coding: utf-8 -*-
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime
from dateutil.relativedelta import relativedelta

## 환경변수 추가
import sys
sys.path.append('./src/common')
sys.path.append('./src/reliability')

import ac_preprocess_util as ac
import custom_utils as cu
import get_stats_result as gstats


class VolatilityAnalysis:
    '''
    변동성 분석을 진행하는 클래스
    '''
    
    def __init__():
        pass
    
    @staticmethod
    def signal_criteria(df_row:pd.DataFrame()):
        '''
        makes daily signal based on a single row of dataframe that has the required columns; MODEL_VOL, IN_MODEL_MARKET_VOL, TARGET_VOL_RATE
        환율-모델 변동 불일치 시 환율 변동 수준이 상/중상 일 경우 10점
        환율-모델 변동 불일치 시 환율 변동 수준이 중하/하 일 경우 4점
        환율-모델 변동 일치 시  0점
        
        Input
        df_row : MODEL_VOL, IN_MODEL_MARKET_VOL, TARGET_VOL_RATE 정보를 포함하는 pd.DataFrame
        
        Output
        환율-모델 변동 불일치 시 환율 변동 수준이 상/중상 일 경우 10점
        환율-모델 변동 불일치 시 환율 변동 수준이 중하/하 일 경우 4점
        환율-모델 변동 일치 시  0점
        '''
        model_vol=df_row.iloc[0]['MODEL_VOL']
        in_model_market_vol=df_row.iloc[0]['IN_MODEL_MARKET_VOL']
        target_vol_rate=df_row.iloc[0]['TARGET_VOL_RATE']

        if (model_vol != in_model_market_vol) & (target_vol_rate in ['a_HIGH']):
            return 10
        elif (model_vol ==1) & (in_model_market_vol==0) & (target_vol_rate != 'a_HIGH'):
            #보류 시그널
            return 0
        elif (model_vol != in_model_market_vol) & (target_vol_rate in ['b_MID-HIGH']):
            return 10
        elif (model_vol != in_model_market_vol) & (target_vol_rate in ['c_MID-LOW']):
            return 4
        elif (model_vol != in_model_market_vol) & (target_vol_rate in ['d_LOW']):
            return 4
        else:
            return 0
    
    def get_cv_df(self,df:pd.DataFrame(),column:str,cv_dates=20,shift=True):
        '''
        df 에서 주어진 column에 대해 20일치 변동성 (변동계수)를 계산하는 함수
        
        Input
        df : column이 포함된 데이터 테이블
        column : 변동성을 계산할 변수명 
        cv_dates : 변동성을 계산할 범위 (Default 20일)
        shift : 환율 데이터는 Bulk 데이터를 읽는 방식과 달라 추가함
        
        Output
        column_df : column의 변동계수 (coef_variance)정보가 포함된 데이터 테이블
        '''
        
        #cv_dates=self.cv_dates
        column_df=df[[column]]
        if shift==True:
            column_df['variable_shift']=column_df[column].shift(1)
        else:
            column_df['variable_shift']=column_df[column]
        
        column_df['rolling_mean']=column_df['variable_shift'].rolling(cv_dates).mean()
        column_df['rolling_std']=column_df['variable_shift'].rolling(cv_dates).std()
        column_df['coef_variance']=np.abs(column_df['rolling_std']/column_df['rolling_mean'])
        column_df=column_df.dropna()
        return column_df
    
    def get_target_reference_values(self,df:pd.DataFrame(),column='coef_variance'):
        '''
        Receives a dataframe and a column name for inputs, selects that column from the dataframe, 
        designates the last row to be the target value and the rest to be reference values. 
        After removing the outliers of the reference values, it calculates the top 5% reference value.
        Returns both target and refernce values
        
        df 내 column의 실행일자 변동성이 심한지 여부를 계산하기 위해 
        1) column의 실행일자 변동성
        2) Reference Value가 될 이전 변동성의 상위 5%가 되는 값 
        를 계산하는 함수
        
        Input
        df : column이 포함된 데이터 테이블
        column : 변동성이 심한지를 판단할 column 명 
        
        Output
        target_value : column의 실행일자 변동성
        reference_value : 이전 변동성의 상위 5%가 되는 값 
        
        '''
        #reference_column_df=df.iloc[:-1]
        target_value=df.iloc[-1][column]
        
        column_df_outliers_removed=gstats.remove_outliers_iqr(df[column])
        reference_value=np.percentile(column_df_outliers_removed.iloc[:-1],95)
        
        return target_value,reference_value

class ModelVolatilityAnalysis(VolatilityAnalysis):
    '''
    모델 변동분석에 사용되는 클래스
    '''
    
    def __init__(self,bulk_data,model_data,target_df,cluster_df,relative_months=36,cv_dates=20):
        self.today_date=bulk_data.index[-1]
        self.start_date=self.today_date-relativedelta(months=relative_months)
        self.bulk_data=bulk_data.loc[self.start_date:]
        self.target_df=target_df.loc[self.start_date:]
        self.cluster_df=cluster_df
        self.model_data_raw=model_data
        self.model_data_cols=self.get_model_cols()
        self.model_data=self.get_model_data()
        self.model_cluster_dict=self.get_model_cluster_dict(self.model_data_cols,self.cluster_df)
        self.cv_dates=cv_dates
    
        
    def get_model_cols(self):
        '''
        군집분석에 포함된 모델 변수들을 종합하는 코드
        --> 군집분석 실행 시, 뉴스 데이터 등 불필요한 변수들은 제거함
        --> 군집분석의 대상이 된 변수들 한정해서 보조지표 계산함
        
        Output : 군집분석에 사용된 모델 변수로 이루어진 List
        '''
        
        
        model_data_raw=self.model_data_raw
        cluster_df=self.cluster_df
        raw_col_names=list(set([j.split('^')[0] for j in list(model_data_raw.columns) if ('$' in j)])) #파생변수 생성 이전 변수 (M,Q변수 포함)
        raw_var_names=list(set([ac.get_org_var_name(i) for i in raw_col_names]))
        
        #cluster_col_subset=cluster_df[cluster_df['VAR_NAME'].isin(raw_var_names)]
        #wanted_col_names=cluster_col_subset['column_name'].to_list()
        
        cluster_col_subset=cluster_df[cluster_df['column_name'].isin(raw_col_names)]
        wanted_col_names=cluster_col_subset['column_name'].to_list()
        
        #return [c for c in raw_col_names if c in self.cluster_df['column_name']]
        return wanted_col_names
    
    def get_model_data(self):
        return self.bulk_data[self.model_data_cols]
    
    def get_model_cluster_dict(self,model_variable_list,cluster_df):
        '''
        군집별로 소속 변수들의 List가 담긴 Dictionary를 생성하는 함수
        
        Output :
        selected_cluster_variables_dict : 군집별로 소속 변수들의 List가 담긴 Dictionary
        '''
        
        selected_cluster_list=cluster_df[cluster_df['column_name'].isin(model_variable_list)]['cluster'].to_list()
        selected_cluster_variables_dict={v:list(cluster_df[cluster_df['cluster']==v]['column_name'].unique()) for v in selected_cluster_list}
        return selected_cluster_variables_dict

    
    def model_vol_analysis_concat(self):
        
        '''
        군집별로 소속 변수들의 변동성, 변수 중요도를 계산하는 함수 (model_vol_analysis_set 함수 사용)
        
        Output :
        high_variance_df_cluster_concat_date_df : 변수들의 군집/ 변동정보가 포함된 DataFrame
        '''        
        
        selected_cluster_variables_dict=self.model_cluster_dict
        
        high_variance_df_cluster_concat_dfs=[]
        for cluster in selected_cluster_variables_dict.keys():
            high_variance_df_cluster_concat_dfs.append(self.model_vol_analysis_set(cluster))
        high_variance_df_cluster_concat_date_df=pd.concat(high_variance_df_cluster_concat_dfs)
        high_variance_df_cluster_concat_date_df['date']=self.today_date
        
        return high_variance_df_cluster_concat_date_df

            
    def model_vol_analysis_set(self,cluster):
        
        '''
        주어진 군집에 대해 다음 기능을 수행
        
        1. 군집에 속하는 변수들로 이루어진 데이터 테이블 생성
        2. 생성된 테이블 표준화
        3. 군집의 종합 중요성을 계산하기 위해 테이블을 X, 타겟(환율)을 y로 하는 선형회귀모형의 R^2를 계산(cluster_loadings)
        4. 다음 기능을 변수별로 수행
            4-a. 변수의 변동계수로 이루어진 데이터 생성 (20일 Time-Window)
            4-b. 변동계수의 모델 실행일 기준 변동성, Reference(실행일 이전 기준 상위 5% 값) 변동성 산출
            4-c. 변수의 중요성을 계산하기 위해 변수와 타겟(환율)의 상관계수 산출(loadings)
            4-d. 에서 산출된 값을 DataFrame으로 정리 및 List에 적재
        5. 변수별 결과를 DataFrame으로 종합
        
        Output:
        변수별 변동성 판별 결과가 종합된 데이터 테이블
        
        * 위 분석은 변수의 전기간 (2015.1.1 ~) 에 대해 수행
        '''
        
        bulk_data=self.bulk_data
        selected_cluster_variables_dict=self.model_cluster_dict
        model_variable_list= self.model_data_cols
        target_df=self.target_df
        
        cluster_columns=selected_cluster_variables_dict[cluster]
        cluster_model_list=list(np.intersect1d(model_variable_list,cluster_columns))
        
        cluster_model_data=bulk_data[cluster_model_list]
        
        cluster_model_data_std = gstats.standardize_data(cluster_model_data)
        cluster_loadings = gstats.get_rsquared(cluster_model_data_std,target_df) #r_squared
        
        high_variance_dfs=[]
        
        for column in cluster_model_data.columns:
            column_df=self.get_cv_df(cluster_model_data,column,self.cv_dates)

            target_value,reference_value=self.get_target_reference_values(column_df,column='coef_variance')
            loading=np.abs(stats.pearsonr(cluster_model_data[column],target_df['USDKRW'])[0])
            
            
            high_variance_df=pd.DataFrame({'cluster':cluster,'column':column,'target_coef':target_value,\
                               'ref_value':reference_value,'high_variance':target_value>reference_value,\
                               'class':'model','loadings':loading,'cluster_loadings':cluster_loadings},index=[0])
            high_variance_dfs.append(high_variance_df)
            
        return pd.concat(high_variance_dfs)   

    

class MarketVolatilityAnalysis(VolatilityAnalysis):
    '''
    시장 변동분석에 사용되는 클래스
    '''
    
    def __init__(self,bulk_data,target_df,cluster_df,relative_months=36,cv_dates=20):
        self.today_date=bulk_data.index[-1]
        self.start_date=self.today_date-relativedelta(months=relative_months)
        self.bulk_data=bulk_data.loc[self.start_date:]
        self.target_df=target_df.loc[self.bulk_data.index]
        self.cluster_df=cluster_df
        self.cv_dates=cv_dates
        
    def market_vol_analysis_concat(self):
        '''
        군집별로 소속 변수들의 변동성, 변수 중요도를 계산하는 함수 (market_vol_analysis_set 함수 사용)
        
        Output :
        high_variance_df_cluster_concat_date_df : 변수들의 군집/ 변동정보가 포함된 DataFrame
        '''        
        
        
        high_variance_df_cluster_concat_dfs=[]
        
        for cluster in self.cluster_df['cluster'].unique():
            high_variance_df_cluster_concat_dfs.append(self.market_vol_analysis_set(cluster))
        
        high_variance_df_cluster_concat_date_df=pd.concat(high_variance_df_cluster_concat_dfs)
        high_variance_df_cluster_concat_date_df['date']=self.today_date
        
        return high_variance_df_cluster_concat_date_df
        
        
    def market_vol_analysis_set(self,cluster):
        '''
        주어진 군집에 대해 다음 기능을 수행
        
        1. 군집에 속하는 변수들로 이루어진 데이터 테이블 생성
        2. 생성된 테이블 표준화
        3. 생성된 테이블에 대한 주성분 분해를 통한 차원축소 데이터 테이블 생성      
        4. 군집의 종합 중요성을 계산하기 위해 테이블을 X, 타겟(환율)을 y로 하는 선형회귀모형의 R^2를 계산 (cluster_loadings)
        5. 다음 기능을 변수별로 수행
            5-a. 변수의 변동계수로 이루어진 데이터 생성 (20일 Time-Window)
            5-b. 변동계수의 모델 실행일 기준 변동성, Reference(실행일 이전 기준 상위 5% 값) 변동성 산출
            5-c. 변수의 중요성을 계산하기 위해 변수와 군집 차원축소 테이블의 loading값을 확인 (loadings)
            5-d. 에서 산출된 값을 DataFrame으로 정리 및 List에 적재
        5. 변수별 결과를 DataFrame으로 종합
        
        Output:
        변수별 변동성 판별 결과가 종합된 데이터 테이블
        
        * 위 분석은 변수의 전기간 (2015.1.1 ~) 에 대해 수행
        '''
        
        bulk_data=self.bulk_data
        target_df=self.target_df
        cluster_df=self.cluster_df
        
        cluster_columns=cluster_df[cluster_df['cluster']==cluster]['column_name'].to_list()
        cluster_bulk_data=bulk_data[cluster_columns]
        
        cluster_bulk_data_std = gstats.standardize_data(cluster_bulk_data)
        pca_cluster_bulk_data_std , pca_explained_variance_ratio = gstats.get_pca_transform_data(cluster_bulk_data_std)
        cluster_loadings = gstats.get_rsquared(pca_cluster_bulk_data_std,target_df) #r_squared
        
        high_variance_dfs=[]
        for column in pca_cluster_bulk_data_std.columns:
            column_df=self.get_cv_df(pca_cluster_bulk_data_std,column,self.cv_dates)
            target_value,reference_value=self.get_target_reference_values(column_df,column='coef_variance')
            loading=pca_explained_variance_ratio[list(pca_cluster_bulk_data_std.columns).index(column)]
            
            high_variance_df=pd.DataFrame({'cluster':cluster,'column':column,'target_coef':target_value,\
                               'ref_value':reference_value,'high_variance':target_value>reference_value,\
                               'class':'bulk','loadings':loading,'cluster_loadings':cluster_loadings},index=[0])
            high_variance_dfs.append(high_variance_df)
            
        return pd.concat(high_variance_dfs)


class TargetVolatilityAnalysis(VolatilityAnalysis):
    '''
    환율 변동분석에 사용되는 클래스
    '''
    
    def __init__(self,target_df,column_name='USDKRW',relative_months_t=1):
        self.relative_months_t=relative_months_t
        self.target_df=target_df
        self.cd_target_df=self.get_cv_df(self.target_df,column_name,shift=False)
        self.qcut_interval_dict=self.get_cd_cut()
    
    def get_cd_cut(self):
        '''
        환율변동정도를 상/중상/중하/하 로 구분할 때의 각 기준치를 계산하기 위해 사용하는 함수
        6개월 주기로 각 기준치가 업데이트되며, 예시는 아래와같음
        1. 2024년 6월 12일의 경우 : 2021년 1월 1일 ~ 2024년 1월 1일 (3년치) 데이터 기준
        2. 2024년 7월 1일의 경우 : 2021년 6월 30일 ~ 2024년 6월 30일 데이터 기준
        
        Process
        1. 환율의 변동계수로 이루어진 변동정보 데이터를 산출함
        2. 각 데이터의 일자당 지난 1개월의 변동의 평균을 구함
        3. 구해진 1개월 변동들의 평균과 표준편차를 활용해 난수 정규분포를 생성함
        4. 생성한 정규분포를 4등분해 각 경계선이 되는 값들을 구함
        
        Output:
        각 환율정도의 경계선이 되는 값이 포함된 Dictionary
        '''
        last_date=self.target_df.index[-1]
        last_date_year=last_date.year
        last_date_month=last_date.month
        
        relative_months_t=self.relative_months_t
        
        if last_date_month >= 7:
            date_end=datetime(last_date_year,7,1)
            date_start=date_end-relativedelta(years=3)
            #date_end=datetime(last_date_year,7,1)
        else:
            date_end=datetime(last_date_year,1,1)
            date_start=date_end-relativedelta(years=3)
            
        msg_text=f'Target Volatility Reference Date Range set for {date_start} to {date_end} for target_date {last_date}'
        print(cu.msg_wrapper(msg_text))
        
        target_df_dropna=self.cd_target_df
        target_cd_mean_ls=[]
        for idx, row in target_df_dropna.iterrows():

            reference_df=target_df_dropna.loc[idx-relativedelta(months=relative_months_t):idx]

            mean_cd=reference_df['coef_variance'].mean()
            target_cd_mean_ls.append(mean_cd)

        target_cd_mean_sr=pd.Series(target_cd_mean_ls,index=target_df_dropna.index).dropna().loc[date_start:date_end] 
        
        np.random.seed(0)
        n_qcuts=4
        norm_dist=np.random.normal(target_cd_mean_sr.mean(),target_cd_mean_sr.std(),1000)
        qcut_interval=sorted(pd.qcut(norm_dist,n_qcuts).unique())
        qcut_interval_dict={
        'a_HIGH':qcut_interval[2].right,
        'b_MID-HIGH':qcut_interval[1].right,
        'c_MID-LOW':qcut_interval[0].right}
        
        return qcut_interval_dict
            
    def return_cd_target_df(self):
        return self.cd_target_df
    
    def get_target_reference_cd_values(self):
        '''
        환율 정보의 변동 유무를 알기 위해 사용
        (get_target_reference_values 와 유사 --> 환율은 변동계수로 변환해서 사용)
        
        Outuput:
        tar_val : 실행일자의 환율 변동정보 
        ref_val : 실행일자 기준 과거의 환율 변동의 상위 5%값
        
        '''
        
        relative_months_t=self.relative_months_t
        idx=self.target_df.index[-1]
        
        target_df_dropna=self.cd_target_df
        coef_var_df=target_df_dropna.loc[idx-relativedelta(months=36):idx]
        reference_df=coef_var_df.iloc[:-1]
        
        ref_val=np.percentile(gstats.remove_outliers_iqr(reference_df['coef_variance']),95)
        tar_val=coef_var_df['coef_variance'].iloc[-1]
        return tar_val,ref_val
    
    def get_m1_average_cd_value(self):
        return np.mean(self.cd_target_df)
    
    def get_current_vol_status(self):
        '''
        현재 환율의 변동 정도를 알기 위해 사용
        
        Process:
        1. 환율의 20일 Time-Window로 구성된 환율변동정보 (변동계수 사용)을 생성
        2. 최근 한달간의 평균 환율변동정보 계산
        3. 환율 변동 유무를 판단하기 위한 상위 5% Reference Value 계산 (보조지표 모듈에서 미사용)
        4. 실행일자에 해당하는 환율변동정도의 각 기준값 조회
        5. 실행일자의 환율 변동 정도를 각 기준값과 비교해 판단함
        
        Outuput:
        tmp_row : 환율의 종합변동정도가 포함된 데이텉 테이블
        
        '''
        
        
        relative_months_t=self.relative_months_t
        idx=self.target_df.index[-1]
        target_df_dropna=self.cd_target_df
        
        reference_df_t=target_df_dropna.loc[idx-relativedelta(months=relative_months_t):idx]
        reference_cd_t=np.mean(reference_df_t['coef_variance'])
                                                                               
        target_cd,reference_cd=self.get_target_reference_cd_values()
        tmp_row=pd.DataFrame({'current_cd':target_cd},index=[idx])
        
        qcut_interval_dict=self.qcut_interval_dict
        if reference_cd_t>qcut_interval_dict['a_HIGH']:
            tmp_row['top95_cd']=reference_cd
            tmp_row['monthly_average_cd']=reference_cd_t
            tmp_row['volatile']='a_HIGH'
            tmp_row['current_volatile']=target_cd>reference_cd

        elif reference_cd_t>qcut_interval_dict['b_MID-HIGH']:
            tmp_row['top95_cd']=reference_cd
            tmp_row['monthly_average_cd']=reference_cd_t
            tmp_row['volatile']='b_MID-HIGH'
            tmp_row['current_volatile']=target_cd>reference_cd
 
        elif reference_cd_t>qcut_interval_dict['c_MID-LOW']:
            tmp_row['top95_cd']=reference_cd
            tmp_row['monthly_average_cd']=reference_cd_t
            tmp_row['volatile']='c_MID-LOW'
            tmp_row['current_volatile']=target_cd>reference_cd

        else:
            tmp_row['top95_cd']=reference_cd
            tmp_row['monthly_average_cd']=reference_cd_t
            tmp_row['volatile']='d_LOW'
            tmp_row['current_volatile']=target_cd>reference_cd
                                   
        return tmp_row
