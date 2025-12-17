# -*- coding: utf-8 -*-
from datetime import date,datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
from statsmodels.tsa.stattools import adfuller,kpss
from sklearn.preprocessing import MinMaxScaler
from dateutil.relativedelta import relativedelta
import warnings
warnings.filterwarnings('ignore')

## 환경변수 추가
import sys
sys.path.append('./src/common')
sys.path.append('./src/reliability')

import ac_preprocess_util as ac
import DBHelper_AC as dbh

import get_required_data 
import get_stats_result as gstats
import custom_utils as cu


class GetData():
    '''
    * 보조지표 분석에 필요한 데이터 테이블을 읽어오는 클래스
    * 주로 get_required_data을 통해 파일을 읽어와 조건에 맞게 정제함
    '''
    def __init__(self,date=date.today()):
        '''
        Input
        date : 모델 실행 일자
        '''
        
        
        self.date=date
        self.date_str=str(date)
        
        self.vmt=dbh.select_data('VAR_META', dest=1)
        self.bulk_df=get_required_data.get_date_ver_bulk_file(self.date_str) 
        
        
        self.model_input_tu=self.get_model_input().loc[:self.bulk_df.index[-1]] #Bulk_df 기준으로 날짜 맞춤
        
        self.target_data=get_required_data.get_latest_target_usdkrw().loc[:self.date]
        
        
    def get_model_input(self):
        '''
        주어진 일자에 모델에 투입된 csv파일을 읽어오는 함수
        
        Output:
        주어진 일자에 맞게 formatting된 모델 투입 데이터 테이플 (pd.DataFrame)
        '''
        
        model_input_tu=get_required_data.get_model_input(self.date_str)[0]
        try:
            model_input_tu['Date']=pd.to_datetime(model_input_tu['Date'])
        except:
            model_input_tu=model_input_tu.iloc[:len(self.bulk_df.index)]
            
            model_input_tu['Date']=self.bulk_df.index #간혹 model_input csv에 Date가 없는 경우가 있음 -- 과거 데이터용
        return model_input_tu.set_index('Date').loc[:self.bulk_df.index[-1]]
    
    def return_target_df(self):
        return self.target_data
        
    def return_vmt(self):
        return self.vmt
    
    def return_bulk_df(self):
        return self.bulk_df
    
    def return_model_input_df(self):
        return self.model_input_tu
    
    def return_model_input_vars(self):
        return list(set([ac.get_org_var_name(i) for i in cols]))


class GetPreprocessedData(GetData):
    '''
    주어진 전처리가 완료된 데이터에서 
    1. 불필요한 변수 제거 (뉴스 변수)
    2. 종가가 있는 변수일 경우 종가 변수 사용
    3. 이상치 처리 (제거 및 대체)
    4. 비정상 시계열 변수 추출
    5. 데이터 표준화
    를 실행하는 클래스
    '''
    
    def __init__(self,date=date.today(),preprocess_months=12):
        '''
        Input
        date : 모델 실행 일자 
        preprocess_months : 데이터 테이블에서 전처리에 사용할 기간 (default : 12개월)
        '''
        
        
        msg_text=f'Data range set for recent {preprocess_months} months'
        print(cu.msg_wrapper(msg_text))
        super().__init__(date)
        
        start_date_value=self.date-relativedelta(months=12)
        self.input_df=self.bulk_df.loc[start_date_value:]
        
    def return_input_df(self):
        return self.input_df
    
    def get_daily_variables(self,df:pd.DataFrame()):
        '''
        Filters non-daily variables from the dataframe
        
        Args:
            pd.DataFrame() from bulk_data
        Returns:
            pd.DataFrame() with non-daily columns removed
            
        Input
        df : 전처리가 완료된 데이터 테이블
        
        Output
        aft_df : 수집 주기가 D가 아닌 변수가 제거된 전처리가 완료된 데이터 테이블
        
        '''
        vmt=self.vmt
        aft_df=df[[c for c in df.columns if ac.get_org_var_name(c) in list(vmt[vmt['FREQ']=='D']['VAR_NAME'])]]
        return aft_df
    
    def get_wanted_columns(self,bulk_data:pd.DataFrame()):
        
        '''
        Returns a bulk dataframe with the following conditions
        1. columns associated to news under the VAR META table are removed
        2. only close values are maintained when there are multiple column names with different pricing points
        
        Args:
            bulk_data (pd.Dataframe()) : The bulk data retrieved from the daily data collection done from the fx modeling part, 
            
        Returns:
            bulk_data (pd.Dataframe()) with News columns removed and 'close' pricing point columns maintained
            
        
        필요한 변수를 추출하는 함수
        *뉴스 관련 변수 제거
        *종가가 있는 변수일경우 종가만 가져옴
        
        Input
        bulk_data : 데이터테이블
        
        Process
        1. 뉴스 변수 제거함
        2. 종가가 있을 경우 종가 관련 변수만 가져옴
        3. 수집주기가 일별인 변수들만 가져옴
        
        Output
        위 과정이 완료된 pd.DataFrame 
        '''
        
        raw_data=bulk_data.iloc[:-1]
        vmt=self.vmt
        column_df=pd.DataFrame({'column_name':list(bulk_data.columns)})
        column_df['org_name']=[ac.get_org_var_name(c) for c in column_df['column_name']]

        select_col_dfs=[]
        for idx,row in column_df.groupby('org_name'):
            if idx in vmt['VAR_NAME'].values:
                if vmt[vmt['VAR_NAME']==idx]['CATEGORY_NAME'].iloc[0]=='뉴스':
                    continue
            else:
                continue
            if len(row.index)>1:
                if sum(['CLOSE' in i for i in row['column_name'].values])>0:
                    row=row[row['column_name'].str.contains('CLOSE')]
                else:
                    pass
            select_col_dfs.append(row)

        wanted_column_df=pd.concat(select_col_dfs)
        wanted_cols_df=self.get_daily_variables(raw_data[list(wanted_column_df['column_name'].values)])
        return wanted_cols_df.fillna(method='ffill')
    
    def get_replace_outlier_df(self,wanted_cols_df:pd.DataFrame()):
        '''
        IQR을 기반으로 이상치인 변수들을 np.nan으로 변환하는 함수
        
        Input
        wanted_cols_df : 데이터테이블
        
        Output
        rm_outlier_df : 변수별로 이상치가 np.nan으로 변환된 데이터 테이블
        '''
        
        
        rm_outlier_df=wanted_cols_df.copy(deep=True)
        for c in tqdm(rm_outlier_df.columns,desc='Removing outliers'):
            tmp_sr=rm_outlier_df[c]
            tmp_sr_filt=gstats.replace_outlier_iqr(tmp_sr)
            rm_outlier_df[c]=tmp_sr_filt.values
        return rm_outlier_df
    
    def get_remove_unique_df(self,rm_outlier_df:pd.DataFrame()):
        '''
        전체의 평균 최빈값보다 많은 최빈값을 가진 변수들을 제거하는 함수
        
        Input
        rm_outlier_df : 데이터테이블
        
        Output
        rm_outlier_df : 전체 변수들의 최빈값의 평균보다 많은 최빈값을 가진 변수들을 제거하는 함수
        '''
        
        
        unique_val_sr=pd.Series()
        for c in tqdm(rm_outlier_df.columns,desc='Filtering unique values'):
            unique_val=rm_outlier_df[c].nunique()
            unique_val_sr[c]=unique_val
        unique_val_sr=unique_val_sr[unique_val_sr>np.mean(unique_val_sr)] #평균 이하의 unique count 제거
        rm_outlier_df=rm_outlier_df[list(unique_val_sr.index)]
        return rm_outlier_df
    
    def get_non_stationary_list(self,wanted_cols_df:pd.DataFrame()):
        '''
        
        
        Input
        wanted_cols_df : 데이터테이블
        
        Process
        1. 변수별로 아래 항목을 실행
            1-a : adfuller 검정 실행 결과, 비정상 시계열로 검정된 변수들 이루어진 list 생성
            1-b : kpss 검정 실행 결과, 비정상 시ㅖ열로 검정된 변수들로 이루어진 list 생성
        2. 1-a 와 1-b 의 교집합인 변수 list 생성
        
        Output
        non_stationary_list : 비정상 시계열 변수 list
        '''
        
        adf_stationary=[]
        adf_non_stationary=[]

        for c in tqdm(wanted_cols_df.columns,desc='Conducting adfuller test'):
            tmp_array=wanted_cols_df[c].values
            test_result=gstats.adf_test(tmp_array)
            if test_result['p-value'] < 0.05:
                adf_stationary.append(c)
            else:
                adf_non_stationary.append(c)

        kpss_stationary=[]
        kpss_non_stationary=[]

        for c in tqdm(wanted_cols_df.columns,desc='Conducting kpss test'):
            tmp_array=wanted_cols_df[c].values
            if len(set(tmp_array)) ==1:
                continue
            test_result=gstats.kpss_test(tmp_array)
            if test_result['p-value'] < 0.05:
                kpss_non_stationary.append(c)
            else:
                kpss_stationary.append(c)

        non_stationary_list=list(np.intersect1d(adf_non_stationary,kpss_non_stationary))
        
        return non_stationary_list
    
    def return_preprocessed_data(self):
        '''
        필요 변수 추출 / 이상치 처리 / 비정상 시계열 변수 추출 / 최빈값이 과다한 변수 제거 를 수행하는 함수
        
        Input
        
        Process
        1. 필요 변수 추출
        2. 이상치 처리
        3. 비정상 시계열 변수 추출
        4. 최빈값의 수가 과다한 변수 제거
        
        Output
        unique_removed : 위 과정이 처리된 데이터 테이블
        '''
        
        
        wanted_columns_df=self.get_wanted_columns(self.input_df)

        outlier_removed=self.get_replace_outlier_df(wanted_columns_df)
        non_stationary_list=self.get_non_stationary_list(wanted_columns_df)
        
        outlier_non_stationary_df=outlier_removed[non_stationary_list].fillna(method='ffill').fillna(method='bfill')
        
        unique_removed=self.get_remove_unique_df(outlier_non_stationary_df)
        return unique_removed
    
    def return_std_preprocessed_data(self):
        
        '''
        전처리된 데이터 테이블을 표준화하는 함수
        
        Output 
        MinMax 정규화가 완료된 데이터 테이블
        
        '''
        #최종 output
        rm_outlier_df=self.return_preprocessed_data()
        scaler=MinMaxScaler()
        std_wanted_cols_df=pd.DataFrame(scaler.fit_transform(rm_outlier_df),index=rm_outlier_df.index,columns=rm_outlier_df.columns)
        return std_wanted_cols_df
