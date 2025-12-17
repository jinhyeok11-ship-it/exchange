# -*- coding: utf-8 -*-
import sys
# sys.path.append('../../common')
# sys.path.append('../../drift/drift_packages')
sys.path.append('./src/common')
sys.path.append('./src/drift/drift_packages')

import pandas as pd
import numpy as np
import get_required_data as grd
import DBHelper_AC as dbh
from DriftCommon import GetPredData
from DriftCommon import DriftUtils as du
from datetime import datetime,timedelta
from scipy import stats
import ac_preprocess_util as ac
from tqdm.notebook import tqdm

from itertools import product

class DataDrift():
    
    def __init__(self,model,m_what,today_date,target_dest=1,df_cutoff_dest=1): ##CUTOFF 테이블에서 참조할VERSIOn 가져오는거 만들기
        self.model = model
        self.m_what = m_what
        
        if model == 'DPRO':
            model_name = 'PRO'
        else:
            model_name = model
        self.model_nm = ' '.join([model_name,self.m_what])
        self.today_date = today_date
        self.model_df = self.check_input_format()
        self.gpd = GetPredData(self.model,self.m_what)
        self.train_model_df , self.input_model_df = self.get_train_input_dfs()
        self.var_meta = dbh.select_data('VAR_META',1)
        self.target_dest = target_dest
        
    def get_variable_num_dict(self):
        '''
        Input:
        없음
        
        Ouput:
        사전에 정의된 모델 변수 개수 정보
        
        Process:
        -
        
        ** 이후 Model Input Data 양식이 변할 경우, 여기서 수정하면 됨
        '''
        
        variable_num_dict = {'M+1' : 70 ,'M+4' : 30}
        return variable_num_dict
    
    def get_input_range_dict(self):
        '''
        Input:
        없음
        
        Ouput:
        사전에 정의된 모델 예측 Seq. 길이
        
        Process:
        -
        
        ** 이후 Model 예측 Seq. 길이가 달라질 경우, 여기서 수정하면 됨
        '''
        
        input_range_dict = {'M+1' : 20 ,'M+4' : 80}
        return input_range_dict
        
    def get_train_date_rule(self):
        '''
        Input:
        없음
        
        Ouput:
        모델 별 재학습 규칙이 포함된 Dictionary
        
        Process:
        -
        '''
        
        train_rule_dict={
            'DLN':'FRIDAY',
            'DPRO':'NONE'
        }
        return train_rule_dict
    
    def get_last_friday(self):
        '''
        Input:
        없음
        
        Ouput:
        class 내 self 에 정의된 self.today_date로부터 마지막 금요일을 구함
        
        Process:
        'YYYY-MM_DD'의 형식으로 정의된 날짜 str
        '''
        
        today_date_datetime = pd.to_datetime(self.today_date)
        today_date_datetime_minus_5 = today_date_datetime - timedelta(days=6)
        days_5_date_range = pd.date_range(start=today_date_datetime_minus_5.date(),end=today_date_datetime.date(),freq='D')
        is_friday_bool = [i.weekday() == 4 for i in days_5_date_range]
        last_friday = str(days_5_date_range[is_friday_bool.index(True)].date())
        return last_friday
        
    def get_sql_table_column_names(self):
        '''
        Input:
        없음
        
        Ouput:
        사전에 정의된 DRIFT_PRDT_DETAIL 테이블 에 필요한 COLUMN 리스트
        
        Process:
        -
        '''
        
        col_names = ['VERSION', 'DATE', 'MODEL_NM', 'VAR_NM', 'INPUT_DT', 'TRAIN_IQR_3_LOWER',
                       'TRAIN_IQR_3_UPPER', 'TRAIN_MEAN', 'TRAIN_STD', 'TRAIN_Q1', 'TRAIN_Q2',
                       'TRAIN_Q3', 'INPUT_IQR_3_LOWER', 'INPUT_IQR_3_UPPER', 'DATA_DRIFT_COUNT',
                       'CORR_WITH_PRED', 'INPUT_OUTLIER_RATIO', 'INPUT_MODE_RATIO',
                       'DATA_DRIFT_YN', 'DATA_DRIFT_10DAYS', 'COMMENT', 'RANK_MNTR',
                       'RANK_MNTR_10DAYS', 'DATA_DRIFT_RANK_MNTR_10DAYS', 'SRC1', 'SRC2',
                       'VAR_DESC']
        return col_names
    
    def get_model_input(self):
        '''
        Input:
        없음
        
        Ouput:
        self 에 정의된 당일 날짜 (today_date) 와 모델 (m_what)에 맞는 model input dataframe
        
        Process:
        -
        '''
        return grd.get_model_input(self.today_date,self.m_what)
    
    def get_model_varnm(self):
        '''
        Input:
        없음
        
        Ouput:
        self 에 정의된 model input data의 column으로 이루어진 List
        
        Process:
        -
        '''
        model_input = self.model_df
        return list(model_input.columns)
    
    def get_var_source_info(self):
        '''
        Input:
        없음
        
        Ouput:
        self 에 정의된 VAR_META와 model input data column을 활용해 
        변수의 원변수 기준정보 (변수명, 변수 소스정보1, 소스정보2, 변수 설명, 변수 업데이트 주기)를 가지고 있는 DataFrame
        
        Process:
        1. VAR_META 데이터 불러오기
        2. Model Input Data Columns에서 원변수명으로 String 전처리(ac.get_org_var_name)
        3. 전처리된 변수 명 기준으로 VAR_META 필터링 후 데이터 결합 (전처리 이전 변수명과 연결)
        4. 전처리 이전 변수명 , 변수 기준정보로 이루어진 DataFrame Return. 
        
        '''
        
        var_meta = self.var_meta.copy(deep=True)
        model_varnm = self.get_model_varnm()
        model_orgvarnm_dict = {i:ac.get_org_var_name(i) for i in model_varnm}
        
        var_meta_model_subset = var_meta[var_meta['VAR_NAME'].isin(list(model_orgvarnm_dict.values()))]
        model_variable_table = pd.DataFrame(model_orgvarnm_dict,index=[0]).T.reset_index().rename(columns={'index':'VAR_NM',0:'VAR_NAME'})
        model_variable_table = model_variable_table.merge(var_meta_model_subset,how='left',left_on='VAR_NAME',right_on='VAR_NAME')
        
        return model_variable_table[['VAR_NM','SRC1','SRC2','VAR_DESC','FREQ']]

    
    def check_input_format(self):
        '''
        Input:
        없음
        
        Ouput:
        Date가 올바른 Format으로 적용된 Model Input Dataframe
        
        Process:
        1. self에 정의된 Model Input Data 불러오기
        2. Model Input Data의 Columns 중 $ 가 포함되지 않은 Column 탐색
        3. $가 포함되지 않은 Column이 없을 경우, Date가 올바르게 적용되어 있으므로 통과 
        3-a. $가 포함되지 않은 Column이 2개 이상일 경우, Date와 변수로 이루어질 데이터에 다른 변수명 Format이 있다는 의미 이므로 에러 발생
        3-b. $가 포함되지 않은 Column이 한개 일 경우, 임의로 2015년 1월 1일 부터 self에 정의된 today_date까지 주말을 제외한 Date List 생성 후 index로 적용함
        
        '''
        model_input_df = self.get_model_input()[0]
        today_date_cols = list(model_input_df.columns)
        today_date_cols_variables = [i for i in today_date_cols if '$' in i]
        today_date_cols_date = [i for i in today_date_cols if '$' not in i]
        
        date_range_dict = self.get_variable_num_dict()
        assert len(today_date_cols_variables) == date_range_dict[self.m_what] , 'Check Input Dataframe format'
        
        if len(today_date_cols_date) == 0:
            pass
        else:
            assert len(today_date_cols_date) ==1 , 'Check Input Dataframe format'
            try:
                to_datetime_input = pd.to_datetime(model_input_df[today_date_cols_date[0]].astype(str))
                model_input_df = model_input_df.set_index(today_date_cols_date[0])
            except:
                print('Date index column (Named Date or Unnamed :0 ) not in date format, index set manually')
                model_input_df = model_input_df.drop(today_date_cols_date[0],axis=1)
                
                date_range = pd.date_range(datetime(2015,1,1),pd.to_datetime(self.today_date))
                date_range_ls = [str(i.date()) for i in date_range if i.weekday() not in [5,6]]
                model_input_df['DATE'] = date_range_ls
                model_input_df=model_input_df.set_index('DATE')

        
        return model_input_df.loc[:self.today_date]
    
    def get_train_input_dfs(self):
        '''
        Input:
        없음
        
        Ouput:
        Model의 Train 부분으로 indexing된 Dataframe , Model의 Input(Input) 부분으로 indexing 된 DataFrame
        
        Process:
        1. self에 정의된 Model Input Data 불러오기
        2. Model Input Data의 Columns 중 $ 가 포함되지 않은 Column 탐색
        3. $가 포함되지 않은 Column이 없을 경우, Date가 올바르게 적용되어 있으므로 통과 
        3-a. $가 포함되지 않은 Column이 2개 이상일 경우, Date와 변수로 이루어질 데이터에 다른 변수명 Format이 있다는 의미 이므로 에러 발생
        3-b. $가 포함되지 않은 Column이 한개 일 경우, 임의로 2015년 1월 1일 부터 self에 정의된 today_date까지 주말을 제외한 Date List 생성 후 index로 적용함
        
        ** DLN의 경우 매주 금요일에 재학습되므로 가장 가까운 금요일 기준으로 train_model_df를 산정
        '''
        
        train_date_rule = self.get_train_date_rule()
        train_rule = train_date_rule[self.model]
        input_range_dict=self.get_input_range_dict()
        if train_rule == 'FRIDAY': #금요일 재학습인 경우 (DLN)
            last_friday_date_str = self.get_last_friday()
            train_model_df=self.model_df.drop_duplicates().loc[:last_friday_date_str]
            train_model_df = train_model_df.iloc[:-1 * input_range_dict[self.m_what]]
        else: #매일 재학습인 경우 (PRO)
            train_model_df = self.model_df.drop_duplicates().iloc[:-1 * input_range_dict[self.m_what]]
        
        input_model_df = self.model_df.drop_duplicates().iloc[-1 * input_range_dict[self.m_what]:]
        
        
        return train_model_df , input_model_df
    
    def get_iqr_cutoff(self,df:pd.DataFrame(),iqr = 1.5):
        '''
        Input:
        1. df : 변수1, 변수2... 의 수치형 값들로 이루어진 DataFrame
           --> Date(index)|v1|v2|...
        2. iqr : iqr 배수 기준치 (기본 1.5)
        
        Ouput:
        각 변수 별로 계산된 IQR 상위값 , 하위값 정보가 있는 DataFrame
        
        Process:
        1. df.describe로 각 변수의 3분위값, 1분위값 생성 후 Transpose(변수명이 Index가 됨)
        2. 각 변수(Index)의 IQR 상위값 (IQR_UPR) , IQR 하위값 (IQR_LWR)을 계산함
        '''
        
        df_describe_t = df.describe().T
        df_describe_t['IQR'] = df_describe_t['75%'] - df_describe_t['25%']
        df_describe_t['IQR_UPR'] = df_describe_t['75%'] + iqr * df_describe_t['IQR']
        df_describe_t['IQR_LWR'] = df_describe_t['25%'] - iqr * df_describe_t['IQR']
        return df_describe_t[['IQR_UPR','IQR_LWR']]

    def get_iqr_ratio(self,df:pd.DataFrame(),iqr_df:pd.DataFrame()):
        
        '''
        Input:
        1. df : 변수1, 변수2... 의 수치형 값들로 이루어진 DataFrame
           --> Date(index)|v1|v2|...
        2. iqr_df : IQR 상한, 하한의 수치형 값들로 이루어진 DataFrame
           --> VAR_NAME(index)|IQR_UPR|IQR_LWR
        
        Ouput:
        각 변수 별로 IQR 상한 초과 및 IQR 하한 미만 비율 정보가 있는 DataFrame
        
        Process:
        -
        '''
        
        df_t = df.T
        return df_t.apply(lambda x : np.mean((x>iqr_df.loc[x.name,'IQR_UPR'])|(x<iqr_df.loc[x.name,'IQR_LWR'])),axis=1)
    
    def get_iqr_count(self,df:pd.DataFrame(),iqr_df:pd.DataFrame()):
        '''
        Input:
        1. df : 변수1, 변수2... 의 수치형 값들로 이루어진 DataFrame
           --> Date(index)|v1|v2|...
        2. iqr_df : IQR 상한, 하한의 수치형 값들로 이루어진 DataFrame
           --> VAR_NAME(index)|IQR_UPR|IQR_LWR
        
        Ouput:
        각 변수 별로 IQR 상한 초과 및 IQR 하한 미만 개수 정보가 있는 DataFrame
        
        Process:
        -
        '''
        df_t = df.T
        return df_t.apply(lambda x : np.sum((x>iqr_df.loc[x.name,'IQR_UPR'])|(x<iqr_df.loc[x.name,'IQR_LWR'])),axis=1)

    def get_mode_ratio(self,df:pd.DataFrame()):
        '''
        Input:
        1. df : 변수1, 변수2... 의 수치형 값들로 이루어진 DataFrame
           --> Date(index)|v1|v2|...
        
        Ouput:
        각 변수 별로 중복값의 최대 개수 정보가 있는 DataFrame
        
        Process:
        -
        '''
        df_t = df.T
        return df_t.apply(lambda x: (x.value_counts().max()) /len(x) ,axis=1)

    def get_data_drift(self):
        '''
        Input:
        없음
        
        Ouput:
        아래 정보가 포함되어 있는 Dictionary
        1. Train Data로 계산된 IQR 상한/하한 값이 Input Data에 적용된 DATA_DRIFT_RESULT 결과
        2. Input Data로 계산된 IQR 상한/하한 값이 Input Data에 적용된 INPUT_OUTLIER_RESULT 결과
        3. Input Data로 계산된 최빈값이 적용된 INPUT_MODE_RESULT 결과
        
        Process:
        1. Train Model DataFrame / Input Model DataFrame 불러오기
        2. Train 기준 IQR, Input 기준 IQR , Input 기준 MODE(최빈값) 계산
        '''
        
        input_range_dict=self.get_input_range_dict()
        
        train_model_df = self.train_model_df
        input_model_df = self.input_model_df
        
        train_iqr_df = self.get_iqr_cutoff(train_model_df,3)
        input_iqr_df = self.get_iqr_cutoff(input_model_df,1.5)
        
        data_drift_result = self.get_iqr_count(input_model_df,train_iqr_df)
        input_outlier_result = self.get_iqr_ratio(input_model_df,input_iqr_df)
        input_mode_result = self.get_mode_ratio(input_model_df)
        
        result_dict={'DATA_DRIFT_RESULT':data_drift_result,'INPUT_OUTLIER_RESULT':input_outlier_result,'INPUT_MODE_RESULT':input_mode_result}
        return result_dict
    
    def get_pred_corr(self):
        '''
        Input:
        없음
        
        Ouput:
        Input DataFrame 내 변수들과 self에 저장된 today_date 기준 예측값간의 상관계수들로 이루어진 DataFrame
        
        Process:
        1. self 에 저장된 today_date 기준 예측 결과 추출 (pred_res)
        2. self 에 저장된 input_model_df의 변수 값들과 pred_res들값의 상관계수 계산후 반환
        
        '''
        
        today_date_datetime = pd.to_datetime(self.today_date)
        today_date_datetime_bef5days = today_date_datetime - timedelta(days=5)
        today_date_datetime_bef5days_str = str(today_date_datetime_bef5days.date())

        gpd = GetPredData(self.model,self.m_what,(today_date_datetime_bef5days_str,self.today_date))
        pred_res = gpd.strip_data(self.today_date,double=False).iloc[:,0].values
        
        input_model_df = self.input_model_df
        input_model_df_t = input_model_df.T
        return input_model_df_t.apply(lambda x: stats.pearsonr(x.values,pred_res)[0],axis=1)
    
    def format_comment(self,row):
        '''
        Input:
        FREQ , DATA_DRIFT_YN , INPUT_OUTLIER_RATIO , INPUT_MODE_RATIO 항목이 있는 row
        
        Output:
        주어진 조건에 따라 format된 string
        
        Process:
        1. 각 항목의 내용에 따라 string comment 생성 후 string join. 
        '''
        base_comment = ''
        if row['FREQ'] != 'D':
            return ''
        else:
            if row['DATA_DRIFT_YN'] == 1:
                data_drift_comment = 'Data Drift 발생'
            else:
                data_drift_comment = ''
            if row['INPUT_OUTLIER_RATIO'] >= 0.25:
                input_outlier_comment = ' , 투입 구간 내 이상치 비율 25% 이상 존재'
            else:
                input_outlier_comment = ''
            if row['INPUT_MODE_RATIO'] >= 0.75:
                input_mode_comment = ' , 투입 구간 내 최빈값 비율 75% 이상 존재'
            else:
                input_mode_comment = ''
                
            join_list = [base_comment,data_drift_comment,input_outlier_comment,input_mode_comment]
            return ' , '.join([i for i in join_list if i != ''])
        
    def format_rank_mntr(self,row):
        '''
        Input:
        CORR_WITH_PRED , COMMENT 항목이 있는 row
        
        Output:
        주어진 조건에 따라 format된 string
        
        Process:
        1. 각 항목의 내용에 따라 string comment 생성
        
        ** Used in the df.apply()row at get_formatted_drift function
        '''
        
        if (np.abs(row['CORR_WITH_PRED']) > 0.7 ) & (row['COMMENT'] != ''):
            rank_mntr = '상'
        elif row['COMMENT'] != '':
            rank_mntr ='중'
        else:
            rank_mntr ='하'
        return rank_mntr
                
    
    def get_formatted_drift(self,data_drift_cutoff=0.5):
        '''
        Input:
        data_drift_cutoff : Data Drift 여부 판단 기준치, 기본 0.5
        
        Output:
        변수 별 데이터 드리프트 결과가 포함된 DataFrame
        
        Process:
        1. VERSION (Data Drift version) , DATE , MODEL_NM , VAR_NM , INPUT_DT (Input 데이터 구간 string ,  YYYY-MM-DD ~ YYYY-MM-DD) 와 같은 기준정보 생성
        2. TRAIN , INPUT 구간에 대한 IQR 기준값을 계산 (TRAIN_IQR_CUTOFF,INPUT_IQR_CUTOFF)
        3. DATA_DRIFT_COUNT, INPUT_OUTLIER_RATIO, INPUT_MODE_RATIO 정보가 포함된 data_drift_result_dict 생성
        4. CORR_WITH_PRED (개별 변수와 예측 값의 상관계수)가 포함된 DataFame 생성
        5. VAR_META_INFO가 포함된 DataFame 생성
        
        6. 위 정보를 순차적으로 VAR_NM (변수명) 기준으로 merge
        
        ** 단일 하루에 대한 DRIFT 결과물
        '''
        
        VERSION = du.get_date_cutoff_version(self.today_date)
        DATE = self.today_date
        MODEL_NM = self.model_nm
        VAR_NM = self.get_model_varnm()
        INPUT_DT = ' ~ '.join([self.input_model_df.index[0] , self.input_model_df.index[-1]])
        
        TRAIN_IQR_CUTOFF = self.get_iqr_cutoff(self.train_model_df,3).reset_index().rename(columns={'index':'VAR_NM','IQR_LWR':'TRAIN_IQR_3_LOWER' , 'IQR_UPR':'TRAIN_IQR_3_UPPER'})        
        INPUT_IQR_CUTOFF = self.get_iqr_cutoff(self.input_model_df,3).reset_index().rename(columns={'index':'VAR_NM','IQR_LWR':'INPUT_IQR_3_LOWER' , 'IQR_UPR':'INPUT_IQR_3_UPPER'})
        
        data_drift_result_dict = self.get_data_drift()
        DATA_DRIFT_COUNT = data_drift_result_dict['DATA_DRIFT_RESULT'].to_frame(name='DATA_DRIFT_COUNT').reset_index().rename(columns={'index':'VAR_NM'})
        INPUT_OUTLIER_RATIO = data_drift_result_dict['INPUT_OUTLIER_RESULT'].to_frame(name='INPUT_OUTLIER_RATIO').reset_index().rename(columns={'index':'VAR_NM'})
        INPUT_MODE_RATIO = data_drift_result_dict['INPUT_MODE_RESULT'].to_frame(name='INPUT_MODE_RATIO').reset_index().rename(columns={'index':'VAR_NM'})
        
        CORR_WITH_PRED = self.get_pred_corr().to_frame(name='CORR_WITH_PRED').reset_index().rename(columns={'index':'VAR_NM'})
        
        VAR_META_INFO = self.get_var_source_info()
        
        
        result_df = pd.DataFrame()
        result_df['VERSION'] = [VERSION for i in VAR_NM]
        result_df['DATE']= [DATE for i in VAR_NM]
        result_df['MODEL_NM']= [MODEL_NM for i in VAR_NM]
        result_df['VAR_NM'] = VAR_NM
        result_df['INPUT_DT'] = [INPUT_DT for i in VAR_NM]
        result_df['TRAIN_MEAN'] = [0 for i in VAR_NM]
        result_df['TRAIN_STD'] = [0 for i in VAR_NM]
        result_df['TRAIN_Q1'] = [0 for i in VAR_NM]
        result_df['TRAIN_Q2'] = [0 for i in VAR_NM]
        result_df['TRAIN_Q3'] = [0 for i in VAR_NM]
        
        result_df = result_df.merge(TRAIN_IQR_CUTOFF,how='outer',left_on='VAR_NM',right_on='VAR_NM')
        result_df = result_df.merge(INPUT_IQR_CUTOFF,how='outer',left_on='VAR_NM',right_on='VAR_NM')
        result_df = result_df.merge(DATA_DRIFT_COUNT,how='outer',left_on='VAR_NM',right_on='VAR_NM')
        result_df = result_df.merge(INPUT_OUTLIER_RATIO,how='outer',left_on='VAR_NM',right_on='VAR_NM')
        result_df = result_df.merge(INPUT_MODE_RATIO,how='outer',left_on='VAR_NM',right_on='VAR_NM')
        result_df = result_df.merge(CORR_WITH_PRED,how='outer',left_on='VAR_NM',right_on='VAR_NM')
        result_df = result_df.merge(VAR_META_INFO,how='left',left_on='VAR_NM',right_on='VAR_NM')
        result_df['DATA_DRIFT_YN'] = np.where(result_df['DATA_DRIFT_COUNT'] / self.get_input_range_dict()[self.m_what]  >= data_drift_cutoff , 1 , 0 )
        
        
        result_df['COMMENT'] = result_df.apply(lambda x : self.format_comment(x),axis=1)
        result_df['RANK_MNTR'] = result_df.apply(lambda x: self.format_rank_mntr(x),axis=1)
        
        return result_df.drop('FREQ',axis=1)
    
    def post_process_data_drift(self):
        '''
        Input:
        없음
        
        Output:
        변수별 데이터 드리프트 결과에 변수별 이전 10일 내 드리프트 발생 횟수 합산인 DATA_DRIFT_10DAYS , RANK_MNTR_10DAYS 정보가 포함된 DataFrame
        
        Process:
        1. self.get_formatted_drift() 함수 실행으로 단일 하루의 Data Drift 결과 산출
        2. self에 저장된 today_date 기준 이전 9일치 Data Drift 결과물을 불러와 당일 Data Drift 결과물과 concat (총 10일)
        3. 변수별로 DATA_DRIFT_YN , RANK_MNTR_HIGH , DATA_DRIFT_RANK_MNTR_HIGH의 값을 합산해 최근 10일 내 Drift 발생 횟수 산출
        4. 위 정보를 당일 Data Drift 결과물과 merge
        
        ** 단일 하루에 대한 DRIFT 결과물 + 최근 10일 내 Drift 발생 횟수 합산
        '''
        
        single_day_drift = self.get_formatted_drift()
        
        days_1_before_str = str((pd.to_datetime(self.today_date) - timedelta(days=1)).date())
        days_20_before_str = str((pd.to_datetime(self.today_date) - timedelta(days=20)).date())
        drift_prdt_detail = dbh.select_data('DRIFT_PRDT_DETAIL',self.target_dest,between_field_nm='DATE', DATE_START = days_20_before_str, DATE_END = days_1_before_str)
    
        drift_prdt_detail_dates = sorted(list(drift_prdt_detail['DATE'].unique()))[-9:]
        drift_prdt_detail_subset=drift_prdt_detail[(drift_prdt_detail['MODEL_NM']==self.model_nm) & (drift_prdt_detail['DATE'].isin(drift_prdt_detail_dates))]
        drift_select_cols = drift_prdt_detail_subset[list(single_day_drift.columns)]
        drift_select_cols = pd.concat([drift_select_cols,single_day_drift],axis=0)
        
        drift_select_cols['RANK_MNTR_HIGH'] = np.where(drift_select_cols['RANK_MNTR']=='상',1,0)
        drift_select_cols['DATA_DRIFT_RANK_MNTR_HIGH'] = np.where((drift_select_cols['DATA_DRIFT_YN']==1)&(drift_select_cols['RANK_MNTR']=='상'),1,0)
        
        DATA_DRIFT_10DAYS = drift_select_cols.groupby('VAR_NM')['DATA_DRIFT_YN'].sum().to_frame(name='DATA_DRIFT_10DAYS').reset_index()
        RANK_MNTR_10DAYS = drift_select_cols.groupby('VAR_NM')['RANK_MNTR_HIGH'].sum().to_frame(name='RANK_MNTR_10DAYS').reset_index()
        DATA_DRIFT_RANK_MNTR_10DAYS = drift_select_cols.groupby('VAR_NM')['DATA_DRIFT_RANK_MNTR_HIGH'].sum().to_frame(name='DATA_DRIFT_RANK_MNTR_10DAYS').reset_index()
        
        single_day_drift = single_day_drift.merge(DATA_DRIFT_10DAYS,how='left',left_on='VAR_NM',right_on='VAR_NM')
        single_day_drift = single_day_drift.merge(RANK_MNTR_10DAYS,how='left',left_on='VAR_NM',right_on='VAR_NM')
        single_day_drift = single_day_drift.merge(DATA_DRIFT_RANK_MNTR_10DAYS,how='left',left_on='VAR_NM',right_on='VAR_NM')
        
        return single_day_drift[self.get_sql_table_column_names()] 
