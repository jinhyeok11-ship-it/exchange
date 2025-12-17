# -*- coding: utf-8 -*-
import sys
sys.path.append('../../common')
sys.path.append('../../drift/drift_packages')

import pandas as pd
import numpy as np
import DBHelper_AC as dbh
from datetime import datetime,timedelta
from itertools import product
from DriftCommon import DriftUtils as du

class PerfDrift():
    
    def __init__(self,model,m_what,today_date,objective,target_dest=1,df_cutoff_dest = 1):
        assert objective in ['drift','cutoff'], 'parameter "objective" must be either "drift" or "cutoff"'
        
        self.model = model
        self.m_what = m_what
        self.model_nm = self.get_model_nm()
        self.dest = target_dest
        self.df_cutoff_dest = df_cutoff_dest
        self.start_date = str(datetime(2020,7,1).date())
        self.today_date = today_date
        self.objective = objective
        
        self.target_df = self.preprocess_target()
        self.performance_df = self.preprocess_performance()
        self.cutoff_df = dbh.select_data('DRIFT_ALL_CUTOFF',self.df_cutoff_dest)
        
    def get_sql_table_column_names_DRIFT_PERF_SUMMARY(self):
        '''
        Input:
        없음
        
        Output:
        DRIFT_PERF_SUMMARY 테이블에 맞는 Column 명들로 이루어진 list
        
        Process:
        -
        '''
        
        col_names = ['VERSION','DATE', 'MODEL_NM', 'TARGET_DATE_FROM', 'TARGET_DATE_TO', 'TARGET_DOD_MA', 'TARGET_VOLA_YN', 'RMSE', 'PERF_YN_DAILY', 'RMSE_PER_CUTOFF']
        return col_names
        
    def get_model_nm(self):
        '''
        Input:
        없음
        
        Output:
        DPRO를 PRO로 변경 ,  그 외는 그대로인 string
        
        Process:
        -
        '''
        
        if self.model=='DPRO':
            model = 'PRO'
        else:
            model=self.model
        
        return ' '.join([model,self.m_what])
    
    def get_test_range_dict(self):
        '''
        Input:
        없음
        
        Ouput:
        사전에 정의된 모델 예측 Seq. 길이
        
        Process:
        -
        
        ** 이후 Model 예측 Seq. 길이가 달라질 경우, 여기서 수정하면 됨
        '''
        test_range_dict = {'M+1' : 20 ,'M+4' : 80}
        return test_range_dict
    
    def get_performance_drift_cutoff_dict(self):
        '''
        Input:
        없음
        
        Ouput:
        사전에 정의된 모델 성능 기준치 값이 포함된 Dictionary
        
        Process:
        -
        
        ** 이후 Model 성능 기준치값이 달라질 경우, 여기서 수정하면 됨
        
        ** 고정된 파라미터
        '''
        
        cutoff_preset = {'alpha' : 0.95 ,'quantile' : 0.75}
        return cutoff_preset
    
    def preprocess_target(self):
        '''
        Input:
        없음
        
        Ouput:
        필요에 맞게 format된 TARGET DataFrame 
        
        Process:
        -
        '''
        target = dbh.select_data('TARGET' , dest=self.dest)
        target=target.sort_values(["DATE",'UPDATE_DATE'])
        target=target.drop_duplicates(["DATE"], keep='last')
        target_df = target[['DATE', 'USDKRW']].rename(columns={'USDKRW':'TARGET'})
        return target_df
        
    def preprocess_performance(self):
        '''
        Input:
        없음
        
        Ouput:
        1. objective에 맞는 PERFORMANCE_TABLE 탐색 후 'DATE','MODEL_NM','TARGET_DATE_FROM', 'TARGET_DATE_TO', 'RMSE' Columns를 갖도록 formatting된 DataFrame
        1-a. objective가 cutoff 일 경우 전체
        1-b. objective가 cutoff 가 아닐경우 (drift) 실행 일자
        
        Process:
        -
        
        '''
        if self.objective == 'cutoff':
            performance_df = dbh.select_data('PERFORMANCE_TABLE',dest=self.dest)
        else:
#             days_20_before_str = str((pd.to_datetime(self.today_date)-timedelta(days=20)).date())
#             performance_df = dbh.select_data('PERFORMANCE_TABLE',dest=self.dest,between_field_nm='TARGET_DATE_TO', DATE_START = days_20_before_str, DATE_END = self.today_date)
            performance_df = dbh.select_data('PERFORMANCE_TABLE',dest=self.dest)
            performance_df = performance_df[performance_df['TARGET_DATE_FROM'] <= self.today_date]
            performance_df = performance_df[performance_df['TARGET_DATE_FROM'] == performance_df['TARGET_DATE_FROM'].max()]
            
            
        performance_df=performance_df.sort_values(['MODEL_NAME', 'PRED_DATE', 'UPDATE_DATE'])
        performance_df=performance_df.drop_duplicates(['MODEL_NAME', 'PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO'], keep='last')
        performance_df["DATE"]=performance_df["TARGET_DATE_FROM"]
        performance_df["MODEL_NM"]=performance_df['MODEL_NAME']+" "+performance_df['PRED_TARGET_POINT']
        performance_df['MODEL_NM']=performance_df['MODEL_NM'].str.replace('DPRO','PRO')
        return performance_df[['DATE','MODEL_NM','TARGET_DATE_FROM', 'TARGET_DATE_TO', 'RMSE']]    
        
    def get_df_perf_summary(self):
        '''
        Input:
        없음
        
        Ouput:
        계산된 self.performance_df 에 TARGET 변화율 정보가 포함된 DataFrame
        
        Process:
        1. Target DataFrame 및 기준일자 Performance Table 추출
        2. Target 일별 변화율 산출 및 예측 범위 (seq_len) 만큼의 평균 변화율 산출
        3. start_date (2020.07.01)부터 실행 일자까지의 데이터만 추출해 2. 결과물과 merge
        
        '''
        df_target = self.target_df
        seq_len = self.get_test_range_dict()[self.m_what]
        perf_df = self.performance_df
        mdl_nm = self.model_nm
        
        # 타겟 일별 변화율 구하기
        df_target['TARGET_D1_SHIFT'] = df_target['TARGET'].shift(1)
        df_target['TARGET_DOD'] = 100 * (df_target['TARGET'] - df_target['TARGET_D1_SHIFT'])/df_target['TARGET_D1_SHIFT']
        df_target['TARGET_DOD'] = df_target['TARGET_DOD'].fillna(0)

        # seq_len 만큼의 타겟 일별 변화율의 절대값 평균
        df_target['TARGET_DOD_MA'] = abs(df_target['TARGET_DOD']).rolling(seq_len).mean()
        df_target['TARGET_DOD_MA'] = df_target['TARGET_DOD_MA'].shift(-seq_len+1)

        df_target = df_target.drop(['TARGET', 'TARGET_D1_SHIFT', 'TARGET_DOD'], axis=1)
        
        # 필요 시점의 타겟 변동성만 추가
        df_performance = perf_df[(perf_df['DATE']>=self.start_date) & (perf_df['DATE']<=self.today_date)].reset_index(drop=True)
        df_performance = df_performance[df_performance['MODEL_NM']==mdl_nm].reset_index(drop=True)
        df_perf_summary = pd.merge(df_target, df_performance, how='inner', on='DATE') #원하는 행만 조인
        df_perf_summary = df_perf_summary[(df_perf_summary['DATE']>=self.start_date)&(df_perf_summary['DATE']<=self.today_date)].reset_index(drop=True)  
        
        return df_perf_summary
    
    def format_cutoff(self):
        '''
        Input:
        없음
        
        Output:
        'MODEL_NM', 'START_DT', 'END_DT', 'L1', 'L2', 'L3', 'INFO', 'CUTOFF' 정보가 포함된 DataFrame
        
        **모델별로 시작일자, 종료일자 기준 평균 일일변화율이 높은 경우의 RMSE 이상치 cutoff와 낮은 경우의 RMSE 이상치 cutoff 정보를 가지고 있는 DataFrame
        
        Process
        1. 모델 예측 Seq. , 시작 일자 ,  실행일자(종료일자) , Cutoff 저장 버젼 등의 정보 추출

        2. self.get_df_perf_summary() 실행 --> df_perf_summary 생성
        
        3. Target 변동률 상 유무 판별용 기준값(cutoff_alpha) , rmse 이상치 판별용 기준값 산출용 상수(cutoff_rmse_quantile) 호출
        
        4. df_perf_summary의  TARGET_VOLA_YN 기준 상위 cutoff_alpha 값(0.95) 보다 높을 경우 1 , 낮을 경우 0의 정보를 가진 TARGET_VOLA_YN column을 df_perf_summary에 추가
        
        5. 아래 값 산출
        5-a. target_vola_cutoff : Target  변동률 상 기준값 상수 (cutoff_alpha)
        5-b. target_drift_vola_cutoff : Target  변동률 상 기준값
        5-c. mdl_perf_drift_vola_y_cutoff: Target 변동률이 과거에 1 이었던 값 중 rmse의 상위 cutoff_rmse_quantile 에 해당하는 값
        5-d. mdl_perf_drift_vola_y_cutoff: Target 변동률이 과거에 0 이었던 값 중 rmse의 상위 cutoff_rmse_quantile 에 해당하는 값
        
        6. 결과 format 후 반환
        '''
        
        mdl_nm = self.model_nm
        start_dt = self.start_date
        end_dt = self.today_date
        save_version = du.get_date_save_version(self.df_cutoff_dest)
        
        df_perf_summary = self.get_df_perf_summary()
        
        cutoff_preset = self.get_performance_drift_cutoff_dict()
        cutoff_alpha = cutoff_preset['alpha'] #0.95
        cutoff_rmse_quantile = cutoff_preset['quantile'] #0.75
        
        target_volatility_upr = df_perf_summary['TARGET_DOD_MA'].quantile(cutoff_preset['alpha'])
        df_perf_summary['TARGET_VOLA_YN'] = np.where(df_perf_summary['TARGET_DOD_MA'] > target_volatility_upr , 1 , 0)
        perf_cutoff_vola_y_mdl = df_perf_summary[df_perf_summary['TARGET_VOLA_YN']==1]['RMSE'].quantile(cutoff_rmse_quantile)
        perf_cutoff_vola_n_mdl = df_perf_summary[df_perf_summary['TARGET_VOLA_YN']==0]['RMSE'].quantile(cutoff_rmse_quantile)
        
        target_vola_cutoff = [mdl_nm, start_dt, end_dt, 'TARGET_D', 'ALPHA', '', 'ALPHA', cutoff_alpha]
        target_drift_vola_cutoff = [mdl_nm, start_dt, end_dt, 'TARGET_D', 'A', ">=", '타겟 변동성 높음 CUT-OFF', target_volatility_upr]
        
        mdl_perf_drift_vola_y_cutoff = [mdl_nm, start_dt, end_dt, 'PERF_D', 'A', ">=", 'RMSE CUT-OFF(타겟 변동성=높음)', perf_cutoff_vola_y_mdl]
        mdl_perf_drift_vola_n_cutoff = [mdl_nm, start_dt, end_dt, 'PERF_D', 'B', ">=", 'RMSE CUT-OFF(타겟 변동성=낮음)', perf_cutoff_vola_n_mdl]
    
        cutoffs = [target_vola_cutoff, target_drift_vola_cutoff, mdl_perf_drift_vola_y_cutoff, mdl_perf_drift_vola_n_cutoff]
        cutoff_df = pd.DataFrame(cutoffs, columns=['MODEL_NM', 'START_DT', 'END_DT', 'L1', 'L2', 'L3', 'INFO', 'CUTOFF'])
        cutoff_df['MODEL_NM'] = cutoff_df['MODEL_NM'].str.replace('DPRO','PRO')
        cutoff_df.insert(loc=0,column='VERSION',value=save_version)
        return cutoff_df
    
    def get_perf_drift_cutoff(self):
        '''
        Input:
        없음
        
        Output:
        실행 일자 기준에 맞는 Performance Drift Cutoff 정보를 포함한 pd.Series
        
        Process
        -
        '''
        cutoff_df = self.cutoff_df
        wanted_version = du.get_date_cutoff_version(self.today_date,self.df_cutoff_dest)
            
        target_cutofff_df = cutoff_df[(cutoff_df['VERSION']== wanted_version) & (cutoff_df['MODEL_NM']==self.model_nm)]
        target_cutofff_df=target_cutofff_df[target_cutofff_df['L1'].isin(['TARGET_D','PERF_D'])]
        target_cutoff_sr=target_cutofff_df[['INFO','CUTOFF']].set_index('INFO').squeeze()
        
        return target_cutoff_sr
    
    def get_perf_drift_yn(self):
        '''
        Input:
        없음
        
        Output:
        self.get_df_perf_summary() 으로 생성된 perf_summary_df의 RMSE 값이 지정된 이상치 기준 초과 여부 정보가 포함된 DataFrame
        
        Process
        1. self.get_df_perf_summary() 실행 --> perf_summary_df 산출
        2. du.get_date_cutoff_version(self.today_date,self.df_cutoff_dest) 실행 --> 필요한 cutoff 일자 탐색
        3. self.get_perf_drift_cutoff() 실행 --> 타겟 변동성 높음 유무 기준 , RMSE의 타겟변동성 높음 유무 별 기준치 탐색
        4. perf_summary_df에 있는 RMSE 값을 TARGET_DOD_MA (타겟 변동성 높음 유무) 기준에 맞게 평가
        4-a. TARGET_VOLA_YN : 타겟 변동성이 높은지?
        4-b. PERF_YN_DAILY : 기준일 RMSE가 타겟 변동성이 높음 유무에 따른 RMSE보다 같거나 높은지?
        4-b. PERF_YN_DAILY : 기준일 RMSE가 타겟 변동성이 높음 유무에 따른 RMSE에 비해 몇배인지?
        5. DRIFT_PERF_SUMMARY에 맞게 DataFrame format 진행
        '''
        
        perf_summary_df = self.get_df_perf_summary()
        wanted_version = du.get_date_cutoff_version(self.today_date,self.df_cutoff_dest)
        
        perf_drift_cutoff = self.get_perf_drift_cutoff()
        alpha_upper = perf_drift_cutoff['타겟 변동성 높음 CUT-OFF']
        perf_d_cutoff_a = perf_drift_cutoff['RMSE CUT-OFF(타겟 변동성=높음)']
        perf_d_cutoff_b = perf_drift_cutoff['RMSE CUT-OFF(타겟 변동성=낮음)']
        
        TARGET_DOD_VOLATILE = perf_summary_df['TARGET_DOD_MA'] >= alpha_upper #bool
        
        perf_summary_df['TARGET_VOLA_YN'] = int(TARGET_DOD_VOLATILE)
        perf_summary_df['PERF_YN_DAILY'] = int(np.where(TARGET_DOD_VOLATILE,
                                                        perf_summary_df['RMSE'] >= perf_d_cutoff_a,
                                                        perf_summary_df['RMSE'] >= perf_d_cutoff_b))
        perf_summary_df['RMSE_PER_CUTOFF'] = np.where(TARGET_DOD_VOLATILE,
                                                      perf_summary_df['RMSE']/perf_d_cutoff_a,
                                                      perf_summary_df['RMSE']/perf_d_cutoff_b)
        
        drift_summary_col_names=self.get_sql_table_column_names_DRIFT_PERF_SUMMARY()
        perf_summary_df.insert(loc=0,column='VERSION',value=wanted_version)
        return perf_summary_df[drift_summary_col_names]
    
    def get_last_18_perf_drift_yn(self):
        '''
        Input:
        없음
        
        Output:
        최근 18일간의 DRIFT_PERF_SUMMARY 테이블 결과값 반환
        
        Process
        -
        '''
        
        today_date = self.today_date
        today_date_before_36 = pd.to_datetime(today_date) - timedelta(days=36)
        today_date_before_36_str=  str(today_date_before_36.date())
        past_perf_subset = dbh.select_data('DRIFT_PERF_SUMMARY',dest=self.dest,between_field_nm='TARGET_DATE_FROM', DATE_START = today_date_before_36_str, DATE_END = self.today_date)
        past_perf_subset = past_perf_subset[(past_perf_subset['TARGET_DATE_FROM'] != self.today_date) & (past_perf_subset['MODEL_NM']==self.model_nm)]
        return past_perf_subset.iloc[-18:]
    
    def get_perf_drift_detail(self):
        '''
        Input:
        없음
        
        Output:
        perf_drift_summary에 Performance Drift의 10일 지속 여부, 지속 현황의 정보가 포함된 DataFrame
        
        Process
        1. self.get_perf_drift_yn() 실행하여 실행일자 Performance Drift 결과 산출 --> perf_drift_summary
        2. self.get_last_18_perf_drift_yn() 실행하여 과거 18일의 DRIFT_PERF_SUMMARY 결과 호출 --> last_18_perf_drift_summary
        3. 일자별로 최근 10일 내 PERF_YN_DAILY 발생 비율 계산 --> PERF_YN_10DAYS , 10일 모두 발생할 경우 1
        4. Performance Drift 발생 현황 계산 (START & END) --> 함순 내 PERF_YN_GB 관련 코드 참조
        '''
        
        perf_drift_summary = self.get_perf_drift_yn()
        last_18_perf_drift_summary = self.get_last_18_perf_drift_yn()
        days_19_concat = pd.concat([last_18_perf_drift_summary,perf_drift_summary],axis=0).drop('UPDATE_DT',axis=1)
        
        days_19_concat['PERF_SUM_10DAYS'] = days_19_concat.rolling(10)['PERF_YN_DAILY'].sum()
        days_19_concat['PERF_YN_10DAYS'] = np.where(days_19_concat['PERF_SUM_10DAYS']==10,1,0)
       
        #days_19_concat['PERF_YN_10DAYS'][days_19_concat['PERF_SUM_10DAYS']==1] = 1 # Perf. Drift 발생 (성능악화구간)
        
        days_19_concat['PERF_YN_10DAYS_DIFF'] = days_19_concat['PERF_YN_10DAYS'].shift(1) - days_19_concat['PERF_YN_10DAYS']
        days_19_concat['PERF_YN_GB'] = ''
        days_19_concat['PERF_YN_GB'] = np.where((days_19_concat['PERF_YN_10DAYS']==1)&(days_19_concat['PERF_YN_10DAYS_DIFF']==-1),'START',days_19_concat['PERF_YN_GB'])
        days_19_concat['PERF_YN_GB'] = np.where((days_19_concat['PERF_YN_10DAYS']==0)&(days_19_concat['PERF_YN_10DAYS_DIFF']==1),'END',days_19_concat['PERF_YN_GB'])
        
        
        return days_19_concat.drop(['PERF_SUM_10DAYS', 'PERF_YN_10DAYS_DIFF'], axis=1).iloc[-1].to_frame().T.reset_index(drop=True)
    
    def get_sub_models_perf_drift_yn(self):
        '''
        Input:
        없음
        
        Output:
        DPRO. DLN 중 PERFORMANCE Drift 발생한 모델 이름이 포함된 list
        
        Process
        1. DLN, DPRO 별로 PerfDrift 모듈을 재실행하여 get_perf_drift_detail 내 PERF_YN_10DAYS를 확인해 1인 경우 list에 포함
        '''
        
        sub_model_list = ['DPRO','DLN']
        
        perf_drift_model_list=[]
        for sub_model in sub_model_list:
            sub_perf_drift = PerfDrift(model=sub_model,m_what=self.m_what,today_date=self.today_date,objective=self.objective)
            sub_perf_drift_detail = sub_perf_drift.get_perf_drift_detail()
            
            if sub_perf_drift_detail.iloc[0]['PERF_YN_10DAYS'] == 1:
                perf_drift_model_list.append(sub_perf_drift.get_model_nm())
                
        return perf_drift_model_list
    
    def get_perf_drift_detail_with_submodels(self):
        '''
        Input:
        없음
        
        Output:
        실행 모델의 PERF_YN_10DAYS가 1 인 경우 하위 모델 (DPRO,DLN)의 PERF_YN_10DAYS를 확인해 WARNING_MDL을 확인하여 반영한 DataFrame
        
        Process
        1. self.get_perf_drift_detail() 실행 --> DCMB / DENS (실행모델에 따라)의 Performance Drift 결과 산출 , perf_drift_detail 생성
        2. 하위 모델의 Performance Drift 평가 후 Performance Drift 10일 지속 (PERF_YN_10DAYS==1) 인 모델로 이루어진 string 생성 (WARNING_MDL)
        3. perf_drift_detail에 WARNING_MDL 결과 삽입
        
        * 앙상블 모델 (DCMB, DENS) 가 있을 때, 특이 조건은 아래와 같음
        a. 앙상블 모델은 Perf Drift가 일어나지 않았음에도 불구하고 하위모델에 Perf Drift가 있는 경우
        --> WARNING_MDL 또한 공란
        b. 앙상블 모델은 Perf Drift가 일어났으나 하위모델에 Perf Drift가 없는 경우
        --. WARNING_MDL에는 앙상블 모델명만 기재
        '''
        
        perf_drift_detail = self.get_perf_drift_detail()
        perf_drift_detail['WARNING_MDL'] = ','.join(self.get_sub_models_perf_drift_yn())
        
        if perf_drift_detail['PERF_YN_10DAYS'].values[0] == 0:
            perf_drift_detail['WARNING_MDL'] = ''
        elif (perf_drift_detail['PERF_YN_10DAYS'].values[0] == 1)&(perf_drift_detail['WARNING_MDL'].values[0] == ''):
            perf_drift_detail['WARNING_MDL'] = self.get_model_nm()
        else:
            pass
        return perf_drift_detail
