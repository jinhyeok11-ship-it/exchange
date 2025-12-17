# -*- coding: utf-8 -*-
import subprocess

def install(name):
    subprocess.call(['pip', 'install', name])

install('dtaidistance')

import sys
sys.path.append('../../common')
sys.path.append('../../drift/drift_packages')


import pandas as pd
from itertools import product
from datetime import datetime,timedelta
import numpy as np
from tqdm.notebook import tqdm
from dtaidistance import dtw

import warnings
warnings.filterwarnings('ignore')

import custom_utils as cu
from sklearn.preprocessing import StandardScaler
from DriftCommon import GetPredData
from DriftCommon import DriftUtils as du

import DBHelper_AC as dbh


class PredDrift():
    
    def __init__(self,model:str,m_what:str,today_date:str,objective:str,target_dest = 1,df_cutoff_dest=1):
        assert objective in ['drift','cutoff'], 'parameter "objective" must be either "drift" or "cutoff"'
        self.cutoff_start_date = '2020-07-01'
        self.model=model
        self.m_what=m_what
        self.model_nm=self.get_model_nm()
        self.objective=objective
        self.today_date=today_date
        self.scaler=StandardScaler()
        self.gpd = self.set_gpd()
        self.target_dest = target_dest
        self.df_cutoff_dest = df_cutoff_dest
        self.cutoff_df = dbh.select_data('DRIFT_ALL_CUTOFF',self.df_cutoff_dest)
        '''
        initial은 맨 처음 2020~ 2023년치 데이터 적재할 때 사용하는 코드로, 이때는 일괄적으로 cutoff랑 대조시키기 때문에 인스턴스 생성 당 cutoff를 읽어올 필요가 없음 (시간 늘어남)
        
        이긴한데 그냥 편의상 나중에 빼는 것도 낫뱃
        '''
        
    def get_model_nm(self):
        '''
        Input:
        없음
        
        Output:
        모델명과 예측범위가 합쳐진 string
        
        Process:
        -
        '''
        
        if self.model=='DPRO':
            model = 'PRO'
        else:
            model=self.model
        
        return ' '.join([model,self.m_what])
            
    def set_gpd(self):
        '''
        Input:
        없음
        
        Output:
        1. objective가 cutoff 산출일 경우 전기간의 prediction 결과가 로드된 GetPredData 인스턴스
        2. objective가 dirft 산출일 경우 최근 5일간의 prediction 결과가 로드된 GetPredData 인스턴스
        
        Process:
        -
        '''
        
        
        if self.objective == 'cutoff':
            date_range=(self.cutoff_start_date,self.today_date)
        elif self.objective == 'drift':
            start_date=str((pd.to_datetime(self.today_date) - timedelta(days=5)).date())
            date_range=(start_date,self.today_date)
        else:
            raise Exception('Check objective type ; choose between cutoff or drift')
        return GetPredData(self.model,self.m_what,date_range)
    
    def get_compare_pred_stats(self,x,df,apply_type): 
        '''
        Input:
        1. x : 당일 예측 값
        2. df : 이전 예측값 정보가 있는 DataFrame
        3. apply_type : 분석 종류 (분산차를 계산하는 VAR_DIFF , 시계열 유사도를 보는 DTW)
        
        Output:
        apply_type에 맞는 산출값
        
        Process:
        1. date 정합성 확인
        2. apply_type에 맞는 값 산출
        2-a. VAR_DIFF 일 경우 각각 분산차의 절댓값
        2-b. DTW 일 경우 (1)실행일 예측값 (2)실행일 전날 예측값 표준화 후 거리 계산
        
        ** (2)실행일 전날 예측값의 경우 실행일 예측값과 시작일자를 맞추기 위해 Seq. 내 두번째 값부터 사용함 (M+1의 경우 총 19개)
        '''
        date=x.name
        if date == df.index[0]:
            return np.nan
        else:
            t_1=df.loc[:date].iloc[-2] #당일 이전 값 추출
            v0=t_1.values[1:]
            v1=x.values
            if apply_type == 'VAR_DIFF':
                return abs(np.var(v1) - np.var(v0))            
            elif apply_type == 'DTW':                
                scaled_v0=self.scaler.fit_transform(v0.reshape(-1,1)).reshape(1,-1)[0]
                scaled_v1=self.scaler.fit_transform(v1.reshape(-1,1)).reshape(1,-1)[0]
                return dtw.distance(scaled_v1,scaled_v0)
            else:
                return 'CHECK APPLY TYPE'   
            
    def return_pivot_data(self):
        '''
        Input:
        없음
        
        Output:
        아래와 같이 format 된 예측값 DataFrame
        
        예측일(index)|예측일 +0|예측일 +1|예측일 +3 ...
        
        Process:
        -
        '''
        df=self.gpd.pivot_data()
        return df
    
    def get_pred_drift(self):
        '''
        Input:
        없음
        
        Output:
        당일의 'MDD','VAR_DIFF','PCT_ABS_MAX','DTW' 값들이 계산된 DataFrame
        
        Process:
        self.get_pred_stats() 에서 반환된 데이터프레임의 마지막 행 추출
        '''
        pivot_data_stats=self.get_pred_stats().iloc[-1:]
        return pivot_data_stats
    
    def get_pred_stats(self):
        '''
        Input:
        없음
        
        Output:
        1. objective에 맞는 기간의 예측결과로 계산된 'MDD','VAR_DIFF','PCT_ABS_MAX','DTW' 값이 포함된 DataFrame
        
        Process:
        1. 예측일(index)|예측일 +0|예측일 +1|예측일 +3 ... 와 같이 format 된 DataFrame 추출
        2. MDD 산출 : (Seq. 내 최댓값 - Seq. 내 최솟값) / (Seq. 내 최댓값) 의 절댓값을 행별(예측 일자별)로 산출
        3. VAR_DIFF 산출 : 행별로 apply_type가 'VAR_DIFF' 인 get_compare_pred_stats 적용
        4. PCT_ABS_MAX 산출 : 일별 변화율의 절댓값의 최대값 산출
        5. DTW 산출 : 행별로 apply_type가 'DTW' 인 get_compare_pred_stats 적용
        
        '''
        
        pivot_data_raw=self.gpd.pivot_data()
        pivot_data_clean=pivot_data_raw.apply(lambda x: x.dropna().reset_index(drop=True),axis=1)
        pivot_data_stats=pivot_data_clean.copy(deep=True)

        pivot_data_stats['MDD']=pivot_data_clean.apply(lambda x: (x.max() - x.min())/x.max(),axis=1)
        pivot_data_stats['VAR_DIFF']=pivot_data_clean.apply(lambda x: self.get_compare_pred_stats(x,pivot_data_clean,'VAR_DIFF'),axis=1)
        pivot_data_stats['PCT_ABS_MAX']=pivot_data_clean.apply(lambda x: abs(((x-x.shift(1))/x.shift(1)).dropna()).max(),axis=1)
        pivot_data_stats['DTW']=pivot_data_clean.apply(lambda x: self.get_compare_pred_stats(x,pivot_data_clean,'DTW'),axis=1)
        pivot_data_stats=pivot_data_stats[['MDD','VAR_DIFF','PCT_ABS_MAX','DTW']].dropna()
        
        return pivot_data_stats
    
    def get_cutoff(self):
        '''
        Input:
        없음
        
        Output:
        각 Prediction Data 지표 기준 Cutoff 값이 계산된 DataFrame
        
        Process:
        1. 주어진 조건에 따른 Prediction Data 지표 산출 (MDD, VAR_DIFF, PCT_ABS_MAX , DTW)
        2. 값들에 대해 루트 값 전처리 진행
        3. 진행된 값들에 대한 IQR 상한 및 하한 값 산출 (하한은 IQR 비율 1.5, 상한은 3)
        4. 계산된 IQR 상한 및 하한값에 대해 제곱 변환
        5. CUTOFF정보가 포함된 DataFrame 반환
        '''
        
        pivot_data_stats=self.get_pred_stats()
        pivot_data_stats_transformed=np.sqrt(pivot_data_stats)
        
        transformed_stats=pivot_data_stats_transformed.describe().T
        transformed_stats['IQR']= transformed_stats['75%'] - transformed_stats['25%']
        transformed_stats['IQR_UPPER_15']=transformed_stats['75%'] + 1.5 * transformed_stats['IQR']
        transformed_stats['IQR_UPPER_30']=transformed_stats['75%'] + 3 * transformed_stats['IQR']
        transformed_stats['IQR_UPPER_15_REVOKED'] = transformed_stats['IQR_UPPER_15'] ** 2
        transformed_stats['IQR_UPPER_30_REVOKED'] = transformed_stats['IQR_UPPER_30'] ** 2
        list_30_iqr = ['VAR_DIFF']
        transformed_stats['CUTOFF'] = np.where([i in list_30_iqr for i in transformed_stats.index],transformed_stats['IQR_UPPER_30_REVOKED'],transformed_stats['IQR_UPPER_15_REVOKED'])
        
        return transformed_stats[['CUTOFF']]
    
    def format_cutoff(self):
        '''
        Input:
        없음
        
        Output:
        DRIFT_ALL_CUTOFF 테이블에 맞게 Format된 DataFrame
        
        Process:
        1. 기존 DRIFT_ALL_CUTOFF 참조, 저장될 cutoff_version 산출
        2. cutoff 값 산출
        3. DRIFT_ALL_CUTOFF 테이블에 맞게 cutoff DataFrame Format
        4. version 삽입
        '''
        
        cutoff_version =du.get_date_save_version(self.df_cutoff_dest)
        
        cutoff_df=self.get_cutoff().reset_index()
        
        cutoff_df=cutoff_df.rename(columns={'index':'INFO'})    
        cutoff_df['MODEL_NM'] = self.model_nm
        cutoff_df['START_DT'] = self.cutoff_start_date
        cutoff_df['END_DT'] = self.today_date
        cutoff_df['L1'] = 'PRED_D'
        cutoff_df['L2'] = np.select([cutoff_df['INFO']=='MDD',
                                     cutoff_df['INFO']=='VAR_DIFF',
                                     cutoff_df['INFO']=='PCT_ABS_MAX',
                                     cutoff_df['INFO']=='DTW'],['A','B','C','D'])
        cutoff_df['L3'] = '>'
        cutoff_df = cutoff_df[['MODEL_NM','START_DT','END_DT','L1','L2','L3','INFO','CUTOFF']]
        cutoff_df['MODEL_NM'] = cutoff_df['MODEL_NM'].str.replace('DPRO','PRO')
        cutoff_df.insert(loc=0,column='VERSION',value=cutoff_version)
        
        return cutoff_df
    
    def format_drift(self):
        '''
        Input:
        없음
        
        Output:
        DATE, MODEL_NM format이 알맞게 적용된 DataFrame.
        
        Process:
        -
        
        ** MODEL_NM은 실행시 적용한대로 저장되고 , DATE 는 YYYY-MM-DD로 변환
        '''
        pred_drift_df = self.get_pred_drift()
        pred_drift_df_cols=list(pred_drift_df.columns)
        pred_drift_df['MODEL_NM'] = self.model_nm
        
        pred_drift_df = pred_drift_df.reset_index().rename(columns={'PRED_DATE':'DATE'})
        pred_drift_df['DATE'] = [str(i.date()) for i in pred_drift_df['DATE']]
        return pred_drift_df[['DATE','MODEL_NM'] + pred_drift_df_cols]
    
    def get_pred_drift_cutoff(self):
        '''
        Input:
        없음
        
        Output:
        실행 일자 기준의 Prediction Drift cutoff 결과가 포함된 pd.Series
        
        Process:
        -
        '''
        
        cutoff_df = self.cutoff_df
        wanted_version = du.get_date_cutoff_version(self.today_date,self.df_cutoff_dest)
            
        target_cutofff_df = cutoff_df[(cutoff_df['VERSION']== wanted_version) & (cutoff_df['MODEL_NM']==self.model_nm)]
        target_cutofff_df=target_cutofff_df[target_cutofff_df['L1']=='PRED_D']
        target_cutoff_sr=target_cutofff_df[['INFO','CUTOFF']].set_index('INFO').squeeze()
        
        return target_cutoff_sr
    
    def post_process_prdt_drift(self):
        '''
        Input:
        없음
        
        Output:
        1. 당일 Prediction Drift 산출 결과와 10일간 Prediction Drift 발생 횟수 총합이 포함된 DataFrame
        
        Process
        1. 실행일자 기준 Prediction Drift 결과 (MDD, VAR_DIFF, PCT_ABS_MAX , DTW 등) 산출 --> self.get_pred_drift()
        2. MODEL_NM , DATE 와 같은 기준정보 삽입
        3. 실행일자 기준 Prediction Drift Cutoff 추출
        4. Prediction Drift 별로 각 Cutoff 넘는지 여부 확인 (넘을 경우 1) ,  하나라도 넘을 경우 Prediction Drift 발생, PRED_YN_DAILY=1
        5. 과거 9일의 Prediction Drift 결과 추출 및 당일 결과와 concat (총 10일)
        6. 총 10일간 PRED_YN_DAILY개수를 합산해 5 이상일 경우, PRED_YN_10DAYS_YN = 1
        7. 기타 테이블 구성 요건에 맞게 DataFrame 업데이트 (안쓰이는 Column, DPRO 이름 정정, Version 삽입)
        
        
        '''
        
        pred_drift_res = self.get_pred_drift()
        pred_drift_res.insert(loc=0,column='MODEL_NM',value=self.model_nm)
        pred_drift_res.insert(loc=0,column='DATE',value=self.today_date)
        #pred_drift_res.insert(loc=0,column='VERSION',value=self.cutoff_max_version)
        pred_drift_res=pred_drift_res.reset_index(drop=True)
        
        '''
        Get Target Cutoffs
        '''

        target_cutoff_sr =self.get_pred_drift_cutoff()
        
        '''
        Evaluate values
        '''
        for cutoff_index in target_cutoff_sr.index:
            pred_drift_res[cutoff_index+'_YN'] =  int(pred_drift_res[cutoff_index].iloc[0] > target_cutoff_sr.loc[cutoff_index])
            
        '''
        Get PRED_YN_DAILY ; If one of the four values exceeds respective cutoffs, 1 else 0
        '''
        drift_sum = pred_drift_res[[c for c in pred_drift_res.columns if '_YN' in c]].sum(axis=1).iloc[0]
        pred_drift_res['PRED_YN_DAILY'] = np.minimum(drift_sum,1)
        
        '''
        Evaluate past 10 days
        '''
        days_20_before_str = str((pd.to_datetime(self.today_date)-timedelta(days=20)).date())
        past_pred_drift_df=dbh.select_data('DRIFT_PRDT_SUMMARY',self.target_dest,between_field_nm='DATE', DATE_START = days_20_before_str, DATE_END = self.today_date)
        past_pred_drift_df_subset=past_pred_drift_df[past_pred_drift_df['MODEL_NM'] == self.model_nm].tail(9)
        pred_yn_10_days = past_pred_drift_df_subset.sum().loc['PRED_YN_DAILY'] + pred_drift_res.iloc[0]['PRED_YN_DAILY']
        pred_drift_res['PRED_YN_10DAYS'] = pred_yn_10_days
        pred_drift_res['PRED_YN_10DAYS_YN'] = np.where(pred_yn_10_days>=5,1,0)
        
        '''
        Fill unused columns
        '''
        pred_drift_res['DATA_DRIFT_COUNT'] =0
        pred_drift_res['DATA_YN'] =0
        
        '''
        Change DPRO --> PRO
        '''
        pred_drift_res['MODEL_NM']=pred_drift_res['MODEL_NM'].str.replace('DPRO','PRO')
        
        
        '''
        Add Version info
        '''
        wanted_version = du.get_date_cutoff_version(self.today_date,self.df_cutoff_dest)
        pred_drift_res.insert(loc=0,column='VERSION',value=wanted_version)
        return pred_drift_res
