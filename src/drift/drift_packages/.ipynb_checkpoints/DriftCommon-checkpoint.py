# -*- coding: utf-8 -*-
import sys
sys.path.append('../../common')
sys.path.append('../../drift/drift_packages')

import DBHelper_AC as dbh
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import custom_utils as cu

class DriftScheduler():
    
    def __init__(self,today_date:str,target_dest=1):
        self.today_date = today_date
        self.today_datetime = pd.to_datetime(self.today_date)
        self.model_list = ['DLN','DPRO','DCMB','DENS']
        self.m_what_list = ['M+1','M+4']
    
    def get_data_pred_missing_dates(self):
        '''
        모델 실행 일자와 비교해 분석 결과가 없는 날짜 탐색 --> DRIFT_PRDT_SUMMARY 기준
        '''
        
        #현재 날짜랑 비교
        pred_drift_df = dbh.select_data('DRIFT_PRDT_SUMMARY',1)
        pred_drift_dates_max = pred_drift_df['DATE'].max()
        
        missing_date_range = pd.date_range(pred_drift_dates_max,self.today_datetime,freq='d')
        missing_date_range_filtered = [str(i.date()) for i in missing_date_range if pd.to_datetime(i).weekday() not in [5,6]]
        return missing_date_range_filtered[1:]
    
    def get_perf_missing_dates(self):
        '''
        DRIFT_PERF_SUMMARY와 PERFORMANCE_TABLE를 비교해 없는 날짜 탐색 
        '''
        
        #PERFORMANCE_TABLE DB랑 비교
        performance_df = dbh.select_data('PERFORMANCE_TABLE',1)
        available_dates_max = performance_df.groupby('PRED_TARGET_POINT')['TARGET_DATE_FROM'].max().to_dict()
        
        perf_drift_df = dbh.select_data('DRIFT_PERF_SUMMARY',1)
        perf_drift_df['PRED_TARGET_POINT'] = perf_drift_df['MODEL_NM'].apply(lambda x: x.split(' ')[-1])
        current_dates_max = perf_drift_df.groupby('PRED_TARGET_POINT')['DATE'].max().to_dict()
        
        missing_dates_dict={}
        for k in available_dates_max.keys():

            current_date_max = current_dates_max[k]
            available_date_max = available_dates_max[k]

            missing_date_range = pd.date_range(current_date_max,available_date_max,freq='d')
            missing_date_range_filtered = [str(i.date()) for i in missing_date_range if pd.to_datetime(i).weekday() not in [5,6]]
            missing_dates_dict[k] = missing_date_range_filtered[1:]
        
        return missing_dates_dict


class DriftUtils():
    def __init__(self):
        pass
    
    @staticmethod
    def get_date_cutoff_version(today_date:str,dest=1):
        df_cutoff = dbh.select_data('DRIFT_ALL_CUTOFF' , dest)
        assert df_cutoff.empty == False , 'Cutoff table empty'
        version_to_date_sr = df_cutoff.groupby('VERSION')['END_DT'].max()
        version_less_than_date = version_to_date_sr[version_to_date_sr<=today_date]
        if version_less_than_date.empty:
            cutoff_version  = version_to_date_sr.index[0]
        else:
            cutoff_end_date = version_less_than_date.max()
            cutoff_version = version_less_than_date[version_less_than_date==cutoff_end_date].index[0]
        return cutoff_version
    
    @staticmethod
    def get_date_save_version(dest=1):
        df_cutoff = dbh.select_data('DRIFT_ALL_CUTOFF' , dest)
        if df_cutoff.empty:
            save_version = 'V000'
        else:
            current_version = df_cutoff['VERSION'].max()
            current_version_int = int(current_version.replace('V',''))
            save_version = 'V'+str(current_version_int+1).zfill(3)
        return save_version

class GetPredData():
    
    def __init__(self,model,m_what,date_range=None):
        
        '''
        예측 데이터를 불러와서 필요에 맞게 formatting 하는 코드
        '''
        
        self.model=model
        self.m_what=m_what
        self.table_name=self.model+'_PRED_RSLT'
        if date_range == None:
            self.pred_data=dbh.select_data(self.table_name,1)
        elif type(date_range) == tuple:
            self.pred_data=dbh.select_data(self.table_name,1,between_field_nm='PRED_DATE', DATE_START = date_range[0], DATE_END = date_range[1])
        else:
            raise Exception('date_range must be None or a tuple of two string formatted dates')
        self.pivot_data_table=self.pivot_data()
        
    def get_dates(self):
        '''
        예측을 진행한 날짜 탐색
        '''
        
        return list(sorted(self.pred_data['PRED_DATE'].unique()))
    
    def filter_data(self):
        '''
        필요에 맞게 예측 데이터 필터링
        '''
        df=self.pred_data
        if self.model in ['DLN','DPRO','PRO']:
            correct_yn = 0
            msg = cu.msg_wrapper(f'단일모델이므로 CORRECT_YN = {correct_yn} 으로 진행')
            print(msg)
        elif self.model in ['DENS','ENS','DCMB','CMB']:
            correct_yn = 1
            msg = cu.msg_wrapper(f'혼합모델이므로 CORRECT_YN = {correct_yn} 로 진행')
            print(msg)
        else:
            raise ValueError('Check Model Type')
        return df[(df['CORRECT_YN']==correct_yn) & (df['PRED_TARGET_POINT']==self.m_what)] 
    
    def pivot_data(self):
        '''
        필요에 맞게 예측 데이터 변환
        
        PRED_DATE|PRED_TARGET_DATE|PRED_VAL 로 이루어진 데이터를
        
        PRED_DATE(index)|PRED_DATE +0|PRED_DATE +1|... 로 pivot
        '''
        
        df=self.filter_data()
        df['PRED_DATE']=pd.to_datetime(df['PRED_DATE'])
        return df.pivot_table(index='PRED_DATE',columns='PRED_TARGET_DATE',values='PRED_VAL')
    
    def strip_data(self,date:str,double=True,melt=False):
        '''
        pivot 된 데이터 (self.pivot_data_table) 에서 필요한 Seq를 추출함 (필요시 전날꺼해서 두개 Column으로 구성할 수 있음)
        
        '''
        piv_df=self.pivot_data_table
        df=piv_df.loc[date].dropna().to_frame()
        df.columns=[str(df.columns[0].date())]
        df=df.reset_index().rename(columns={'PRED_TARGET_DATE':'index'}).set_index('index')
        
        if double==True:
            date_before=self.get_dates()[self.get_dates().index(date)-1]
            date_before_df=self.strip_data(date_before,double=False,melt=False)
            df=df.merge(date_before_df,how='outer',left_index=True,right_index=True)
        else:
            pass
        
        if melt==True:
            df=df.sort_index().reset_index().melt(id_vars=['index']).set_index('index')
            df.columns=['DATE','VALUE']
        else:
            pass
        
        df=df.sort_index()
        df=df[list(sorted(df.columns))]
        df.index=[str(i) for i in df.index]
        
        return df
    
    def draw_data(self,date:str,double=True,loc=0,save=None):
        
        date_pred_df = self.strip_data(date=date,double=double,melt=True)
        fig,ax=plt.subplots(figsize=(9,3))
        hue_dates=sorted(date_pred_df['DATE'].unique())
        if len(hue_dates)!=1:
            palette={hue_dates[-1]:'#a50034',hue_dates[0]:'#6b6b6b'}
        else:
            palette={hue_dates[0]:'#a50034'}
        sns.lineplot(data=date_pred_df.reset_index(),x='index',y='VALUE',hue='DATE',ax=ax,marker='o',palette=palette)
        
        if self.m_what == 'M+1':          
            ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        else:
            ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=20))
        ax.set_ylabel('')
        ax.set_xlabel('')
        ax.set_title(date + f'__{self.model}__{self.m_what}')
        ax.legend(loc=loc)
        
        if save == None:
            plt.show()
        else:
            plt.savefig(save)
            plt.close()
        return None
