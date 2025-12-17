# -*- coding: utf-8 -*-
from datetime import datetime as dt, timedelta
import pandas as pd
import dlp
import os


## 환경변수 추가
import sys
sys.path.append('../../common')
sys.path.append('../../drift/drift_packages')

import DBHelper_AC as dbh


class DriftConditionDate:
    """
    주어진 일자가 뒤에서 세번째 금요일인지 보는 코드
    """
    def __init__(self,today=dt.today()):
        self.date=today
    
    @staticmethod
    def get_working_days():
        return [pd.to_datetime(i) for i in dbh.select_data('DCMB_PRED_RSLT',1)['PRED_DATE'].unique()]
    
    def get_fs_date_info(self):
        end_dt=self.date
        ## Feature Selection DataFrame
        path_prep = dlp.dataset_paths['PREP']+'/data/'
        path_prep_d = dlp.dataset_paths['PREP_D']+'/data/'
        path_prep_directory=os.path.join(path_prep,'fs')
        path_prep_d_directory=os.path.join(path_prep_d,'fs')

        path_prep_flist=os.listdir(path_prep_directory)
        path_prep_d_flist=os.listdir(path_prep_d_directory)

        path_prep_df=pd.DataFrame({'fs_date':path_prep_flist,'class':'a_운영'})
        path_prep_d_df=pd.DataFrame({'fs_date':path_prep_d_flist,'class':'b_개발'})

        fs_df_concat=pd.concat([path_prep_df,path_prep_d_df])
        fs_df_concat['date']=[pd.to_datetime(i.replace('FS','')) for i in fs_df_concat['fs_date']]
        fs_df_concat=fs_df_concat.sort_values('date').reset_index(drop=True)

        folder_path_ls=[]
        for idx, row in fs_df_concat.iterrows():
            if row['class']=='a_운영':
                folder_path='/'.join([path_prep_directory,row['fs_date']])
            else:
                folder_path='/'.join([path_prep_d_directory,row['fs_date']])
            folder_path_ls.append(folder_path)

        fs_df_concat['folder_path']=folder_path_ls

        fs_df_concat=fs_df_concat.sort_values(['date','class']).drop_duplicates(subset=['fs_date'],keep='first')
        fs_df_concat=fs_df_concat[fs_df_concat['date']>=dt(2020,9,30)]

        fs_df_concat=fs_df_concat[~((fs_df_concat['date']>=dt(2022,10,1)) & (fs_df_concat['class']=='b_개발'))]

        date_before_ls=[]
        date_info_ls=self.get_working_days()
        for idx, row in fs_df_concat.iterrows():
            row_date=row['date']
            row_date_before_date=[i for i in date_info_ls if i < row_date][-1]
            date_before_ls.append(row_date_before_date)
        fs_df_concat['date_before_ls']=date_before_ls
        fs_df_concat=fs_df_concat[fs_df_concat['date']<=pd.to_datetime(end_dt)]
        return fs_df_concat

    def get_fridays_in_month(self,date):
        first_day_of_month = dt(date.year, date.month, 1)
        last_day_of_month = first_day_of_month.replace(day=28) + timedelta(days=4)
        last_day_of_month = last_day_of_month - timedelta(days=last_day_of_month.day)
        fridays = []
        for day in range(1, last_day_of_month.day + 1):
            current_date = dt(date.year, date.month, day)
            if current_date.weekday() == 4:
                fridays.append(current_date)
        return fridays

    def is_third_friday_from_end(self):
        date=self.date
        if date.weekday()!=4:
            return False
        else:
            month_fridays=self.get_fridays_in_month(date)[::-1]
            return month_fridays.index(date)==2

        
