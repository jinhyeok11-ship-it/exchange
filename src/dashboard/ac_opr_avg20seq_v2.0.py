# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import holidays
from datetime import datetime
import dlp
import glob

## 환경변수 추가
import sys
sys.path.append('./src/common')

import DBHelper_AC as dbh

class HolidayList:
    """
    공휴일 리스트 만드는 용도
    : 2020년도부터 today까지의 공휴일 가져오기
    : 예측값을 평균 낼 때 휴일을 제외한 예측값을 사용하기 위함
    """
    def __init__(self, today):
        self.today = today   # 오늘 이전 db에 없는 날짜 계산
        
    def _get_holidays_list(self):
        year_list = list(range(pd.to_datetime(self.today).year, 2019, -1)) # 2020년부터 현재까지의 년도 리스트
        holidays_list = []
        for year in year_list:
            for month in range(1, 13):
                holidays_list += self._get_holidays_of_month(year, month)
        holidays_list = [x.strftime("%Y-%m-%d") for x in holidays_list]
        return holidays_list        
    
    @staticmethod
    def _get_holidays_of_month(year, month): 
        # kr_holidays = holidays.SouthKorea(years=year)
        kr_holidays = holidays.KR(years=year)
        kr_holidays = dict(sorted(kr_holidays.items()))
        holidays_of_month = []
        for date, name in kr_holidays.items():
            if date.year == year and date.month == month and date not in holidays_of_month:
                holidays_of_month.append(date)
        return holidays_of_month


class Make20Seq(HolidayList):
    """
    예측값을 최대 20개 평균내기
    : 중요변수 선정일 직후에는 선정일 전의 예측값은 평균 계산에 들어가지 않음
    : ex) 2024-06-14에 중요변수 선정시, 17일에는 1개 평균값, 18일에는 2개 평균값, ... , 28일에는 10개 평균값을 사용
    """    
    def __init__(self, today, target_db, target_db_name):
        super().__init__(today)
        self.target_db = target_db               # 1: 운영, 0: 개발
        self.target_db_name = target_db_name     # 결과를 저장할 DB명  

        holidays_list = self._get_holidays_list()              ## 휴일 가져오기(2020년도부터 현재까지)
        self.pred_rslt = self._load_pred_rslt(holidays_list)  ## 예측값 가져오기, 휴일 제외
        self.fs_date_list = self._extract_fs_date_list()      ## 중요변수 선정일자 가져오기(분기별 중요변수 선정)
    
    ## FS 리스트 가져오기
    @staticmethod
    def _extract_fs_date_list():
        ## FS 리스트 추출(마지막 버전은 2023-12-26)
        fs_path = dlp.dataset_paths['PREP']+'/data/fs/*'
        fs_list = glob.glob(fs_path)
        fs_date_list = sorted([name[-10:] for name in fs_list if (len(name)==44)&(name[-10:] >= '2023-12-26')])
        return fs_date_list 
    
    ## 예측값 가져오기, 휴일 제외
    def _load_pred_rslt(self, holidays_list):    
        pred_rslt = dbh.select_data('DCMB_PRED_RSLT', self.target_db)
        pred_rslt = pred_rslt[(pred_rslt['CORRECT_YN'] == 1)&(pred_rslt['PRED_DATE'] <= self.today)].sort_values(by=['PRED_DATE', 'PRED_TARGET_DATE'], ascending=[True, True]).reset_index(drop=True)
        pred_rslt = pred_rslt[~pred_rslt['PRED_DATE'].isin(holidays_list)]
        pred_rslt = pred_rslt[~pred_rslt['PRED_TARGET_DATE'].isin(holidays_list)]
        pred_rslt['YEARMONTH'] = pred_rslt['PRED_TARGET_DATE'].apply(lambda x: x[:7])
        return pred_rslt
    
    ## 적재할 PRED_DATE 목록
    def get_back_rating_dates(self):
        ## dcmb_20seq DB에 쌓여있는 마지막 일자 이후의 날짜
        ## 만약 아무것도 안 들어있으면, 2020-12-28부터

        dcmb_20seq = dbh.select_data(self.target_db_name, self.target_db)
        dcmb_20seq_pred_date_list = sorted(dcmb_20seq['PRED_DATE'].unique().tolist())
        if len(dcmb_20seq_pred_date_list) == 0:
            dcmb_20seq_db_last_day = '2020-12-28'
        else:
            dcmb_20seq_db_last_day = sorted(dcmb_20seq['PRED_DATE'].unique().tolist())[-1]

        ## 예측값 중에서 dcmb_20seq DB의 마지막 날 이후 예측한 날짜    
        back_rating_dates = [x for x in self.pred_rslt['PRED_DATE'].unique().tolist() if x > dcmb_20seq_db_last_day]
        return back_rating_dates    
    

    ## 20개 평균 구하기
    def avg_pred(self, back_rate_date):
        tmp = self.pred_rslt.copy()
        return_list = ['MODEL_ID', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN', 'FROM_DATE', 'TO_DATE', 'SEQ_CNT']

        ## back_rate_date로부터 직전 20개 날짜 가져오기(holiday는 포함x)
        last_20_days = tmp.loc[tmp['PRED_DATE'] <= back_rate_date, 'PRED_DATE'].unique().tolist()[-20:]

        # back_rate_date로부터 직전 20개 날짜 가져오는데, 
        for i in range(len(self.fs_date_list)-1):
            ## 만약 back_rate_date가 변수 재선정 사이에 낀 경우
            if (back_rate_date > self.fs_date_list[i]) and (back_rate_date <= self.fs_date_list[i+1]):
                last_n_days = [day for day in last_20_days if (day > self.fs_date_list[i]) & (day <= self.fs_date_list[i+1])]
                # print('1. 몇 개 seq?:', len(last_n_days), '개')
                break

            ## 마지막 변수 재선정 이후인 경우
            elif back_rate_date > self.fs_date_list[-1]:
                last_n_days = [day for day in last_20_days if day > self.fs_date_list[-1]]
                # print('2. 몇 개 seq?:', len(last_n_days), '개')
                break

            ## 맨 처음 변수 재선정 이전일인 경우(2023-12-26일 이전)
            else:
                last_n_days = last_20_days
                # print('3. 몇 개 seq?:', len(last_n_days), '개')
                break

        ## 직전 n개 날짜에 해당하는 날에 예측한 예측값 가져오기
        tmp01 = tmp[tmp['PRED_DATE'].isin(last_n_days)]

        ## Pivotting
        tmp02 = tmp01.pivot_table(index='PRED_TARGET_DATE', columns=['PRED_DATE'], values=['PRED_VAL'])

        ## Target_date가 back_rate_date보다 큰 날짜만 추출
        tmp03 = tmp02[tmp02.index > back_rate_date]

        ## 20개 sequence가 전부 다 있는 행만 추출
        tmp04 = tmp03.dropna(axis=0)
        from_date = tmp04.columns[0][1]
        to_date = tmp04.columns[-1][1]
        seq_cnt = len(tmp04.columns)
        # print([y for x, y in tmp04.columns], '의 예측값들을 평균냄')

        ## 20개 sequence 평균내기
        tmp05 = pd.DataFrame(tmp04.mean(axis=1)).rename(columns={0: 'PRED_VAL'}).reset_index()
        tmp05['PRED_VAL'] = round(tmp05['PRED_VAL'], 5)

        ## 컬럼 추가
        tmp05['MODEL_ID'] = 'CMB_AVG' + back_rate_date
        tmp05['PRED_DATE'] = back_rate_date
        tmp05['CORRECT_YN'] = 1
        tmp05['FROM_DATE'] = from_date
        tmp05['TO_DATE'] = to_date
        tmp05['SEQ_CNT'] = seq_cnt
        # tmp05['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d-%H:%M:%S')

        return tmp05[return_list]    
    
    ## DB에 적재
    def save_result(self, arg_df, save_colums):
        ## 저장할 컬럼만 추출해서
        table_to_save = arg_df[save_colums]
        dbh.save_data(table_to_save, self.target_db_name, self.target_db)


if __name__ == '__main__':
    try:
        today =  sys.argv[1]   # 실행일자
        target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
        
        """
        hard_corded arguments
        """

        target_db_name = 'DCMB_20SEQ'
        save_colums = ['MODEL_ID', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']
        
        ## 인스턴스 생성
        msq = Make20Seq(today, target_db, target_db_name)

        ## DCMB_20SEQ에 없는 날짜 찾고
        back_rating_dates = msq.get_back_rating_dates()
        
        ## 채워야하는 날이 있는 경우
        if len(back_rating_dates) > 0:
            back_rate_result = pd.DataFrame()
            for back_rate_date in back_rating_dates:
                print(back_rate_date)
                tmp = msq.avg_pred(back_rate_date)                       ## 20개 평균 구하고
                back_rate_result = pd.concat([back_rate_result, tmp])    ## 결과 모은 다음에
            back_rate_result = back_rate_result.reset_index(drop=True)  

            ## DB에 적재하기
            msq.save_result(back_rate_result, save_colums)

        ## 채워야하는 날이 없는 경우
        else:
            print('DCMB_20SEQ에 오늘까지의 모든 데이터가 적재되어 있습니다')
            
    except:
        print('20개 seq 평균값을 산출할 때 에러가 발생했습니다.')

    

    

    

    
