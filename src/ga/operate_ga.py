import sys
import holidays
import pandas as pd
from dateutil.relativedelta import relativedelta
import dlp
import os
import json
import re
import copy
import numpy as np
import sqlite3
import csv
from datetime import datetime
import glob
import traceback

## 환경변수 추가
import sys
sys.path.append('./src/common')

import DBHelper_AC as dbh
import opr_ga_data_handling as hdl
import genetic_algorithm as ga

class DBCommand:
    """
    DB와 관련된 코드를 모아놓은 클래스
    """
    def __init__(self, aml_path):
        self.aml_path = aml_path
        self.json_path = aml_path + f'/GA/json_file/{self.yearmonth}' ## json file 경로
        self.result_path = aml_path + f'/GA/result/{self.yearmonth}'  ## 결과 저장 경로
        self.decision_var_path = aml_path + f'/GA/decision_var/{self.yearmonth}'  ## 결정변수 저장 경로
        self.varmeta = self._get_varmeta()  ## VARMETA 가져오기
    
    def _get_varmeta(self):
        print('VARMETA 중에서 INV, BOK, FRED, INFOMAX 만 추출')
        varmeta_path = self.aml_path + f'/GA/var_meta/VAR_META_표준화_v.F.csv'
        varmeta = pd.read_csv(f'{varmeta_path}', encoding='cp949')
        varmeta = varmeta[varmeta['FREQ']=='D']
        print('  추출 전:', varmeta.shape)
        varmeta = varmeta[varmeta['SRC1'].isin(['INV', 'BOK', 'FRED', 'INFO'])]
        col_list = [str(k) + '$' +str(l) for k, l in zip(varmeta['SRC1'], varmeta['VAR_NAME_SEARCH_NEW'])]
        varmeta['COL_NAME'] = col_list
        varmeta['FILTER_NAME'] = varmeta['COL_NAME'].apply(lambda x: x.split('_')[0])
        print('  추출 후:', varmeta.shape)
        return varmeta    
     
    def save_data(self, today_result, today_decision_var):
        ## 월의 첫 날인 경우
        if self.is_first_date_of_month:
            os.makedirs(self.aml_path + f'/GA/result/{self.yearmonth}', exist_ok=True)
            today_result.to_csv(self.result_path + f'/result_{self.today}.csv', encoding='cp949', index=None)

            os.makedirs(self.aml_path + f'/GA/decision_var/{self.yearmonth}', exist_ok=True)
            today_decision_var.to_csv(self.decision_var_path + f'/decision_var_{self.today}.csv', encoding='cp949', index=None)        

        ## 월의 첫 날이 아닌 경우
        ## 이번달 가장 최신 csv 가져오기
        else:
            latest_path = sorted(glob.glob(f'{self.result_path}/*'))[-1]
            save_data = pd.read_csv(latest_path, encoding='cp949')
            save_data = pd.concat([save_data, today_result], axis=0)
            save_data = save_data.sort_values(by=['Date'])
            save_data.to_csv(self.result_path + f'/result_{self.today}.csv', encoding='cp949', index=None)

            latest_path_dv = sorted(glob.glob(f'{self.decision_var_path}/*'))[-1]
            save_data = pd.read_csv(latest_path_dv, encoding='cp949')
            save_data = pd.concat([save_data, today_decision_var], axis=0)
            save_data = save_data.sort_values(by=['Date'])
            save_data.to_csv(self.decision_var_path + f'/decision_var_{self.today}.csv', encoding='cp949', index=None)
            
            
class HolidayList:
    """
    공휴일 리스트 만드는 용도
    : 2015년도부터 today까지의 공휴일 가져오기
    : 공휴일을 제외한 매매기준율을 가져오기 위함
    """
    def __init__(self, today):
        self.today = today
        self.yearmonth = today[:7]  ## yyyy-mm
        self.yesterday = (pd.to_datetime(self.today) - relativedelta(days=1)).strftime('%Y-%m-%d') ## 어제
        self.done_date = self._except_sat_sun(self.yesterday).strftime('%Y-%m-%d')                 ## 직전 done파일 날짜
        self.holiday_list = self._get_holidays_list()
        self.is_first_date_of_month = self._first_date_of_month()
        dlp.logger.info(f'{self.yearmonth}의 공휴일은 {[i for i in self.holiday_list if i[:7] == self.yearmonth]} 입니다. 반영되지 않은 공휴일이 있으면 추가해주세요.')
        
    @staticmethod
    def _get_temporary_holidays():
        tmp = dbh.select_data('SIMULATION_HOLIDAY', 1)                      ## 임시공휴일이 들어있는 snowflake table
        my_list = tmp.loc[tmp['TYPE'] == 'Temporary holiday', 'DATE'].tolist()
        return my_list
        
    def _get_holidays_list(self):
        year_list = list(range(pd.to_datetime(self.today).year, 2014, -1))  ## 2015년부터 현재까지의 년도 리스트
        holidays_list = []
        for year in year_list:
            for month in range(1, 13):
                holidays_list += self._get_holidays_of_month(year, month)
        holidays_list = [x.strftime("%Y-%m-%d") for x in holidays_list]
        holidays_list += self._get_temporary_holidays()                     ## React 화면과 동일한 임시공휴일 반영
        return sorted(holidays_list)
    
    @staticmethod
    def _except_sat_sun(date):
        ## date가 토요일이면 하루 빼고, 일요일이면 이틀 뺀다
        if pd.to_datetime(date).dayofweek == 5:
            date = (pd.to_datetime(date) - relativedelta(days=1))
        elif pd.to_datetime(date).dayofweek == 6:
            date = (pd.to_datetime(date) - relativedelta(days=2))
        else:
            date = pd.to_datetime(date)
        return date    
    
    def _get_holidays_of_month(self, year, month): 
        # 임시 공휴일 추가
        market_closed_date = self._except_sat_sun(f'{year}-12-31').strftime('%Y-%m-%d')
        temporary_holiday = {f'{year}-05-01': 'Labor Day',
                             market_closed_date: 'Market closed'}

        kr_holidays = holidays.KR(years=year)
        kr_holidays.update(temporary_holiday)
        kr_holidays = dict(sorted(kr_holidays.items()))
        
        holidays_of_month = []
        for date, name in kr_holidays.items():
            if date.year == year and date.month == month and date not in holidays_of_month:
                holidays_of_month.append(date)
                
        return holidays_of_month
    
    
    def _first_date_of_month(self):
        ## 오늘이 토요일, 일요일이면 월의 첫 날이 아님
        if pd.to_datetime(self.today).dayofweek in [5, 6]:
            is_first_date_of_month = False

        ## 오늘이 공휴일이면 월의 첫 날이 아님
        elif self.today in self.holiday_list:
            is_first_date_of_month = False

        ## 오늘이 영업일이고
        else:
            ## 직전 영업일의 월과 오늘의 월이 다르면 월의 첫 날임
            _yesterday = self._except_sat_sun(self.yesterday).strftime('%Y-%m-%d')
            while True:
                if _yesterday in self.holiday_list:
                    _yesterday = pd.to_datetime(_yesterday) + relativedelta(days=-1)
                    _yesterday = self._except_sat_sun(_yesterday).strftime('%Y-%m-%d') ## 250304 추가
                    # _yesterday = _yesterday.strftime('%Y-%m-%d')
                else:
                    break

            if _yesterday[:7] == self.today[:7]:
                is_first_date_of_month = False
            else:
                is_first_date_of_month = True
                
        return is_first_date_of_month        
    
class OperationGA(HolidayList, DBCommand):
    def __init__(self, today, aml_path):
        HolidayList.__init__(self, today)
        DBCommand.__init__(self, aml_path)
        
        """ 
        hard coded
        """
        self.simulation_days = 20   ## 오늘로부터 직전 20일의 실적을 활용하여 규칙 성능 판단
        self.population_size = 100  ## 한 세대에 100개의 Chromosome
        self.iter_generation = 100  ## 최대 세대 반복 수
        self.mutation_rate = 0.1    ## 변이 확률
        self.elite_size = 1         ## 세대 반복이 끝날 때마다 살아남는 elite Chromosome 수  
        
        ## 최근 60일 동안 커플링/디커플링 비율이 first_filter보다 크면서, 최근 20일 동안 커플링/디커플링 비율이 second_filter보다 큰 규칙을 찾기
        ## 이건 가이드라인 없음. 최소 기준임
        self.first_filter = 0.65
        self.second_filter = 0.7
        self._init_dates()
        
    @staticmethod
    def _get_y_true_column(all_date_list, target, available_valid_date):
        diff_ = all_date_list.index(pd.to_datetime(target)) - all_date_list.index(pd.to_datetime(available_valid_date))
        if diff_ == 2:
            y_true_column = '이틀발표_매매기준율'
            train_indexing = 2
        elif diff_ == 3:
            y_true_column = '사흘발표_매매기준율'
            train_indexing = 3
        elif diff_ == 4:
            y_true_column = '나흘발표_매매기준율'
            train_indexing = 4
        else:
            y_true_column = 'ERROR'
            train_indexing = None
        return y_true_column, train_indexing
                
    def _init_dates(self):
        
        ## today 판단용 데이터 날짜
        available_valid_date = (pd.to_datetime(self.done_date) - relativedelta(days=1)).strftime('%Y-%m-%d')
        self.available_valid_date = self._except_sat_sun(available_valid_date).strftime('%Y-%m-%d')        

        ## y_true용 날짜 (available_valid_date 포함 미래)
        future_date_list = [pd.to_datetime(self.available_valid_date) + relativedelta(days=i+1) for i in range(20)]
        future_date_list = [i for i in future_date_list if i.dayofweek not in [5, 6]]
        future_date_list = [i for i in future_date_list if i.strftime('%Y-%m-%d') not in self.holiday_list]
        future_date_list += [pd.to_datetime(self.available_valid_date)] ## available_vaild_date가 공휴일이어도 포함시킴 (수집은 완료됐으므로)
        future_date_list = sorted(future_date_list)

        ## 오늘 기준 true_y
        self.y_true_from_date = [i.strftime('%Y-%m-%d') for i in future_date_list if i > pd.to_datetime(self.today)][0]  ## 내일발표 매매기준율
        self.y_true_to_date = [i.strftime('%Y-%m-%d') for i in future_date_list if i > pd.to_datetime(self.today)][1]    ## 모레발표 매매기준율

        ## available_valid_date로부터 며칠 뒤의 미래를 판단해야하는가?
        self.y_true_from_date_column, _ = self._get_y_true_column(future_date_list, self.y_true_from_date, self.available_valid_date)
        self.y_true_to_date_column, self.train_indexing = self._get_y_true_column(future_date_list, self.y_true_to_date, self.available_valid_date)
        
        dlp.logger.info(f'지금은 {self.today} 06:00:00 입니다. {self.done_date}에 수집된 데이터를 활용합니다.')
        dlp.logger.info(f'  - 실제로 활용가능한 input 유효 데이터는 {self.available_valid_date}까지 입니다.')
        dlp.logger.info(f'  - {self.available_valid_date} 데이터는 today 판단용, 그 이전 데이터들은 규칙 선택용으로 사용합니다.')
        dlp.logger.info(f'  y_true는 {self.y_true_from_date} 발표되는 매매기준율 대비 {self.y_true_to_date} 발표되는 매매기준율의 상승여부 입니다.')
        dlp.logger.info(f'    - {self.available_valid_date} 시점에서 {self.y_true_from_date_column} (영업일) 대비 {self.y_true_to_date_column} (영업일)을 판단해야 합니다.')
        
        print(f'지금은 {self.today} 06:00:00 입니다. {self.done_date}에 수집된 데이터를 활용합니다.')
        print(f'  - 실제로 활용가능한 input 유효 데이터는 {self.available_valid_date}까지 입니다.')
        print(f'  - {self.available_valid_date} 데이터는 today 판단용, 그 이전 데이터들은 규칙 선택용으로 사용합니다.')
        print(f'  y_true는 {self.y_true_from_date} 발표되는 매매기준율 대비 {self.y_true_to_date} 발표되는 매매기준율의 상승여부 입니다.')
        print(f'    - {self.available_valid_date} 시점에서 {self.y_true_from_date_column} (영업일) 대비 {self.y_true_to_date_column} (영업일)을 판단해야 합니다.')   
        
        return None
    
    def get_rate(self, to_date):
        dtarget = dbh.select_data('DTARGET', 1)

        dtarget = dtarget[['DATE', 'USDKRW_RATE']].rename(columns={'DATE': '기준년월', 'USDKRW_RATE': '매매기준율'})
        df = dtarget[~dtarget['기준년월'].isin(self.holiday_list)].copy()
        df = df[df['기준년월'] < to_date]

        df['기준년월'] = pd.to_datetime(df['기준년월'])

        df = df.set_index('기준년월')
        df_input = df.copy(deep=True)
        
        ## split data 함수용
        if to_date == self.today:    
            ## 어제가 토요일 또는 일요일이면 패스
            if pd.to_datetime(self.yesterday).dayofweek in [5, 6]:
                pass
            
            ## 어제가 공휴일이면 패스
            elif self.yesterday in self.holiday_list:
                pass
            
            else:
                ## 최근 매매기준율 업데이트
                lately_korex_path = dlp.dataset_paths['RAW'] + f'/data/KOREX/v{self.yesterday}/UPDATE/PM/UPDATE_BOK_D_v{self.yesterday}_pm.csv'
                lately_korex = pd.read_csv(lately_korex_path, encoding='cp949', index_col=0)
                update_value = lately_korex.loc[lately_korex['DATE'] == self.yesterday, 'BOK$731Y001$0000001$D'].values[0]
                df_input.loc[df_input.index==self.yesterday, '매매기준율'] = update_value
                
        ## monthly_batch 함수용
        else:
            pass

        df_input['당일발표_매매기준율'] = df[['매매기준율']]
        df_input['전일발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(1)
        df_input['명일발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-1)
        df_input['이틀발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-2)
        df_input['사흘발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-3)
        df_input['나흘발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-4)

        df_input['yearmonth'] = df_input.index.to_period('M')

        return df_input    
        
    def monthly_batch(self):

        dlp.logger.info(f'{self.yearmonth}의 close_volume_list를 생성합니다.')

        ## done_date까지만 매매기준율 가져오기 (과거 환율에 대한 상관관계를 찾으면 됨)
        base_df = self.get_rate(self.done_date)

        ## DONE 가져오기
        all_bulk = hdl.get_done(self.done_date)

        ## VARMETA에 들어있는 변수만 추출
        all_bulk_no2 = hdl.varmeta_filter(all_bulk, self.varmeta)

        ## CLOSE, VOLUME 변수 리스트
        close_volume_list = [x for x in all_bulk_no2.columns.tolist() if x in self.varmeta['COL_NAME'].tolist()]

        ## 변수 간 상관관계 높은 변수 제거
        all_bulk_no3 = hdl.corr_filter(all_bulk_no2, close_volume_list, self.done_date)

        ## CLOSE, VOLUME 변수 리스트 업데이트
        close_volume_list = [x for x in all_bulk_no3.columns.tolist() if x in self.varmeta['COL_NAME'].tolist()]

        ## y와 상관관계 높은 변수 제거
        all_bulk_no4 = hdl.corr_filter_y(all_bulk_no3, base_df, close_volume_list, self.done_date)

        ## CLOSE, VOLUME 변수 리스트 업데이트
        close_volume_list = [x for x in all_bulk_no4.columns.tolist() if x in self.varmeta['COL_NAME'].tolist()]
        
        ## CLOSE HIGH LOW 3개 모두 가지고 있는 컬럼만 선별
        p = re.compile('(_CLOSE)|(_HIGH)|(_LOW)')
        technical_index_list = [x for x in all_bulk_no4.columns.tolist() if p.findall(x)]
        technical_index_list = [x.split('_')[0] for x in technical_index_list]
        technical_index_list = list(set([x for x in technical_index_list if technical_index_list.count(x) == 3]))    

        ## close_volume_list 저장하기
        close_volume_path = f'{self.json_path}/close_volume'
        if not os.path.exists(close_volume_path):
            os.makedirs(close_volume_path)        

        with open(f'{close_volume_path}/close_volume_list.json', 'w') as fp:
            json.dump(close_volume_list, fp)
            
        ## technical_index_list 저장하기
        technical_index_path = f'{self.json_path}/technical_index'
        if not os.path.exists(technical_index_path):
            os.makedirs(technical_index_path)        

        with open(f'{technical_index_path}/technical_index_list.json', 'w') as fp:
            json.dump(technical_index_list, fp)            
        
        return close_volume_list, technical_index_list
    
    def load_cv_ti_list(self):
        
        dlp.logger.info(f'{self.yearmonth}의 close_volume_list를 불러옵니다.')
        
        close_volume_path = f'{self.json_path}/close_volume'
        with open(f'{close_volume_path}/close_volume_list.json', 'r') as fp:
            close_volume_list = json.load(fp)
            
        dlp.logger.info(f'{self.yearmonth}의 close_volume_list를 불러옵니다.')
        
        technical_index_path = f'{self.json_path}/technical_index'
        with open(f'{technical_index_path}/technical_index_list.json', 'r') as fp:
            technical_index_list = json.load(fp)            
            
        return close_volume_list, technical_index_list
    
    def daily_batch(self, close_volume_list, technical_index_list):
        ## DONE 가져오기
        all_bulk = hdl.get_done(self.done_date)    
        
        deriv_df, close_volume_list = hdl.calculate_derivate(all_bulk, close_volume_list, self.yearmonth) 
        deriv_df.index = pd.to_datetime(deriv_df.index)
        
        technical_index_df, technical_index_list = hdl.calculate_technical_index(all_bulk, technical_index_list, self.yearmonth)  
        technical_index_df.index = pd.to_datetime(technical_index_df.index)
        
        return deriv_df, close_volume_list, technical_index_df, technical_index_list  

    def split_data(self, deriv_df, close_volume_list, technical_index_df, technical_index_list):
        
        base_df = self.get_rate(self.today)
        
        ## 직전 영업일의 월과 오늘의 월이 다르면 월의 첫 날임
        y_true_available_date = pd.to_datetime(self.today) + relativedelta(days=-1)
        y_true_available_date = self._except_sat_sun(y_true_available_date).strftime('%Y-%m-%d')
        
        while True:
            if y_true_available_date in self.holiday_list:
                y_true_available_date = pd.to_datetime(y_true_available_date) + relativedelta(days=-1)
                y_true_available_date = self._except_sat_sun(y_true_available_date).strftime('%Y-%m-%d')   ## 250304 추가
                # y_true_available_date = y_true_available_date.strftime('%Y-%m-%d')
            else:
                break
                
        dlp.logger.info(f'현재 알고있는 매매기준율은 {y_true_available_date} 오전에 발표된 매매기준율까지입니다.')
        print(f'현재 알고있는 매매기준율은 {y_true_available_date} 오전에 발표된 매매기준율까지입니다.')
        
        ## 매매기준율, 파생변수, 기술변수 결합하기    
        df_input = hdl.get_df_input(base_df, deriv_df, technical_index_df)  ## ★ 운영 시, 어제 발표한 매매기준율은 수기로 수집 필요
        rule_search_df = df_input[df_input.index <= pd.to_datetime(y_true_available_date)].iloc[-(self.simulation_days*3+self.train_indexing):-self.train_indexing] ## 60개
        simulation_df = df_input[df_input.index <= pd.to_datetime(y_true_available_date)].iloc[-(self.simulation_days+self.train_indexing):-self.train_indexing]    ## 20개
        today_df = pd.concat([deriv_df[deriv_df.index==pd.to_datetime(self.available_valid_date)], technical_index_df[technical_index_df.index==pd.to_datetime(self.available_valid_date)]], axis=1) ## 1개
        
        ## 변화율 규칙 생성
        roc_df = hdl.get_good_deriv(rule_search_df, simulation_df, close_volume_list, self.first_filter, self.second_filter, self.y_true_from_date_column, self.y_true_to_date_column)
        
        ## 기술변수 규칙 생성
        adx_df = hdl.get_good_technical_index(rule_search_df, simulation_df, technical_index_list, self.first_filter, self.second_filter, self.y_true_from_date_column, self.y_true_to_date_column)

        ## 초기값 설정
        roc_cat_df = pd.merge(roc_df, self.varmeta[['COL_NAME', 'FILTER_NAME', 'CATEGORY']], how='left', left_on='col', right_on='COL_NAME')
        adx_cat_df = pd.merge(adx_df, self.varmeta[['FILTER_NAME', 'COL_NAME', 'CATEGORY']], how='left', left_on='col', right_on=['FILTER_NAME'])
        
        category_list = list(set(roc_cat_df['CATEGORY'].unique().tolist() + adx_cat_df['CATEGORY'].unique().tolist()))
        
        return simulation_df, today_df, roc_df, adx_df, category_list
    
    @staticmethod
    def decision_variables(best_gene, total_result):
        tmp = best_gene[0]['random_rule'][['CATEGORY', 'COL_NAME', 'source', 'n', 'k', 'm', 'is_coup']].copy(deep=True)
        tmp['Date'] = total_result['Date'].item()

        filter_list = [i for i in ['시장', '채권', '미국경제', '환율', '금리', '외환', '금융상품', '원자재'] if (total_result[i].values==True)|(total_result[i].values==False)]
        tmp2 = tmp[tmp['CATEGORY'].isin(filter_list)].reset_index(drop=True)

        result = tmp2[['Date', 'CATEGORY', 'COL_NAME', 'source', 'n', 'k', 'm', 'is_coup']]
        return result    
    
    def get_result(self, simulation_df, today_df, roc_df, adx_df, category_list):
        
        total_result_col_list = ['yearmonth', 'today', 'done_date', 'available_valid_date', 'y_true_from_date', 'y_true_to_date', 'y_true_from_date_column', 'y_true_to_date_column',
                                 '환율', '원자재', '시장', '금리', '채권', '금융상품', '외환', '미국경제', 'synthesis_y_hat', 'action']
        
        total_result = pd.DataFrame(columns=total_result_col_list)

        population = ga.generate_initial_population(category_list, self.varmeta, roc_df, adx_df, num_samples=self.population_size)

        for pop in population:
            pop['rule_y_hat'] = hdl.get_rule_y_hat(simulation_df, pop['random_rule'], self.y_true_from_date_column, self.y_true_to_date_column)

        ## Population 성능평가
        pop_with_perform = ga.evaluate_population(population, category_list)
        
        for it_gen in range(self.iter_generation):
            ## Selection, Crossover, Mutation
            new_population = ga.generate_new_population(pop_with_perform, self.population_size, self.mutation_rate, self.elite_size, category_list, self.varmeta, roc_df, adx_df)

            for pop in new_population:
                pop['rule_y_hat'] = hdl.get_rule_y_hat(simulation_df, pop['random_rule'], self.y_true_from_date_column, self.y_true_to_date_column)

            ## Population 성능평가
            pop_with_perform = ga.evaluate_population(new_population, category_list)

            ## early stop: 상위 30%의 성능이 전부 동일할 경우 멈추기
            early_stop_criteria = int(self.population_size*0.3)
            if it_gen >= 10:
                tmp_best_f1_score = round(pop_with_perform[0]['f1_score'], 2)

                if it_gen % 10 == 0:
                    dlp.logger.info(f'{it_gen} Best Gene f1_score: {tmp_best_f1_score}')

                if  tmp_best_f1_score == 1.0:
                    dlp.logger.info(f'!!! EARLY STOP !!!')
                    dlp.logger.info(f'성능이 최대입니다.')
                    break

                elif np.sum([round(x['f1_score'], 2) == tmp_best_f1_score for x in pop_with_perform][:early_stop_criteria]) == early_stop_criteria:
                    dlp.logger.info(f'!!! EARLY STOP !!!')
                    dlp.logger.info(f'상위 30%의 성능이 전부 동일합니다.')
                    break

        ## today에 적용할 best_gene 추출
        best_gene = copy.deepcopy([pop_with_perform[0]])            
        best_gene = [{key: value for key, value in gene.items() if key not in ['f1_score', 'precision']} for gene in best_gene]

        for pop in best_gene:
            pop['rule_y_hat'] = hdl.get_rule_y_hat(today_df, pop['random_rule'], self.y_true_from_date_column, self.y_true_to_date_column, is_opr=True)

        ## today 판단
        today_result = ga.today_evaluate_population(best_gene)
        today_result['today'] = self.today
        today_result['done_date'] = self.done_date
        today_result['available_valid_date'] = self.available_valid_date
        today_result['y_true_from_date'] = self.y_true_from_date
        today_result['y_true_to_date'] = self.y_true_to_date
        today_result['y_true_from_date_column'] = self.y_true_from_date_column
        today_result['y_true_to_date_column'] = self.y_true_to_date_column
        today_result = today_result.set_index(pd.to_datetime([self.today]))
        today_result['yearmonth'] = self.yearmonth
        today_result['action'] = np.where(today_result['synthesis_y_hat'] == True, "보류", "매도")

        total_result = pd.concat([total_result, today_result], axis=0)
        total_result = total_result.reset_index().rename(columns={'index': 'Date'})
        total_result['Date'] = total_result['Date'].astype(str)
        
        decision_var = self.decision_variables(best_gene, total_result)
        
        return total_result, decision_var
    

def get_empty_dates(today, aml_path):
    today_month_start = pd.to_datetime(today[:7])
    next_month_start = pd.to_datetime(today[:7]) + relativedelta(months=1)
    all_dates = pd.date_range(today_month_start,next_month_start)[:-1]
    weekday_list = [i.strftime('%Y-%m-%d') for i in all_dates if (i.dayofweek!=5) and (i.dayofweek!=6)]
    check_list = [i for i in weekday_list if i <= today]
    
    csv_list = sorted(glob.glob(aml_path + f'/GA/result/{today[:7]}/*'))

    if len(csv_list) > 0:
        tmp = pd.read_csv(csv_list[-1], encoding='cp949')
        empty_dates = [i for i in check_list if i not in tmp['Date'].tolist()]
    else:
        empty_dates = check_list
    return empty_dates


def main_control(pred_date, aml_path):
    
    ## 인스턴스 생성
    opr_ga = OperationGA(pred_date, aml_path)

    if pred_date in opr_ga.holiday_list:
        dlp.logger.info(f'오늘은 공휴일이므로 판단하지 않습니다.')
        pass
    elif pd.to_datetime(pred_date).dayofweek == 5:
        dlp.logger.info(f'오늘은 토요일이므로 판단하지 않습니다.')
        pass
    elif pd.to_datetime(pred_date).dayofweek == 6:
        dlp.logger.info(f'오늘은 일요일이므로 판단하지 않습니다.')
        pass
    else:

        ## pred_date가 월의 첫 날인 경우 close_volume_list를 생성
        if opr_ga.is_first_date_of_month:
            dlp.logger.info(f'오늘은 월의 첫 영업일입니다. close_volume_list를 생성합니다.')
            close_volume_list, technical_index_list = opr_ga.monthly_batch()

        ## 월의 첫 날이 아니면 저장된 list 불러오기
        else:
            dlp.logger.info(f'오늘은 월의 첫 영업일이 아닙니다. 당월의 close_volume_list를 불러옵니다.')
            close_volume_list, technical_index_list = opr_ga.load_cv_ti_list()

        dlp.logger.info(f"close_volume_list: {[i for i in close_volume_list if 'SBC2' in i]}")

        ## DB에 저장해서 하루씩 update하는 방식 적용 X -> 컬럼이 너무 많아서 적재는 부담됨
        deriv_df, close_volume_list, technical_index_df, technical_index_list = opr_ga.daily_batch(close_volume_list, technical_index_list)
        dlp.logger.info(f'deriv_df, technical_index_df 생성 완료')

        ## 규칙필터용 데이터, GA용 데이터, pred_date 데이터나누기, roc 규칙, adx 규칙
        simulation_df, pred_date_df, roc_df, adx_df, category_list = opr_ga.split_data(deriv_df, close_volume_list, technical_index_df, technical_index_list)
        dlp.logger.info(f'데이터 분리 완료')

        ## 오늘자 생성하기
        pred_date_result, decision_var = opr_ga.get_result(simulation_df, pred_date_df, roc_df, adx_df, category_list)
        dlp.logger.info(f'오늘자 판단 완료')

        ## 데이터셋에 결과 저장하기
        opr_ga.save_data(pred_date_result, decision_var)

        dlp.logger.info(f'결과가 적재 되었습니다.')


    
if __name__ == '__main__':

    today =  sys.argv[1]     ## 실행일자
    aml_path = sys.argv[2]   ## 환율 운영_모델 또는 환율 운영_개발 path
    
    empty_dates = get_empty_dates(today, aml_path)      ## 결과값이 비어있는 날
    
    for pred_date in empty_dates:
        main_control(pred_date, aml_path)


