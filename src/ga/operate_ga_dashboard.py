'''
operate_ga.py에서 실행된 주요 결과 파일을 GA_DASHBOARD SNOWFLAKE 테이블에 적재하는 코드 

* 주요 결과 파일 위치
1. result_yyyy-mm-dd.csv : GA 시그널 및 활용 카테고리가 있는 파일
--> DX_환율_MODEL_운영(개발) > GA > result > yyyy-mm > result_yyyy_mm_dd.csv
2. decision_var_yyyy-mm-dd.csv : GA 활용 변수가 있는 파일
--> DX_환율_MODEL_운영(개발) > GA > decision_var > yyyy-mm > decision_var_yyyy-mm-dd.csv

* 파일 실행시 프로세스

1. 실행일자가 거래일자인지 확인 ( 거래일자가 아닐 경우 추가 작업 없이 실행 종료)
    1-a. 거래일자 정의 : 주말 , 한국휴일 , 임시공휴일 , LG Holidays , 노동절 , 매년 마지막 업무일자를 제외한 업무일자
    2-b. GA 시그널은 주말 , 한국휴일 , 임시 공휴일 , 노동절 ,  매년 마지막 업무일자를 제외한 날을 거래일자로 정의하므로, 
         실제 생성된 csv파일과 GA 대시보드 상의 GA 시그널 일자는 차이가 있을 수 있음
    
2. 실행일자 소속 월에 해당하는 A) 거래일자(all_trading_dates) 리스트, 현재 GA_DASHBOARD에 있는 B) 해당 월의 테이블(current_month_db)을 가져옴
3. B) 가 비어있을 경우, 해당 월의 첫번째 실행으로 간주함
    3-a. 월 거래일자의 첫번째 날로부터 실행일자까지의 거래일로 구성된 실행 일자 리스트 생성 (run_date_range)
4. B) 가 비어있지 않을 경우, B)의 일자와 대조해 현재까지 DB에 GA_SIGNAL COLUMN이 '' 로 되어있는 거래일로 구성된 실행 일자 리스트 생성 (run_date_range)
5. 생성된 거래일자 리스트를 순회하며 DB 업데이트

* 주요 함수 실행 프로세스


A. class GADashboard > def create_dashboard_ifneeded

    1. 해당 월의 첫번째 거래일 실행 시 아래 과정을 검증함
        1-a. 현재 GA_DASHBOARD에 해당 월에 해당하는 GA 템플릿이 비어있지 않은지?
            --> GA_DASHBOARD는 일별 적재가 아닌, 해당 월의 거래일자로 구성된 GA 템플릿을 DB에 적재 후, 일별 실행시 해당 행을 업데이트 하는 방식으로 실행됨
            --> GA 템플릿 예시
                |   DATE   |GA_SIGNAL|VAR_CATEGORY|SELL_MULTIPLE| WEEK|DAY_OF_WEEK|   VAR_INFO   |      UPDATE_DATE      |
                |2025-02-10|  매도   | 환율,원자재 |      1      |WEEK2|    DAY01  |{'INFO$UK ... }|2025-02-10 10:14:05...| --> 행이 업데이트 된 경우
                |2025-02-11|   ''   |     ''     |     ''      |WEEK2|    DAY01  |       ''       |2025-02-03 10:14:05...| --> 행이 업데이트 안된 경우
            --> 월에 해당하는 템플릿이 DB에 없을 경우 적재함


        1-b. 현재 GA_DASHBOARD에 적재된 해당 월의 GA 템플릿의 DATE , WEEK , DAY_OF_WEEK 내용이 함수 실행 시 생성된 GA 템플릿의 DATE , WEEK , DAY_OF_WEEK 내용과 다르지 않은지?
            --> 단순 행을 다시 업데이트 하고싶은 경우와, 해당 월의 거래일자가 변경된 경우 (공휴일 누락 etc)를 구분함
            --> 거래일자가 변경된 경우에만 템플릿을 재적재함

    2. 템플릿 적재가 필요한 경우, 해당 월 이전까지의 데이터에 대해 백업 데이터 생성-> DB 전체 삭제 -> 백업 데이터 적재 후 해당 월 템플릿을 적재함
    
B. class GADashboard > def get_ga_results

    * 코드 내 GA_SIGNAL에 대응하는 변수는 today_ga_action 임
    * 코드 내 VAR_CATEGORY에 대응하는 변수는 today_ga_desc_cats 임
    * 코드 내 SELL_MULTIPLE에 대응하는 변수는 sell_multiple 임
    
    1. 실행일자의 GA_SIGNAL 과 VAR_CATEGORY를 읽어옴
        1-a. class GAStatusCheck > def validate_ga_creation 을 통해 DX_환율_MODEL_운영(개발) > GA > result 에 실행일자에 해당하는 result_yyyy_mm_dd.csv 가 생성되었는지 확인함
            1-a-i. 생성되지 않았을 경우, 당일의 GA_SIGNAL은 '매도' , VAR_CATEGORY는 '미정'으로 간주함 (ga_status 변수 = abnormal)
            1-a-ii. 생성되었을 경우, 파일 내 GA_SIGNAL과 VAR_CATEGORY를 읽어옴 (ga_status 변수 = normal)
            
    2. 실행일자가 속해있는 주차 DB를 읽어와 실행일자에 거래할 할당 물량의 배수(SELL_MULTIPLE)를 계산함
        2-a. 실행일자가 속해있는 주차의 GA_DASHBOARD DB를 읽어옴
        
        2-b. 해당 데이터를 row 단위로 순회하며 최종 SELL_MULTIPLE을 계산
            2-b-i. 실행일자가 데이터의 첫번째 행 일경우, GA_SIGNAL이 매도일 경우 SELL_MULTIPLE은 1, 보류일 경우 0
            
            2-b-ii. 실행일자가 데이터의 첫번째가 아닐 경우, sell_counter 변수를 생성, 초기값 0으로 지정. 
                    이후 데이터를 row 단위로 순회하며 매도일경우 1을 더한 후 초기값으로 리셋, 보류일경우 1을 더하고 넘어감
                    
        2-c. 실행일자 GA_SIGNAL이 매도일 경우, sell_counter가 2개 일 경우, 실행일자가 해당 주차의 마지막 날일 경우 최종 계산된 sell_counter에 1을 더해 SELL_MULTIPLE 값 생성
            2-c-i. GA_SIGNAL이 보류 일 경우, SELL_MULTIPLE은 0
            2-c-ii. 실행일자 GA_SIGNAL이 매도가 아닐 경우, GA_SIGNAL 값을 '물량소진' 으로 변경
        
        ** 3일에 한번은 매도한다는 3day rule이 변경될 경우, sell_counter에 대한 조건값을 변경하면 됨(예 : 4day rule 로 변경 시 sell_counter은 3)
        
    3. 당일 result_yyyy_mm_dd.csv 파일이 생성되지 않아 ga_status가 abnormal 일 경우 , GA_SIGNAL 값을 '오류_물량소진'으로 변경
    
    4. 생성된 GA_SIGNAL , SELL_MULTIPLE , VAR_CATEGORY를 dictionary 형태로 반환

C. class GADashboard > def get_ga_decision_vars

    * 코드 내 GA_SIGNAL에 대응하는 변수는 today_ga_decision_vars_dict 임
    
    1. 실행일자의 DX_환율_MODEL_운영(개발) > GA > decision_var > yyyy-mm > decision_var_yyyy-mm-dd.csv 을 읽어옴
        1-a. 읽어오는데 실패했을 경우 (과거라서 생성이 안되었거나 GA 모듈에 오류가 발생했을 경우) VAR_INFO 를 '미정'으로 간주
        
    2. 해당 일자 활용 변수에 VAR_META 내 VAR_DESC 를 merge 한 후, 데이터를 아래와 같이 dictionary 형태로 정리 
        {
        'VAR_NAME1':{'CATEGORY':'원자재','VAR_DESC':'변수 설명','is_coup':'coupling'},
        'VAR_NAME2':{'CATEGORY':'금리','VAR_DESC':'변수 설명','is_coup':'decoupling'} 
        }
    3. 위 dictionary를 string의 형태로 반환 str(dictionary) 



'''

import dlp
import pandas as pd
import datetime as dt 
import os
from dateutil.relativedelta import relativedelta
from operate_ga import HolidayList
import holidays

from itertools import chain
import warnings
warnings.filterwarnings(action='ignore')

## 환경변수 추가
import sys
sys.path.append('./src/common')
import DBHelper_AC as dbh

class GADateutil():
    
    def __init__(self,today_date):
        self.today_date = today_date
        self.today_date_str = str(self.today_date)
        self.year_int , self.month_int = today_date.year , today_date.month
    
    def calc_week(self,arg_df):
        '''
        주어진 arg_df의 행 개수에 따라 WEEK1 , WEEK2 , WEEK3 , WEEK4 의 주별 일자 개수를 구함
        
        input: arg_df
        
        output : list
        
        process : arg_df의 행 개수에 다른 list 하드코딩에서 선택
        '''
        tmp = arg_df.copy()
        dayscount = tmp.shape[0]

        if dayscount == 15:
            week_days_list = [3, 4, 4, 4]
        elif dayscount == 16:
            week_days_list = [4, 4, 4, 4]
        elif dayscount == 17:
            week_days_list = [4, 4, 4, 5]
        elif dayscount == 18:
            week_days_list = [4, 4, 5, 5]    
        elif dayscount == 19:
            week_days_list = [4, 5, 5, 5]
        elif dayscount == 20:
            week_days_list = [5, 5, 5, 5]    
        elif dayscount == 21:
            week_days_list = [5, 5, 5, 6]
        elif dayscount == 22:
            week_days_list = [5, 5, 6, 6]    
        elif dayscount == 23:
            week_days_list = [5, 6, 6, 6]
        elif dayscount == 24:
            week_days_list = [6, 6, 6, 6]    
        else:
            week_days_list = [None, None, None, None]

        return week_days_list
    
    def get_all_trading_dates(self):
        '''
        실행 일자가 속한 월의 전체 거래일자를 구함
        
        input: 
        
        output: ['2025-02-10','2025-02-11' ... ] 와 같은 날짜 형태의 str으로 구성된 list
        
        process: 한국 휴일 , 임시공휴일 , LG공휴일 , 노동절 , 마지막 업무일자 를 제외한 실행일자 해당 월의 거래일자를 구함 
        '''
        
        #KR Holidays
        kr_holidays = holidays.KR(years=self.year_int)
        kr_holidays_list = [str(k) for k in kr_holidays.keys()]
        
        #Temporary Holiday, LG Holiday
        db_holiday_list = dbh.select_data('SIMULATION_HOLIDAY', 1)['DATE'].to_list() ## 임시공휴일이 들어있는 snowflake table
        
        #Labor day
        labor_day = [f'{self.year_int}-05-01']

        #Market closed day
        market_closed_day = [str(HolidayList._except_sat_sun(f'{self.year_int}-12-31').date())]
        
        #Past LG Holidays
        lg_holiday_list = ['2023-12-26', '2023-12-27', '2023-12-28', '2023-12-29' , '2022-12-26', '2022-12-27', '2022-12-28', '2022-12-29' , '2021-12-27', '2021-12-28', '2021-12-29', '2021-12-30' , '2020-12-28', '2020-12-29', '2020-12-30']
        
        holidays_list = kr_holidays_list + db_holiday_list + labor_day + market_closed_day
        
        month_date_range = pd.date_range(dt.datetime(self.year_int,self.month_int,1),dt.datetime(self.year_int,self.month_int,1)+relativedelta(months=1))
        filtered_month_date_range = [str(i.date()) for i in month_date_range if (str(i.date()) not in holidays_list) & (i.weekday() not in [5,6]) & (i.month == self.month_int)]
        
        return filtered_month_date_range
    
class GAStatusCheck():
    def __init__(self,today_date,destination):
        self.today_date_str = str(today_date)
        self.today_month_str = self.today_date_str[:-3]
        self.destination = destination
    
    def get_amd_directory(self):
        '''
        Destination에 따른 GA directory를 구함. 
        GA directory : DX_환율_MODEL_운영(개발) > GA
        
        input : 
        
        output : str 형태의 directory
        
        '''
        if int(self.destination) == 1:
            path_AMD = dlp.dataset_paths['AML']
        elif int(self.destination) == 0:    
            path_AMD = dlp.dataset_paths['AML_D']
        else:
            raise ValueError('Destination should be 1 or 0')
        return os.path.join(path_AMD,"GA")
    
    def get_ga_directory(self):
        '''
        Destination에 따른 GA 시그널 directory와 GA 활용변수 directory를 구함. 
        
        input : 
        
        output : str 형태의 directory 정보로 이루어진 dictionary        
        
        '''
        
        path_AMD = self.get_amd_directory()
        result_path_AMD = os.path.join(path_AMD,'result',self.today_month_str)
        decision_var_path_AMD = os.path.join(path_AMD,'decision_var',self.today_month_str)
        
        return_dict = {'result_path_AMD':result_path_AMD , 'decision_var_path_AMD':decision_var_path_AMD}
        return return_dict
    
    def validate_ga_creation(self):
        '''
        Destination에 따른 GA 시그널 Directory 내에 금일 일자로 이름이 되어있는 .csv 파일이 있는지 확인함
        
        input : 
        
        output : GA 시그널 Directory 내에 금일 일자로 이름이 되어있는 .csv가 있는지 여부를 알려주는 bool
        '''
        path = self.get_ga_directory()['result_path_AMD']
        path_listdir = os.listdir(path)
        date_path_listdir = [file.split('_')[-1].replace('.csv','') for file in path_listdir if '.csv' in file]

        return self.today_date_str in date_path_listdir
    
class GADashboard(GAStatusCheck,GADateutil):
    
    def __init__(self,today_date,destination):
        assert type(today_date) == dt.date , 'today_date data type must be datetime.date'
        
        GAStatusCheck.__init__(self,today_date,destination)
        GADateutil.__init__(self,today_date)
        self.destination=self.destination
        self.today_date = today_date
        self.today_date_str = str(self.today_date)
        self.year_int , self.month_int = today_date.year , today_date.month
        
        self.all_trading_dates = self.get_all_trading_dates()
        
    def get_org_var_name(self,var_name : str):
        '''
        변수명을 전처리하여 VAR_META의 VAR_NAME과 같도록 하는 함수
        
        input : 전처리할 변수명 str
        
        output : 전처리된 변수명 str
        
        '''
        
        
        if '^' in var_name:
            var_name = var_name.split('^')[0]
        org_var_name = var_name.split('_')[0]
        return org_var_name
    
    def get_current_month_db(self):
        '''
        실행 일자 해당 월의 GA_DASHBOARD DB 내 테이블을 가져옴
        
        input : 
        
        output : GA_DASHBOARD 내 실행 일자 해당 월의 테이블
        
        * 가져온 테이블의 DATE 기준은 해당 월의 모든 거래일자의 첫번째 날부터 마지막 날까지로 함
        
        '''
        
        
        return dbh.select_data('GA_DASHBOARD',self.destination,'DATE', DATE_START = self.all_trading_dates[0], DATE_END = self.all_trading_dates[-1])
    
    def check_monthly_df_in_db(self):
        '''
        실행 일자 해당 월의 테이블이 현재 DB에 있는지 , 있다면 DB 내의 일자&주차&주차 내 일자 정보가 일치하는지 확인함
        
        input : 
        
        output : 실행 일자 해당 월의 테이블이 현재 DB에 있는지 , 있다면 DB 내의 일자&주차&주차 내 일자 정보가 일치하는지 여부를 알려주는 bool
        
        process : 실행 일자 기준으로 해당 월의 데이터프레임을 생성함. 데이터프레임의 'DATE','WEEK','DAY_OF_WEEK' 열과 
                  GA_DASHBOARD 의 해당 월 'DATE','WEEK','DAY_OF_WEEK'을 비교해 일치하는지 비교
        
        '''
        
        current_db = self.get_current_month_db()
        if current_db.empty:
            return False
        else:
            current_db_subset = current_db[['DATE','WEEK','DAY_OF_WEEK']].reset_index(drop=True)
            month_df_subset = self.create_dashboard()[['DATE','WEEK','DAY_OF_WEEK']].reset_index(drop=True)
            return current_db_subset.equals(month_df_subset)
     
    def create_dashboard(self):
        '''
        실행 일자 해당 월의 테이블을 생성함
        
        input : 
        
        ouptut : 실행 일자 해당 월의 GA 템플릿 테이블 
                 --> 템플릿 구조 전문 (*주요 함수 프로세스 참조 > A > 1 > 1-a.) 참조
                 
        process : 
                 1. 실행 일자 해당 월의 전체 거래일자를 구함
                 2. GA_SIGNAL, VAR_CATEGORY는 ''로 , SELL_MULTIPLE은 0으로 각 Column 생성
                 3. WEEK 정보와 DAY_OF_WEEK 정보 생성 (self.calc_week 함수 활용)
                 4. VAR_INFO를 '' 으로 Column 생성
        
        '''
        filtered_month_date_range = self.all_trading_dates
        month_df = pd.DataFrame({'DATE':filtered_month_date_range,'GA_SIGNAL':'','VAR_CATEGORY':'','SELL_MULTIPLE':0})
        week_no_ls = [[f'WEEK{n+1}' for j in range(i)] for n , i in enumerate(self.calc_week(month_df))]
        month_df['WEEK'] = list(chain(*week_no_ls))

        day_of_week_ls = [[f'DAY{str(i+1).zfill(2)}' for i in range(len(row_d.index))] for idx_d, row_d in month_df.groupby('WEEK')]
        month_df['DAY_OF_WEEK'] = list(chain(*day_of_week_ls))
        month_df['VAR_INFO'] = ''

        return month_df
    
    def create_dashboard_ifneeded(self):
        '''
        실행 일자가 해당 월의 첫번째 거래일자이고 , 실행 시간 기준으로 생성된 해당 월의 GA 템플릿이 DB의 내용과 다른 경우 새로운 템플릿을 DB에 적재함
        
        input :
         
        output : None
        
        process : 
                 1. 실행 일자가 해당 월의 첫번째 거래일자 인지 여부 확인
                 2. 실행 시간 기준으로 생성된 해당 월의 GA 템플릿이 DB에 없거나 있다면 DB의 내용과 다른지 확인
                 3. 첫번째 거래일자 이면서 해당 월의 GA 템플릿이 DB에 없거나 다른 경우 아래 실행
                     3-a. 해당 월을 제외한 데이터프레임 생성 (backup_db_concat)
                     3-b. 새로운 GA 템플릿 데이터프레임으로 생성
                     3-c. 3-a 와 3-b 데이터프레임으로 신규 데이터 생성 (backup_db_concat_with_new)
                     3-d. 기존 GA_DASHBOARD 데이터 삭제 및 새로 생성된 GA 템플릿 적재
                 4. 조건에 해당하지 않을 경우 pass
        
        '''
        
        
        is_first_date = self.today_date_str == self.all_trading_dates[0]
        is_monthlydf_in_db = self.check_monthly_df_in_db()
        
        if (is_first_date==True)&(is_monthlydf_in_db==False):
            print('\033[1m' + 'Creating New Monthly Table' + "\033[0;0m")
            backup_db = dbh.select_data('GA_DASHBOARD',self.destination).drop('UPDATE_DATE',1)
            backup_db_prev = backup_db[backup_db['DATE']< self.all_trading_dates[0]]
            backup_db_post = backup_db[backup_db['DATE']> self.all_trading_dates[-1]]
            backup_db_concat = pd.concat([backup_db_prev,backup_db_post],axis=0)
            new_monthly_dashboard_df = self.create_dashboard()
            backup_db_concat_with_new = pd.concat([backup_db_concat,new_monthly_dashboard_df],axis=0).sort_values('DATE')
            
            dbh.truncate_data('GA_DASHBOARD',self.destination)
            dbh.save_data(backup_db_concat_with_new,'GA_DASHBOARD',self.destination)
        else:
            print('\033[1m' + 'Monthly Table Exists' + "\033[0;0m")
            pass
        
        return None
    
    def get_ga_results(self):
        '''
        GA_SIGNAL , SELL_MULTIPLE , VAR_CATEGORY 를 구하는 함수
        
        input : 
        
        output : GA_SIGNAL , SELL_MULTIPLE , VAR_CATEGORY 정보가 포함된 dictionary
        
        process : 
                 전문 참조 (*주요 함수 프로세스 참조 > B)
        
        '''
        #Check GA_status:
        ga_status = 'normal' if self.validate_ga_creation() else 'abnormal'
        
        if ga_status == 'normal':       
            #GA SIGNAL RESULTS
            result_path_AMD = self.get_ga_directory()['result_path_AMD']
            today_ga_result = pd.read_csv(os.path.join(result_path_AMD,f'result_{self.today_date_str}.csv'),encoding='cp949')[['환율','원자재','시장','금리','채권','금융상품','외환','미국경제','action']].iloc[-1]
            today_ga_action = today_ga_result['action']
            today_ga_result = today_ga_result.drop('action').dropna()
            today_ga_desc_cats = ' , '.join(today_ga_result.index)
            
        else:
            today_ga_action = '매도'
            today_ga_desc_cats = '미정'
        
        #SELL_MULTIPLE_RESULTS
        in_month_data = dbh.select_data('GA_DASHBOARD',self.destination,'DATE', DATE_START = self.all_trading_dates[0], DATE_END = self.all_trading_dates[-1])
        today_week_no = in_month_data[in_month_data['DATE']==self.today_date_str]['WEEK'].values[0]
        week_last_date = in_month_data.groupby('WEEK')['DATE'].max().loc[today_week_no]
        in_week_data = in_month_data.loc[(in_month_data['WEEK']==today_week_no)&(in_month_data['DATE']<self.today_date_str)]
        
        if in_week_data.empty:
            sell_multiple = 1 if today_ga_action=='매도' else 0
        else:
            sell_counter = 0
            for idx, row in in_week_data.iterrows():
                if row['GA_SIGNAL']=='보류':
                    sell_counter+=1
                else:
                    sell_counter=0

            if (today_ga_action=='매도')| (sell_counter>=2) | (self.today_date_str==week_last_date):
                if (today_ga_action!='매도'):
                    today_ga_action = '물량소진'
                else:
                    pass
                sell_multiple = 1 + sell_counter

            else : 
                sell_multiple = 0
        
        if ga_status == 'abnormal':
            today_ga_action = '오류_물량소진'
        else:
            pass
        
        return {'GA_SIGNAL' : today_ga_action,'SELL_MULTIPLE':sell_multiple , 'VAR_CATEGORY' : today_ga_desc_cats}
        
    def get_ga_decision_vars(self):
        
        '''
        VAR_INFO 를 구하는 함수
        
        input : 
        
        output : VAR_INFO 정보가 포함된 dictionary
        
        process : 
                 전문 참조 (*주요 함수 프로세스 참조 > C)
        
        '''
        decision_var_path_AMD = self.get_ga_directory()['decision_var_path_AMD']
        var_meta = dbh.select_data('VAR_META',1)
        try:
            today_ga_decision_vars = pd.read_csv(os.path.join(decision_var_path_AMD,f'decision_var_{self.today_date_str}.csv'),encoding='cp949')
            today_ga_decision_vars = today_ga_decision_vars[today_ga_decision_vars['Date']==self.today_date_str]
            today_ga_decision_vars['VAR_NAME'] = [self.get_org_var_name(i) for i in today_ga_decision_vars['COL_NAME']]
            today_ga_decision_vars_merged = today_ga_decision_vars.merge(var_meta[['VAR_NAME','VAR_DESC']],how='left',left_on='VAR_NAME',right_on='VAR_NAME')
            today_ga_decision_vars_dict = {idx:row[['CATEGORY','VAR_DESC','is_coup']].to_dict() for idx,row in today_ga_decision_vars_merged.set_index('COL_NAME').iterrows()}
        except:
            today_ga_decision_vars_dict = '미정'
            
        return {'VAR_INFO':str(today_ga_decision_vars_dict)}
    
    
    def get_ga_update_dict(self):
        
        '''
        실행일자의 행 업데이트를 위한 dictionary를 구하는 함수
        
        input : 
        
        output : 실행 일자의 GA 결과 정보로 구성된 dictionary
        
        process : 
                 1. update_template 생성
                 2. ga_results (GA_SIGNAL,VAR_CATEGORY,SELL_MULTIPLE) , decision_var_results (VAR_INFO) dictionary 생성
                 3. 생성된 dictionary로 update_template 업데이트
        '''
        update_template = {
            'GA_SIGNAL':'',
            'VAR_CATEGORY':'',
            'SELL_MULTIPLE':'',
            'VAR_INFO':'',
            'UPDATE_DATE':str(dt.datetime.now())
        }
        ga_results = self.get_ga_results()
        decision_var_results = self.get_ga_decision_vars()
        update_template.update(ga_results)
        update_template.update(decision_var_results)
        
        return update_template
    
    def update_row(self):
        
        '''
        필요한 경우 실행일자 해당 월의 GA_DASHBOARD 업데이트를 하고, GA_DASHBOARD 내 실행일자의 row를 업데이트하는 함수
        
        input : 
        
        output : None
        
        '''
        
        self.create_dashboard_ifneeded()
        
        update_dict = self.get_ga_update_dict()
        cond_dict = {
            'DATE':self.today_date_str
        }
        dbh.update_data('GA_DASHBOARD',self.destination,update_dict,cond_dict)
        return None

if __name__ == '__main__':
    
    today_date = pd.to_datetime(sys.argv[1]).date()     ## 실행일자
    destination = int(sys.argv[2])                      ## 환율 운영_모델 또는 환율 운영_개발 path
    
    ga_dateutil = GADashboard(today_date,destination)
    all_trading_dates = ga_dateutil.get_all_trading_dates()
    current_month_db = ga_dateutil.get_current_month_db()
    
    if str(today_date) not in all_trading_dates:
        print('Not trading date')
    else:
        if current_month_db.empty:
            run_date_range = pd.date_range(pd.to_datetime(all_trading_dates[0]).date() ,today_date)
            run_date_range = [i.date() for i in run_date_range if str(i.date()) in all_trading_dates]
            print('First update of the month')

        else: 
            current_month_db_subset = current_month_db.loc[current_month_db['DATE']<=str(today_date)]
            missing_dates = pd.to_datetime(current_month_db_subset.loc[current_month_db_subset['GA_SIGNAL']=='']['DATE']).to_list()
            run_date_range = [i.date() for i in missing_dates]

            if len(run_date_range)!=0:
                print('Filling missing dates')
            else:
                print('DB up to date')


        for run_date in run_date_range:
            gdb = GADashboard(run_date,destination)
            gdb.update_row()