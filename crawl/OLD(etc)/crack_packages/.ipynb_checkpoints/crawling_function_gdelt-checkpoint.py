# -*- coding: utf-8 -*-
from dateutil.parser import parse


import collections
from collections import Counter,OrderedDict
import csv
import datetime
from datetime import date, timedelta
# import dlp
from functools import partial, reduce
import gc
# import glob
from io import BytesIO, StringIO
import itertools
from itertools import groupby
# import json
import numpy as np
import pandas as pd
# from pandas.tseries.offsets import BDay
# import os
# import pickle
from multiprocessing import Pool, cpu_count
import multiprocessing.pool
import random as rand
import re
import requests
import sys
# from tqdm import tqdm
import time
import warnings
warnings.filterwarnings(action='ignore')
pd.set_option('display.max_rows', 500)
#from distutils.sysconfig import get_python_lib
#print(get_python_lib())

# 대상 테마 지정 (98개)
theme_list = [
## 첨단/석화
"WB_853_FINANCIAL_LAWS_AND_REGULATIONS","EPU_POLICY_INTEREST_RATE",
"ECON_TAXATION","WB_444_MONETARY_PeOLICY","EPU_POLICY_CENTRAL_BANK","WB_445_FISCAL_POLICY",
"EPU_POLICY_INTEREST_RATES","TAX_ECON_PRICE","ECON_HOUSING_PRICES","CRISISLEX_T04_INFRASTRUCTURE",
"ECON_BITCOIN","WB_439_MACROECONOMIC_AND_STRUCTURAL_POLICIES","ECON_WORLDCURRENCIES_YEN",
"ECON_ENTREPRENEURSHIP","TAX_FNCACT_LEADER","EPU_ECONOMY_HISTORIC",
"ECON_INFLATION","WB_162_TRANSPORT_ECONOMICS","ECON_BUDGET_DEFICIT",
"WB_471_ECONOMIC_GROWTH","ECON_DEFLATION","WB_1152_ECONOMIC_AND_SOCIAL_MOBILITY",
"WB_1104_MACROECONOMIC_VULNERABILITY_AND_DEBT","WB_1281_MANUFACTURING",
"ECON_WORLDCURRENCIES_DOLLARS","ECON_WORLDCURRENCIES_DOLLAR","ECON_INTEREST_RATES",
"WB_1920_FINANCIAL_SECTOR_DEVELOPMENT","ECON_SUBSIDIES","WB_1973_FINANCIAL_RISK_REDUCTION",
"TAX_FNCACT_BANKER","ECON_UNIONS","SLFID_ECONOMIC_DEVELOPMENTAID","ECON_STOCKMARKET",
"ECON_CURRENCY_EXCHANGE_RATE","ECON_WORLDCURRENCIES_EURO","ECON_OILPRICE",
"WB_549_OIL_AND_GAS_SYSTEMS","ENV_OIL","ECON_HEATINGOIL","WB_539_OIL_AND_GAS_POLICY_STRATEGY_AND_INSTITUTIONS",
"CRISISLEX_O01_WEATHER","WB_567_CLIMATE_CHANGE","WB_590_ECOSYSTEMS","ENV_GREEN","FUELPRICES","ECON_ELECTRICALPRICE",
"WB_1979_NATURAL_RESOURCE_MANAGEMENT","ENV_COAL","WB_566_ENVIRONMENT_AND_NATURAL_RESOURCES",
"ENV_NATURALGAS","ENV_CARBONCAPTURE","SLFID_NATURAL_RESOURCES","ECON_GASOLINEPRICE",
"WB_507_ENERGY_AND_EXTRACTIVES","ECON_ELECTRICALGENERATION","ECON_ELECTRICALGRID",
"ENV_SOLAR","WB_698_TRADE","EPU_CATS_NATIONAL_SECURITY","EPU_POLICY_BUDGET",
"EPU_POLICY_GOVERNMENT","TAX_FNCACT_DEPUTY","WB_1815_FUEL_TAXES","EPU_POLICY_SPENDING","EPU_POLICY_REFORM",
"EPU_CATS_REGULATION","TAX_FNCACT_PRESIDENT","WB_739_POLITICAL_VIOLENCE_AND_CIVIL_WAR",
"WB_1948_SUBSIDIES","WB_2470_PEACE_OPERATIONS_AND_CONFLICT_MANAGEMENT",
"WB_2462_POLITICAL_VIOLENCE_AND_WAR","EPU_CATS_TAXES","EPU_POLICY_LAW",
"EPU_POLICY_POLICY","EPU_POLICY_POLITICAL","WB_831_GOVERNANCE","TAX_FNCACT_AUTHORITIES",
"SLFID_DICTATORSHIP","TAX_DISEASE_CORONAVIRUS","WB_1459_IMMUNIZATIONS",
"WB_1406_DISEASES","WB_2167_PANDEMICS","TAX_DISEASE_INFECTION","WB_554_MINING_POLICY_LAWS_AND_REGULATIONS",
"TAX_FNCACT_MINERS","WB_895_MINING_SYSTEMS","ENV_MINING","CRISISLEX_C07_SAFETY",
"WB_2432_FRAGILITY_CONFLICT_AND_VIOLENCE","WB_133_INFORMATION_AND_COMMUNICATION_TECHNOLOGIES",
"WB_135_TRANSPORT","CRISISLEX_C04_LOGISTICS_TRANSPORT",
## 환율
"ECON_WORLDCURRENCIES_YUANS","ECON_WORLDCURRENCIES_JAPANESE_YEN",
"ECON_WORLDCURRENCIES_SOUTH_KOREAN_WON","ECON_WORLDCURRENCIES_INDIAN_RUPEE"]


def themes_groupby(final_list:pd.DataFrame):
    if 'country' not in final_list:
        final_list['country'] = 'GLOBAL'
    
    final_list_unique = final_list[["DocumentIdentifier","GKGRECORDID","country","DATETIME","DATE","theme","articles_n","tone","polarity"]].drop_duplicates()  # 일별 unique 한 기사   
    articles_n = final_list_unique[['DATETIME','DATE','articles_n']].drop_duplicates().groupby('DATE').sum()  # 일별 전체 기사수 집계
    theme_out = final_list_unique.groupby(["DATE","country","theme"]).agg({'tone':'mean','polarity':'mean','DocumentIdentifier':'count'}).reset_index().set_index('DATE')  # 일별 테마별 국가별 평균 어조, 극성도, 기사수 집계
    theme_out = pd.merge(theme_out,articles_n,right_index=True,left_index=True,how='left')  # 일별 전체 기사수 데이터 조인
    theme_out = theme_out[['country','theme','tone','polarity','DocumentIdentifier','articles_n']] 
    theme_out['artvol'] = theme_out['DocumentIdentifier'] / theme_out['articles_n']  # 일별 기사볼륨 컬럼 생성
    theme_out = theme_out.drop('articles_n',axis=1).rename(columns = {'DocumentIdentifier':'art'})
    return theme_out


def pivot_rename(data, gdelt_filter):
    '''
    # Table Pivoting & 컬럼명 변경 함수 생성
    '''
    pivot = data.pivot_table(['art','artvol','polarity','tone'], ['DATE'], ['theme','country'])
    pivot_cols = pd.DataFrame([pivot.columns.get_level_values(0),
                               pivot.columns.get_level_values(1),
                               pivot.columns.get_level_values(2)]).T\
                               .rename(columns = {0:'gb', 1:'theme', 2:'country'}).reset_index()
    pivot_merge_filter = pd.merge(pivot_cols,
                                  gdelt_filter.loc[gdelt_filter['FILTER_TYPE'] == 'theme'][['FILTER_CONTENT','FILTER_CONTENT_ABBREV']],
                                  left_on = 'theme', right_on = 'FILTER_CONTENT')
    pivot_merge_filter['colname'] = 'GDELT$' + pivot_merge_filter['FILTER_CONTENT_ABBREV'] + '$' + \
                                     pivot_merge_filter['country'] + '_' + pivot_merge_filter['gb'].str.upper()
    pivot.columns = list(pivot_merge_filter[['colname','index']].sort_values('index',ascending=True).colname)
    return pivot_cols, pivot


def str_to_datetime(date_str):
    try:
        dt = pd.to_datetime(date_str.replace('v','')) 
        return date_str.replace('v','')
    except:
        return None

def remove_none_from_list(li):
    ret = []
    for l in li:
        if l != None:
            ret.append(l)
    return ret


def make_keywords(keyword): 
    if len(keyword) > 1:
        keywords = '%20OR%20'.join(keyword).replace(' ','%20')
        keywords = "("+keywords+")"
    elif len(keyword) == 1:
        keywords = '%20OR%20'.join(keyword).replace(' ','%20')
    return keyword, keywords

def make_context(context):
    if context:
        a = f"%20context:%22{context}%22"
    else:
        a = ''
    return a    


## GDELT DateFuncs
def _parse_date(date_string):
    try:
        return np.where(isinstance(parse(date_string), datetime.datetime),
                        parse(date_string), "Error")
    except Exception as e:
        return "You entered an incorrect date.  Check your date format."

def _dateformatter(date_string):
    return parse(date_string).strftime("%Y-%m-%d")

def _dateRanger(originalArray):
    minutes = list(map(str, range(00, 60, 15)))
    hours = list(map(str, range(0, 24)))
    times = []
    for l in hours:
        if int(l) < 10:
            l = "0" + l
        for k in minutes:
            if k == "0":
                k = '00'
            times.append('{0}:{1}'.format(l, k))
            
    if isinstance(originalArray, str):
        return np.where(len(originalArray) == 0, "crazy",
                        _parse_date(originalArray))

    elif isinstance(originalArray, list):

        if len(originalArray) == 1:
            return np.array(parse("".join(originalArray)))
        elif len(originalArray) > 2:
            return np.array(list(map(lambda x: parse(x), originalArray)))
        else:

            cleaner = np.vectorize(_dateformatter)
            converted = cleaner(originalArray).tolist()
            dates = np.arange(converted[0], converted[1],
                              dtype='datetime64[D]')
            dates = list(map(lambda x: datetime.datetime.combine(
                x, datetime.datetime.min.time()), dates.tolist()))
            if len(originalArray) == 2:
                adder = np.datetime64(parse(converted[1]).date())
                adder = datetime.datetime.combine(adder.tolist(),
                                                  datetime.datetime.min.time())
                return np.append(dates,
                                 adder)  # numpy range is not endpoint inclusive
            else:
                pass
            return np.array(dates)

def _gdeltRangeString(element):
    """Takes a numpy datetime and converts to string"""
    ########################
    #     Current day check
    ########################
    minutes = list(map(str, range(00, 60, 15)))     
    hours = list(map(str, range(0, 24)))
    times = []
    for l in hours:
        if int(l) < 10:
            l = "0" + l
        for k in minutes:
            if k == "0":
                k = '00'
            times.append('{0}:{1}'.format(l, k))

    element = element.tolist()

    hour = datetime.datetime.now().hour
    multiplier = (datetime.datetime.now().minute // 15)
    multiple = 15 * multiplier
    conditioner = multiplier + 1

    # calculate nearest 15 minute interval
    if not isinstance(element, list):
        if element.date() == datetime.datetime.now().date():            
            converted = np.array(
                list(map(lambda x: np.datetime64(parse(str(element) + " " + x)).tolist().strftime('%Y%m%d%H%M%S'),
                         times[:hour * 4 + conditioner])))
        else:
            converted = restOfDay = np.array(
                list(map(lambda x: np.datetime64(parse(str(element) + " " + x)).tolist().strftime('%Y%m%d%H%M%S'), times[:])))

    #################################
    # All non-current dates section
    #################################
    else:
        ####################
        # Handling list
        ####################
        if isinstance(element, list) is True:
            converted = list(map(lambda x: (
                datetime.datetime.combine(x, datetime.time.min) +
                datetime.timedelta(minutes=45, hours=23)).strftime('%Y%m%d%H%M%S'), element))

        else:
            converted = (datetime.datetime.combine(
                element, datetime.time.min) +
                         datetime.timedelta(minutes=45, hours=23)).strftime('%Y%m%d%H%M%S')

        ####################
        # Return all 15 min intervals
        ####################
        converted = []
        for i in element:
            converted.append(np.array(
                list(map(
                    lambda x: np.datetime64(parse(str(i) + " " + x)
                                            ).tolist().strftime(
                        '%Y%m%d%H%M%S'
                    ), times[:]))))
        converted = np.concatenate(converted, axis=0)
        if len(converted.tolist()) >= (5 * 192):
            warnText = ("This query will download {0} files, and likely "
                        "exhaust your memory with possibly 10s of "
                        "GBs of data in this single query.Hit Ctr-C to kill "
                        "this query if you do not want to "
                        "continue.".format(len(converted.tolist())))
            warnings.warn(warnText)
    return converted


## GDELT getheaders
def _gkgHeads():
    gkgHeaders = ['GKGRECORDID', 'DATE', 'SourceCollectionIdentifier', 'SourceCommonName', 'DocumentIdentifier',
                  'Counts', 'V2Counts', 'Themes', 'V2Themes', 'Locations', 'V2Locations', 'Persons', 'V2Persons',
                  'Organizations', 'V2Organizations', 'V2Tone', 'Dates', 'GCAM', 'SharingImage', 'RelatedImages',
                  'SocialImageEmbeds', 'SocialVideoEmbeds', 'Quotations', 'AllNames', 'Amounts', 'TranslationInfo', 'Extras']    
    return gkgHeaders


## GDELT inputchecks
def _date_input_check(date):
    if isinstance(date, str):

        if date != "":
            if parse(date) > datetime.datetime.now():  # pragma: no cover
                raise ValueError(
                    'Your date is greater than the current date. '
                    'Please enter a relevant date.'
                )
            elif parse(date) < parse('Feb 18 2015'): # pragma: no cover
                raise ValueError(
                    "GDELT 2.0 only supports \'Feb 18 2015 - Present\' "
                    "queries currently. Try another date."
                )
    elif isinstance(date, list) or isinstance(date, np.ndarray):
        newdate =[]

        for l in date:
            if len(l) == 4:
                test = (str(datetime.datetime.strptime(l, '%Y')))
                newdate.append(test)
            elif len(l) == 6:  # pragma: no cover
                test = str(datetime.datetime.strptime(l, '%Y%m'))
                newdate.append(test)
            else:
                try:
                    test = str(parse(str(l)))
                except:  # pragma: no cover
                    test = l
                newdate.append(test)
            if parse(test) < parse('Feb 18 2015'):
                raise ValueError(
                    "GDELT 2.0 only supports \'Feb 18 2015 - "
                    "Present\'queries currently. Try another date."
                )
        date = newdate
        if len(date) == 1:
            try:
                if parse("".join(date)) > datetime.datetime.now():
                    raise ValueError(
                        'Your date is greater than the current date.  '
                        'Please enter a relevant date.'
                    )
                elif parse("".join(date)) < parse('Feb 18 2015'):  # pragma: no cover
                    raise ValueError(
                        "GDELT 2.0 only supports \'Feb 18 2015 - "
                        "Present\'queries currently. Try another date."
                    )
            except:
                raise ValueError(
                    "One or more of your input date strings does not parse to "
                    "a date format. Check input."
                )


        elif len(date) == \
                2 and (isinstance(date, list) or isinstance(date, np.ndarray)):

            try:
                list(map(parse, date))
            except Exception as exc:  # pragma: no cover
                exc_type, exc_value, exc_traceback = sys.exc_info()
                traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
                traceback.print_exception(exc_type, exc_value, exc_traceback,
                                          limit=2, file=sys.stdout)
                raise ValueError(
                    "One or more of your input date strings does not parse to "
                    "a date format. Check input."
                )

            if not bool(parse(date[0]) < parse(date[1])):
                raise ValueError(
                    'Start date greater than or equal to end date. '
                    'Check your entered date query.'
                )

            elif not np.all(
                    np.logical_not(np.array(list(map(parse, date))) >
                                           datetime.datetime.now())
            ):
                raise ValueError(
                    "One of your dates is greater than the current date. "
                    "Check your entered date query."
                )

        elif len(date) > 2:

            try:
                map(parse, date)
            except Exception as exc:  # pragma: no cover
                exc_type, exc_value, exc_traceback = sys.exc_info()
                traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
                traceback.print_exception(exc_type, exc_value, exc_traceback,
                                          limit=2, file=sys.stdout)
                raise ValueError(
                    "One or more of your input date strings does not parse "
                    "to a date format. Check input."
                )

            if not np.all(
                    np.logical_not(np.array(list(map(parse, date))) >
                                           datetime.datetime.now())
            ):
                raise ValueError(
                    "One or more of your input date strings is greater than"
                    " today's date. Check input."
                )

            elif np.any(
                    np.logical_not(np.array(list(map(parse, date)
                                                 )) > parse("Feb 18 2015"))) == True:  # pragma: no cover
                raise ValueError(
                    "GDELT 2.0 only supports \'Feb 18 2015 - Present\'queries "
                    "currently. Try another date."
                )


## GDELT parallel
def _mp_worker(url, table=None, proxies=None):
    """Code to download the urls and blow away the buffer to keep memory usage
     down"""
    warnings.filterwarnings("ignore",
                            '.*have mixed types. Specify dtype.*')  # ignore
    time.sleep(0.001)
    r = requests.get(url, proxies=proxies, timeout=5, verify=False)    
    # print("Request finished in {}".format(datetime.datetime.now() - start))
    if r.status_code == 404:
        message = "GDELT does not have a url for date time " \
                  "{0}".format(re.search('[0-9]{4,18}', url).group())
        warnings.warn(message)
    start = datetime.datetime.now()
    
    try:
        buffer = BytesIO(r.content)
        if table == 'gkg':
            try:
                frame = pd.read_csv(buffer, compression='zip', sep='\t',
                                    header=None, warn_bad_lines=False)
                                    
            except UnicodeDecodeError as error1:
                try:
                    frame = pd.read_csv(buffer, compression='zip', sep='\t',
                                        header=None, warn_bad_lines=False, encoding='unicode_escape')
                except:
                    frame = pd.read_csv(buffer, compression='zip', sep='\t',
                                        header=None, warn_bad_lines=False, encoding='latin-1')                            
        else:  # pragma: no cover
            frame = pd.read_csv(buffer, compression='zip', sep='\t',header=None, warn_bad_lines=False)

        buffer.flush()
        buffer.close()
        return frame

    except:
        try:
            message = "GDELT did not return data for date time " \
                      "{0}".format(re.search('[0-9]{4,18}', url).group())
            warnings.warn(message)
        except:  # pragma: no cover
            message = "No data returned for {0}".format(r.url)
            warnings.warn(message)


## GDELT vectorizingFuncs
def _testdate(dateString):
    """Test dates of different formats"""
    if len(dateString) == 4:
        comp = datetime.datetime.strptime(dateString, '%Y')
    elif len(dateString) == 6:
        comp = datetime.datetime.strptime(dateString, '%Y%m')
    else:
        comp = parse(dateString)
    return comp

def _urlBuilder(dateString, table='gkg'):
    """
    Takes date string from gdeltRange string and creates GDELT urls


    Parameters
    ------------

    table types:
                * gkg only
                :type version: object
                :param dateString:
                :param version:
                :param table:
    """
    base = "http://data.gdeltproject.org/gdeltv2/"

    if table == "gkg":
        caboose = ".gkg.csv.zip"
    else:  # pragma: no cover
        raise ValueError('You entered an incorrect GDELT table type.'
                         ' Choose \"gkg\".')

    if isinstance(dateString, list) is True or isinstance(dateString,np.ndarray) is True:
        newdate = []
        olddateString = dateString
        date=dateString
        for l in date:
            if len(l) == 4:  # pragma: no cover
                test = (str(datetime.datetime.strptime(l, '%Y')))
                newdate.append(test)
            elif len(l) == 6:  # pragma: no cover
                test = str(datetime.datetime.strptime(l, '%Y%m'))
                newdate.append(test)
            else:

                test = str(parse(str(l)))
                newdate.append(test)

        if not (np.all(list(
                map(
                    lambda x: x > parse('2013 04 01'), list(
                        map(
                            _testdate, dateString)))))):  # pragma: no cover

            return (list(
                map(lambda x: base + x + ".zip" if _testdate(
                    x).date() < parse(
                    '2013 04 01').date() else base + x + caboose,
                    dateString)))
        else:

            return list(map(lambda x: base + x + caboose, olddateString))

    elif isinstance(dateString, str) is True or len(dateString) == 1:
        if isinstance(dateString, list) is True or isinstance(
                dateString, np.ndarray) is True:  # pragma: no cover
            dateString = dateString[0]
            if parse(dateString[0]) < parse('2013 Apr 01'):
                caboose = ".zip"

        return base + dateString + caboose


## GDELT class
class gdelt(object):
    
    
    def __init__(self,
                 gdelt2url='http://data.gdeltproject.org/gdeltv2/',
                 cores=cpu_count(),
                 proxies=None
                 ):

        self.cores = cores
        self.proxies = proxies
        self.baseUrl = gdelt2url
        self.proxies = proxies
        if proxies:
            if isinstance(proxies, dict):
                self.proxies = proxies
            else:
                raise TypeError("The proxies parameter must be a dictionary. "
                                "See http://docs.python-requests.org/en/master/"
                                "user/advanced/#proxies for more information.")
                
                
    def Search_v2(self,
               date,
               table='gkg',
               queryTime=datetime.datetime.now().strftime('%m-%d-%Y %H:%M:%S'),
               theme_list=None
               ):

        # # check for valid table names; fail early
        valid = ['gkg']
        if table not in valid:
            raise ValueError('You entered "{}"; this is not a valid table name.'
                             ' Choose from "gkg".'
                .format(table))

        _date_input_check(date)
        self.date = date
        baseUrl = self.baseUrl
        self.queryTime = queryTime
        self.table = table
        self.datesString = _gdeltRangeString(_dateRanger(self.date))
        self.theme_list = theme_list

        ##################################
        # Partial Functions
        #################################
        v2RangerCoverage = partial(_gdeltRangeString)

        urlsv2gkg = partial(_urlBuilder, table='gkg')        

        #####################################
        # GDELT Version 2.0 Headers
        #####################################
        if self.table =='gkg':
            self.gkg_columns = _gkgHeads()

        #####################################
        # GDELT Version 2.0 Analytics and Download
        #####################################
        if self.table == 'gkg':
            columns = self.gkg_columns
            self.download_list = (urlsv2gkg(v2RangerCoverage(_dateRanger(self.date))))

        #########################
        # Download section
        #   - No multiprocessing
        #########################
        if self.table == 'gkg':   
            results = []
            timeslots= 0 
            timeslots_random=0
            print(f'  정각 시간대 크롤링...')
            
            for n,i in enumerate(self.download_list[::4]):     # loop through 0 min time slots only
                results_tmp = _mp_worker(i, table = self.table, proxies=self.proxies)               

                if isinstance(results_tmp, type(None)):  # no data
                    self.download_list.remove(i)
                    print(f'   크롤링 실패 !!! ->  URL : {i}')
                    continue
                else:
                    results_tmp.columns = columns
                    results_tmp['articles_n'] = results_tmp.shape[0]    
                    results_tmp = results_tmp.drop(['Counts','V2Counts', 'Themes', 'Locations', 'Persons',
                                                    'Organizations', 'Dates', 'GCAM','V2Persons', 'V2Organizations',
                                                    'SharingImage', 'RelatedImages', 'SocialImageEmbeds',
                                                    'SocialVideoEmbeds', 'Quotations', 'AllNames', 'Amounts',
                                                    'TranslationInfo', 'Extras','SourceCollectionIdentifier'],axis=1)
                    #print("success :", i, results_tmp.shape[0])
                    results.append(results_tmp)                           
                    self.download_list.remove(i)
                    timeslots += 1

            if timeslots < 24:
                print(f'  랜덤 시간대 크롤링...')
                rand.seed(123)
                for i in sorted(self.download_list,key=lambda _: (rand.random())):
                    results_tmp = _mp_worker(i, table = self.table, proxies=self.proxies)

                    if isinstance(results_tmp, type(None)):  # if raw data is empty
                        self.download_list.remove(i)
                        print(f'   크롤링 실패 !!! ->  URL : {i}')
                        next
                    else:  # if raw data is not empty
                        print(f' 랜덤 크롤링 성공 시간대 : {i}')
                        results_tmp.columns = columns
                        results_tmp['articles_n'] = results_tmp.shape[0] 
                        results_tmp = results_tmp.drop(['Counts','V2Counts', 'Themes', 'Locations', 'Persons',
                                                        'Organizations', 'Dates', 'GCAM','V2Persons', 'V2Organizations',
                                                        'SharingImage', 'RelatedImages', 'SocialImageEmbeds',
                                                        'SocialVideoEmbeds', 'Quotations', 'AllNames', 'Amounts',
                                                        'TranslationInfo', 'Extras','SourceCollectionIdentifier'],axis=1)
                        #print("success :", i, results_tmp.shape[0])
                        results.append(results_tmp)                    
                        self.download_list.remove(i)
                        timeslots += 1      
                        timeslots_random += 1

                        if timeslots == 24:
                            break
            print(f'  {timeslots-timeslots_random}개 정각 시간대 / {timeslots_random}개 랜덤 시간대 데이터 크롤링 완료')

        if results is None or len(results) == 0:  # pragma: no cover
            raise ValueError("This GDELT query returned no data. Check query parameters and retry")

        self.final = pd.concat(results).reset_index(drop=True)

        #########################
        # Theme Filtering
        #########################
        theme_l = []
        index_l = []

        for i in self.final.index:
            V2Theme = self.final['V2Themes'].iloc[i,]

            if pd.isnull(V2Theme):
                continue

            elif len([theme for theme in self.theme_list if theme in V2Theme]) > 0:
            # Theme filter
                a = V2Theme.split(';')
                b = [k.split(',', 1)[0] for k in a]
                c = Counter(b)

                for key,value in c.items():
                    max_value=max(c.values())

                    # 기사에 맵핑된 전체 테마 중 가장 많이 맵핑된 테마가 타겟 테마일 경우에만 기사 Count
                    if value==max_value:

                        if key in self.theme_list:
                            theme_l.append(key)
                            #cnt_l.append(value)
                            index_l.append(i)

        final_theme = pd.DataFrame(list(zip(index_l,theme_l)), columns = ['index','theme'])
        final_theme = final_theme[final_theme['theme'].map(lambda d: len(d)) > 0]
        self.final = pd.merge(final_theme, self.final, right_index = True, left_on = 'index', how='left')
        self.final = self.final[['GKGRECORDID', 'DATE','SourceCommonName', 'DocumentIdentifier','V2Locations', 'V2Tone', #'V2Themes',
                                 'theme', 'articles_n',]].reset_index(drop=True)


        #########################
        # Country Filtering
        #########################
        self.final = self.final[self.final['V2Locations'].notna()]

        return self.final


def schema(self,tablename):
    return _tableinfo(table=tablename, version=self.version)  # pragma: no cover
